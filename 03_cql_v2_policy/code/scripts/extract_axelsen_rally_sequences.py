"""Query the published M0 policy for the six most frequent A-side rally histories."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from src.axelsen_opponent import load_profile, with_axelsen_opponent
from src.budget_policy_comparison import EnergyPolicy, load_common_system
from src.budget_value_grid import solve_value_grid
from src.estimate_markov_q import MID_RALLY_ACTIONS, decode_state_id

RUNTIME = Path(__file__).resolve().parents[1]
RESULTS = RUNTIME.parent / '03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison'
M0 = RESULTS / 'axelsen-46834279922-1'
CONTRACT = RUNTIME / 'outputs/budget_cql/runs/20261104-budget-cql-integrated-M0-codex'


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def action_label(action):
    shot, zone = divmod(int(action), 16)
    return MID_RALLY_ACTIONS[shot], zone + 1


def continuing_step(kernel, states, parity, budget_a, budget_b, actions):
    continuation = kernel.hazards[parity, states, actions // 16, 2]
    # Evaluate the continuing branch deterministically. Zero-mass replies
    # are removed before their successor is passed to the policy.
    return kernel.step(states, parity, budget_a, budget_b, actions, 1 - continuation / 2)


def extract():
    examples = [row for row in read_rows(M0 / 'initial_distribution.csv') if row['parity'] == '1']
    examples.sort(key=lambda row: (-int(row['count']), int(row['state'])))
    states = np.array([int(row['state']) for row in examples[:6]])
    counts = [int(row['count']) for row in examples[:6]]
    history = np.stack(decode_state_id(states), axis=1)
    budget = min(float(row['a']) for row in read_rows(M0 / 'metrics.csv')
                 if row['scenario'] == 'nominal' and row['focal'] == 'A'
                 and row['policy'] == 'energy' and float(row['a']) == float(row['b']))

    system, kernel = load_common_system(RUNTIME, CONTRACT)
    system, kernel = with_axelsen_opponent(system, kernel, load_profile(RESULTS / 'profile.npz'), 0)
    config = json.loads((M0 / 'config.json').read_text(encoding='utf-8'))
    grid_meta = json.loads((M0 / 'grids/integrated_A.json').read_text(encoding='utf-8'))
    step = grid_meta['budget_a'] / config['grid_intervals']
    intervals = math.ceil(budget / step)
    domain = step * intervals
    if domain / intervals != step or min(kernel.costs.cost_a.min(), kernel.costs.cost_b.min()) < 0:
        raise ValueError('The prefix grid requires the original spacing and nonnegative costs')
    # Bellman transitions only spend budget, so cells above the requested budget
    # cannot affect this prefix of the original M0 grid.
    grid = solve_value_grid(system, domain, domain, 'A', intervals)
    policy = EnergyPolicy(system, grid)
    initial_budget = np.full(len(states), budget)
    parity = np.ones(len(states), int)
    first_actions = policy(states, parity, initial_budget, initial_budget, None)
    steps = continuing_step(kernel, states, parity, initial_budget, initial_budget, first_actions)
    if steps['done'].any():
        raise ValueError('An illustrated first action cannot continue at the selected budget')

    entries = []
    actions = np.arange(128)
    for index, state in enumerate(states):
        shot, target = action_label(first_actions[index])
        row = dict(state=int(state), history=history[index].tolist(), shot=shot,
                   target=target, train_count=counts[index])
        post = int(steps['i'][index])
        successor = continuing_step(kernel, np.full(128, post), np.zeros(128, int),
                                     steps['a'][index], steps['b'][index], actions)
        weights = kernel.joint[0, post] * kernel.hazards[0, post, actions // 16, 2] * ~successor['done']
        valid = np.flatnonzero(weights > 0)
        if not len(valid):
            raise ValueError(f'No continuing reply from state {state}')
        remaining_a, remaining_b = successor['a'][valid], successor['b'][valid]
        next_actions = policy(successor['i'][valid], successor['r'][valid], remaining_a, remaining_b, None)
        replies = []
        for j, (reply, next_action) in enumerate(zip(valid, next_actions)):
            reply_shot, reply_target = action_label(reply)
            next_shot, next_target = action_label(next_action)
            replies.append(dict(reply_shot=reply_shot, reply_target=reply_target,
                                probability=float(weights[reply] / weights.sum()),
                                next_shot=next_shot, next_target=next_target,
                                budget_a=float(remaining_a[j]), budget_b=float(remaining_b[j])))
        replies.sort(key=lambda reply: -reply['probability'])
        entries.append(dict(row=row, first_continues=True, returns=replies))
    return dict(budget=budget, entries=entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(extract(), indent=2) + '\n', encoding='utf-8', newline='\n')
