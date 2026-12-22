"""Query the M0 high-penalty Axelsen run for the original six figure histories."""

import argparse
import hashlib
import json
from pathlib import Path

from solve import inputs
import numpy as np

from src.estimate_markov_q import MID_RALLY_ACTIONS, decode_state_id
from src.incoming_bellman import IncomingGrid, IncomingPolicy
from src.incoming_experiment import start_values
from src.stamina_bellman import StaminaValueGrid


def continuing_step(kernel, state, turn, a, b, action, total):
    terminal = kernel.terminal_mass[turn, state, action // 16]
    return kernel.step(state, turn, a, b, action, (1. + terminal) / 2,
                       total - a, total - b)


def extract(original, grid_path, published):
    kernel, penalty, cases = inputs('M0_v2')
    case = next(case for case in cases if case.parity == 1)
    total = case.total_a
    if published['total_budgets'] != [total, total] or published['intervals'] != [70, 70]:
        raise ValueError('Reference grid does not match the M0 p50/p50 run')

    values = np.load(grid_path, mmap_mode='r', allow_pickle=False)
    if list(values.shape) != published['shape'] or str(values.dtype) != published['dtype']:
        raise ValueError('Grid layout does not match the published run')
    base = StaminaValueGrid(values, total, total, 'A', 0., 'incoming')
    grid = IncomingGrid(base, 4096, 8, 8, 1)
    checks = np.array([start_values(grid, sample)[1] for sample in cases])
    reference = np.array(published['attempts'][-1]['query_values'])
    np.testing.assert_allclose(checks, reference, atol=1e-12, rtol=0.)
    with grid_path.open('rb') as stream:
        grid_sha = hashlib.file_digest(stream, 'sha256').hexdigest()

    policy = IncomingPolicy(kernel, grid, penalty, focal_parity=1)
    entries = []
    for entry in original['entries']:
        state = entry['row']['state']
        histories = case.entries
        starts = histories.loc[histories.state_i.eq(state)]
        if starts.empty:
            raise ValueError(f'Figure history {state} is absent from condition {case.condition}')
        incoming = int(np.bincount(starts.incoming.to_numpy(dtype=int)).argmax())
        matches = starts.loc[starts.incoming.eq(incoming)]
        costs = matches[['opening_A', 'opening_B']]
        distance = (costs - costs.median()).pow(2).sum(axis=1)
        trial = int(distance.idxmin())
        a, b = total - costs.loc[trial].to_numpy()
        first = int(policy.choose(state, 1, a, b, incoming))
        if kernel.terminal_mass[1, state, first // 16] == 1.:
            raise ValueError(f'First recommendation for state {state} always terminates')
        step = continuing_step(kernel, state, 1, a, b, first, total)
        if step['reason'] != -1:
            raise ValueError(f'First recommendation for state {state} cannot continue')

        post = int(step['i'])
        actions = np.arange(128)
        weights = kernel.joint[0, post] * (1. - kernel.terminal_mass[0, post, actions // 16])
        actions = actions[weights > 0.]
        successor = continuing_step(kernel, post, 0, step['a'], step['b'], actions, total)
        continuing = successor['reason'] == -1
        replies = actions[continuing]
        if not len(replies):
            raise ValueError(f'No continuing Axelsen reply for state {state}')
        aa, bb = successor['a'][continuing], successor['b'][continuing]
        follow_ups = policy.choose(successor['i'][continuing], 1, aa, bb, replies // 16)
        probabilities = weights[replies] / weights[replies].sum()

        history = list(map(int, decode_state_id(state)))
        if history != entry['row']['history']:
            raise ValueError(f'Court labels do not match source history {state}')
        entries.append({
            'row': dict(state=state, history=history, incoming_shot=MID_RALLY_ACTIONS[incoming],
                        trial=trial, budget_a=float(a), budget_b=float(b),
                        start_count=len(starts), incoming_count=len(matches),
                        shot=MID_RALLY_ACTIONS[first // 16], target=first % 16 + 1),
            'first_continues': True,
            'returns': [
                dict(reply_shot=MID_RALLY_ACTIONS[reply // 16], reply_target=int(reply % 16 + 1),
                     probability=float(probability), next_shot=MID_RALLY_ACTIONS[follow_up // 16],
                     next_target=int(follow_up % 16 + 1), budget_a=float(remaining_a),
                     budget_b=float(remaining_b))
                for reply, probability, follow_up, remaining_a, remaining_b
                in sorted(zip(replies, probabilities, follow_ups, aa, bb, strict=True),
                          key=lambda row: (-row[1], row[0]))
            ],
        })
    return dict(model='M0_v2', environment='C', condition=case.condition, budget=total,
                strength='high', budget_quantiles=[50, 50], intervals=[70, 70],
                grid_sha256=grid_sha, reference_grid_sha256=published['raw_sha256'],
                max_reference_query_difference=float(np.max(np.abs(checks - reference))),
                entries=entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--published-grid', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = extract(json.loads(args.original.read_bytes()), args.grid,
                     json.loads(args.published_grid.read_bytes()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
