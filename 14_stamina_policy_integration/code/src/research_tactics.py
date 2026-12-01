"""Cross-play, shot placement sensitivity, and natural-end policy optimization."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.budget_policy_comparison import SwappedGrid, paired_difference
from src.energy_strategy import _choose
from src.estimate_markov_q import MID_RALLY_ACTIONS
from src.research_bootstrap import MODELS, bellman_callback, evaluation_cases, grid_selection
from src.research_dual_rollout import dual_rollout
from src.research_frontier import evaluate_frontier
from src.research_validation import LEDGER
from src.stamina_bellman import solve_value_grid
from src.stamina_bellman_validate import _independent_residual, entry_values, policy_for_grid
from src.stamina_environment import REFIT, TOPIC, build_environments, rollout
from src.stamina_historical import finish_run, new_run, write_json
from src.stamina_policy_compare import summarize


def landing_targets(zone):
    y, x = divmod(zone, 4)
    return [4 * r + c for r, c in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)) if 0 <= r < 4 and 0 <= c < 4]


def placement(accuracy):
    neighbors = [landing_targets(z) for z in range(16)]
    table = np.array([row + [row[-1]] * (4 - len(row)) for row in neighbors])
    sizes = np.array([len(row) for row in neighbors])

    def sample(actions, own, uniform):
        result = actions.copy()
        miss = own & (uniform >= accuracy)
        z = actions[miss] % 16
        if len(z):
            index = ((uniform[miss] - accuracy) / (1 - accuracy) * sizes[z]).astype(int)
            result[miss] = actions[miss] // 16 * 16 + table[z, np.minimum(index, sizes[z]-1)]
        return result

    return sample


def specialize(kernel, opponent_parity):
    shot = MID_RALLY_ACTIONS.index('smash')
    joint = kernel.joint.copy()
    odds = kernel.log_odds.copy()
    joint[opponent_parity, :, shot*16:(shot+1)*16] *= 1.5
    joint[opponent_parity] /= joint[opponent_parity].sum(axis=-1, keepdims=True)
    odds[opponent_parity, :, shot] += np.log(1.5)
    return replace(kernel, joint=joint, log_odds=odds)


def run_case(kernel, policy, cohort, parity, budget, seed, other_policy=None, landing=None, trace=None):
    args = (kernel, policy, cohort.state_i.to_numpy(int), parity, budget, budget,
            cohort.opening_A.to_numpy(float), cohort.opening_B.to_numpy(float), seed)
    if other_policy is None and landing is None:
        result = rollout(*args, trace=trace)
    else:
        result = dual_rollout(*args, trace=trace, other_policy=other_policy, landing=landing)
    return summarize(result, 'A' if parity else 'B')


def cross_play(kernel, case, seed):
    percentile, parity, budget, cohort, counts, bellman, cql = case
    experience = lambda i, r, a, b, da, db, u: kernel.sample(i, r, u, controlled=True)
    controllers = {'Experience': [experience], 'Bellman': [bellman_callback(bellman[parity])], 'CQL': cql}
    opponents = {'Experience': [experience], 'Bellman': [bellman_callback(bellman[1-parity])], 'CQL': cql}
    fixed = dict(percentile=percentile, parity=parity, eligible=counts['sampled_population'])
    rows = []
    for name, policies in controllers.items():
        for opp, responses in opponents.items():
            for j, policy in enumerate(policies):
                for k, response in enumerate(responses):
                    _, summary = run_case(kernel, policy, cohort, parity, budget, seed, other_policy=response)
                    rows.append(dict(**fixed, policy=name, opponent=opp, seed_policy=42+j if name == 'CQL' else None,
                                     seed_opponent=42+k if opp == 'CQL' else None, **summary))
    # Relabel the exact same trial, including its opening costs and first hitter.
    mirrored = cohort.copy()
    mirrored[['opening_A', 'opening_B']] = cohort[['opening_B', 'opening_A']].to_numpy()
    side_1, _ = run_case(kernel, controllers['Bellman'][0], cohort, parity, budget, seed, other_policy=experience)
    side_2, _ = run_case(kernel, bellman_callback(bellman[1-parity]), mirrored, 1-parity, budget, seed,
                         other_policy=experience)
    np.testing.assert_array_equal(side_1, side_2)
    return rows


def execution_error(kernel, case, seed):
    percentile, parity, budget, cohort, _, bellman, cql = case
    policies = [('Bellman', -1, bellman_callback(bellman[parity]))]
    policies.extend(('CQL', k, policy) for k, policy in enumerate(cql, 42))
    rows, support = [], []
    for label, policy_seed, controller in policies:
        for accuracy in (1., .9, .8):
            bins = {key: np.zeros(5, dtype=int) for key in ('intended', 'executed_continuation')}

            def trace(ids, i, r, a, b, actions, da, db, out):
                own = r == parity
                observed = kernel.counts[i[own], actions[own]]
                bins['intended'][:] += np.bincount(np.digitize(observed, [1, 5, 10, 20]), minlength=5)
                continued = own & (out['reason'] != 0) & (out['reason'] != 1)
                executed = actions[continued] // 16 * 16 + out['i'][continued] % 16
                observed = kernel.counts[i[continued], executed]
                bins['executed_continuation'][:] += np.bincount(np.digitize(observed, [1, 5, 10, 20]), minlength=5)

            outcome, summary = run_case(kernel, controller, cohort, parity, budget, seed,
                                        landing=placement(accuracy), trace=trace)
            if accuracy == 1.:
                reference = outcome
                control, _ = run_case(kernel, controller, cohort, parity, budget, seed)
                np.testing.assert_array_equal(reference, control)
            gap = paired_difference(outcome, reference)
            fixed = dict(percentile=percentile, parity=parity, policy=label, policy_seed=policy_seed, accuracy=accuracy)
            rows.append(dict(**fixed, difference_vs_exact=gap['difference'], paired_se=gap['se'],
                             low=gap['ci_low'], high=gap['ci_high'], **summary))
            for measured, values in bins.items():
                for bottom, top, visits in zip([0, 1, 5, 10, 20], [0, 4, 9, 19, None], values):
                    support.append(dict(**fixed, measured=measured, support_min=bottom, support_max=top,
                                        visits=int(visits)))
    return rows, support


def specialist_comparison(kernel, cases, seed):
    first = cases[0]
    budget = first[2]
    model = specialize(kernel, 0)
    coarse = solve_value_grid(model, budget, budget, intervals=40)
    grid = solve_value_grid(model, budget, budget, intervals=80)
    residual = _independent_residual(grid, model, seed)
    if residual > 1e-10:
        raise ValueError('Specialist grid failed its independent Bellman residual check')
    rows = []
    for percentile, parity, budget, cohort, _, bellman, cql in cases:
        specific = model if parity else specialize(kernel, 1)
        refined_grid = grid if parity else SwappedGrid(grid)
        coarse_grid = coarse if parity else SwappedGrid(coarse)
        start = (cohort.state_i.to_numpy(int), budget-cohort.opening_A.to_numpy(), budget-cohort.opening_B.to_numpy())
        refined, _ = entry_values(refined_grid, specific, start, parity, 'exact-boundary')
        lowres, _ = entry_values(coarse_grid, specific, start, parity, 'exact-boundary')
        resolution_difference = float(np.mean(refined-lowres))
        numerics = dict(independent_residual=residual, mean_resolution_difference=resolution_difference,
                        max_query_resolution_difference=float(np.max(np.abs(refined-lowres))))
        new = bellman_callback(policy_for_grid(specific, refined_grid, 'exact-boundary'))
        old = bellman_callback(bellman[parity])
        original, _ = run_case(kernel, old, cohort, parity, budget, seed)
        frozen, _ = run_case(specific, old, cohort, parity, budget, seed)
        policies = [('Bellman (frozen)', -1, old), ('Bellman (adapted)', -1, new)]
        policies.extend(('CQL', j, policy) for j, policy in enumerate(cql, 42))
        for label, policy_seed, policy in policies:
            outcomes, summary = run_case(specific, policy, cohort, parity, budget, seed)
            gap = paired_difference(outcomes, frozen)
            grid_mc_error = (outcomes-refined).mean() if label == 'Bellman (adapted)' else None
            if grid_mc_error is not None and (abs(grid_mc_error) > .025 or abs(resolution_difference) > .02):
                raise ValueError('Specialist value unstable on the selected sample')
            rows.append(dict(percentile=percentile, parity=parity, policy=label, policy_seed=policy_seed,
                             baseline_general=original.mean(), difference_vs_frozen=gap['difference'],
                             paired_se=gap['se'], low=gap['ci_low'], high=gap['ci_high'],
                             grid_mc_error=grid_mc_error, **numerics, **summary))
    return rows


def recommendation_examples(kernel, case):
    percentile, parity, budget, cohort, _, bellman, _ = case
    cohort = cohort.drop_duplicates(['match_id', 'set_id', 'rally_id'])
    history = cohort.state_i.to_numpy(int)
    own, other = ('A', 'B') if parity else ('B', 'A')
    a, b = budget-cohort.opening_A.to_numpy(), budget-cohort.opening_B.to_numpy()
    turns = np.full(len(cohort), parity, dtype=int)
    policy = bellman[parity]
    values = np.concatenate([policy.action_values(history[j:j+256], turns[j:j+256], a[j:j+256], b[j:j+256])
                             for j in range(0, len(cohort), 256)])
    noisy = values.copy()
    for zone in range(16):
        noisy[:, zone::16] = .8 * values[:, zone::16] + .2 * np.stack(
            [values[:, neighbor::16] for neighbor in landing_targets(zone)]).mean(axis=0)
    costs = kernel.costs.cost_a if parity else kernel.costs.cost_b
    own_cost = costs[turns, history].reshape(values.shape)
    counts, masks = kernel.counts[history], kernel.masks[history]
    selected = policy(history, turns, a, b, None)
    rows = []

    def action_label(index):
        return MID_RALLY_ACTIONS[index//16].replace('_', ' ').capitalize() + f' Z{index%16+1}'

    for j, ((_, row), action) in enumerate(zip(cohort.iterrows(), selected)):
        if masks[j].sum() < 2:
            continue
        next_best = masks[j].copy()
        next_best[action] = False
        alternative = _choose(values[j], next_best, own_cost[j], counts[j])
        under_error = _choose(noisy[j], masks[j], own_cost[j], counts[j])
        rows.append(dict(percentile=percentile, parity=parity, match_id=row.match_id, set_id=row.set_id,
                         rally_id=row.rally_id, state=int(history[j]),
                         remaining_self=budget-row[f'opening_{own}'], remaining_opponent=budget-row[f'opening_{other}'],
                         action=action_label(action), alternative=action_label(alternative), support=counts[j, action],
                         value=values[j, action], alternative_value=values[j, alternative],
                         gap=values[j, action]-values[j, alternative], action_at_80=action_label(under_error),
                         changes_under_error=action != under_error))
    frame = pd.DataFrame(rows)
    examples = []
    for changed, group in frame[frame.support.ge(10)].groupby('changes_under_error'):
        examples.append(group.sort_values(['gap', 'support'], ascending=[bool(changed), False]).iloc[0].to_dict())
    return examples


def run(run_id, trials, seed, grid_specs=()):
    out = new_run(run_id)
    grid_runs = grid_selection(grid_specs)
    inputs = [LEDGER / 'ledger_opening.parquet', LEDGER / 'ledger_budget_table.csv', REFIT / 'config.json',
              REFIT / 'coefficients.csv', Path.cwd() / 'outputs/fatigue_terminal/baseline_train.npz']
    opening, table = pd.read_parquet(inputs[0]), pd.read_csv(inputs[1], float_precision='round_trip')
    cross, support, error, frontier, special, examples = [], [], [], [], [], []
    for model_id in MODELS:
        _, _, environments, _ = build_environments(Path.cwd(), model_id)
        kernel = environments['C']
        cases = list(evaluation_cases(model_id, opening, table, kernel, inputs, trials, seed, grid_runs))
        for case in cases:
            percentile, parity = case[:2]
            rng = seed + 500 + percentile + parity
            cross.extend(dict(model=model_id, **row) for row in cross_play(kernel, case, rng))
            rows, hist = execution_error(kernel, case, rng)
            error.extend(dict(model=model_id, **row) for row in rows)
            support.extend(dict(model=model_id, **row) for row in hist)
        special.extend(dict(model=model_id, **row) for row in specialist_comparison(kernel, cases[:2], seed+600))
        for case in cases[:2]:
            examples.extend(dict(model=model_id, **row) for row in recommendation_examples(kernel, case))
        frontier.extend(evaluate_frontier(model_id, environments['A'], opening, trials, seed+900))
        print(f'{model_id}: cross-play, placement and natural-end evaluations complete', flush=True)
    for name, rows in [('cross_play', cross), ('shot_placement', error), ('action_support', support),
                       ('smash_specialist', special), ('cost_win_frontier', frontier), ('examples', examples)]:
        pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)
    details = pd.DataFrame(cross)
    both = details[details.policy.eq('CQL') & details.opponent.eq('CQL')].copy()
    both['same_seed'] = both.seed_policy.eq(both.seed_opponent)
    both.groupby(['model', 'percentile', 'parity', 'same_seed']).model_win_value.agg(
        ['size', 'mean', 'min', 'max']).reset_index().to_csv(out / 'cross_play_seed_groups.csv', index=False)
    write_json(out / 'config.json', dict(trials=trials, seed=seed, placement=[1., .9, .8],
                                        cross_play_budgets=[25, 50], specialist_budget=25,
                                        grid_runs={f'{m}:{p}': name for (m,p), name in grid_runs.items()},
                                        specialist_smash_weight=1.5, specialist_win_odds=1.5))
    sources = [TOPIC / 'code/src' / f'{name}.py' for name in ('research_tactics', 'research_frontier',
               'research_dual_rollout', 'stamina_environment', 'research_bootstrap')]
    command = (f'python run.py exec -m src.research_tactics --run-id {run_id} --trials {trials} --seed {seed}'
               + ''.join(f' --bellman-run {s}' for s in grid_specs))
    finish_run(out, command,
               seed, inputs, sources, dict(cross_play=len(cross), placement=len(error), specialist=len(special),
                                           natural_end_policies=len(frontier)),
               'Cross-play compares frozen policies at p25 and p50. Specialist uses p25 equal budgets and hypothetical '
               'weights. Placement uses an assumed four-neighbor kernel on focal continuations. The natural-end '
               'frontier uses stationary strict hazards and reports nondominated evaluated deterministic candidates.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--trials', type=int, default=4096)
    p.add_argument('--seed', type=int, default=20261130)
    p.add_argument('--bellman-run', action='append', default=[], metavar='MODEL:PERCENTILE=RUN')
    a = p.parse_args()
    if a.trials < 2:
        p.error('at least two trials are required')
    torch.set_num_threads(2)
    run(a.run_id, a.trials, a.seed, a.bellman_run)
