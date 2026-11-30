"""Compare forced exhaustion with natural termination on identical openings."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from solver import load_values

ROOT = Path(__file__).resolve().parents[4]
REPO = ROOT
RUNTIME = REPO / '.runtime'
sys.path.insert(0, str(RUNTIME))

from src.energy_strategy import _choose
from src.estimate_markov_q import MID_RALLY_ACTIONS
from src.fatigue_baseline import actor_event_index, baseline_events, fit_baseline
from src.ledger import load_ledger, source_files
from src.research_frontier import NaturalEndModel, nondominated
from src.stamina_bellman import StaminaValueGrid, _grid_edges, solve_value_grid
from src.stamina_bellman_validate import BoundaryExactPolicy
from src.stamina_environment import FROZEN_DATASETS, REFIT, build_environments, condition_markov


WEIGHTS = (0., .00005, .0001, .0002, .0004, .0008, .0012, .0018, .0025,
           .0035, .005, .0075, .01, .02)
PERCENTILES = (25, 50, 90)
SEED = 20261201


def as_stationary(kernel):
    shot = np.arange(8)[None, None, :]
    hazards = kernel.hazards_at(np.arange(4096)[None, :, None], np.arange(2)[:, None, None], shot, 0., 0.)
    return NaturalEndModel(replace(kernel, strict_hazards=hazards, exhaust=False))


def heldout_environment(kernel, train_components, test_components):
    return replace(kernel, joint=test_components.joint, terminal_mass=test_components.terminal_mass,
                   log_odds=test_components.log_odds + (kernel.log_odds - train_components.log_odds),
                   exhaust=False)


def assert_exchange_symmetry(kernel):
    for array in (kernel.joint, kernel.log_odds, kernel.terminal_mass):
        np.testing.assert_allclose(array[0], array[1], atol=1e-12, rtol=0)
    cost = kernel.costs
    np.testing.assert_array_equal(cost.cost_a, cost.cost_b[::-1])
    np.testing.assert_array_equal(cost.terminal_a, cost.terminal_b[::-1])


def action_values(model, reward, policy=None):
    _, vb, _, _ = model.solve(reward, policy)
    return reward[1] + model.cont[1] * vb[model.follow]


def select(kernel, history, values):
    own = kernel.costs.cost_a[1, history].reshape(values.shape)
    return np.array([_choose(q, kernel.masks[i], c, kernel.counts[i])
                     for i, q, c in zip(history, values, own)], dtype=np.int16)


class NaturalLoadPolicy:
    def __init__(self, kernel, cap, intervals):
        self.kernel = kernel
        self.cap = cap
        edges = _grid_edges(kernel, 1, cap / intervals, cap / intervals)
        self.values, residual = load_values(kernel.terminal_mass, kernel.log_odds, kernel.self_slope,
                                            kernel.opp_slope, edges, cap, intervals, 1)
        self.grid = StaminaValueGrid(self.values, cap, cap, 'A', residual, 'natural-load')

    def scores(self, history, load_a, load_b):
        kernel = self.kernel
        r = np.ones(len(history), dtype=int)
        cap = self.cap
        hazards = kernel.hazards_at(history[:, None], r[:, None], np.arange(8),
                                    np.minimum(load_a[:, None], cap), np.minimum(load_b[:, None], cap))
        a = np.maximum(0., cap - load_a[:, None, None] - kernel.costs.cost_a[1, history])
        b = np.maximum(0., cap - load_b[:, None, None] - kernel.costs.cost_b[1, history])
        nxt = (history[:, None, None] % 256) * 16 + np.arange(16)
        future = self.grid.query(nxt, a, b)[..., 0]
        return (hazards[..., 1, None] + hazards[..., 2, None] * future).reshape(len(history), 128)

    def choose(self, history, a, b):
        return np.concatenate([select(self.kernel, history[i:i+256], self.scores(history[i:i+256], a[i:i+256],
                                                                                b[i:i+256]))
                               for i in range(0, len(history), 256)])


def hard_first_actions(kernel, openings, budgets, intervals, log):
    actions = {}
    for percentile, total in sorted(budgets.items()):
        started = perf_counter()
        grid = solve_value_grid(kernel, total, total, intervals=intervals)
        eligible = (openings.own < total) & (openings.other < total)
        frame = openings.loc[eligible]
        policy = BoundaryExactPolicy(kernel, grid)
        action = policy(frame.state_i.to_numpy(int), np.ones(len(frame), int),
                        total - frame.own.to_numpy(), total - frame.other.to_numpy(), None)
        actions[percentile] = pd.Series(action, index=frame.index)
        log(dict(percentile=percentile, grid=intervals, residual=grid.max_residual,
                 seconds=perf_counter() - started))
    return actions


def opening_frame(ledger):
    frame = ledger.opening.copy().reset_index(drop=True)
    frame['own'] = np.where(frame.parity.eq(1), frame.opening_A, frame.opening_B)
    frame['other'] = np.where(frame.parity.eq(1), frame.opening_B, frame.opening_A)
    return frame


def path_means(kernel, frame, first, controller, trials, seed):
    """Use the same uniforms by opening, trial and stroke across first actions."""
    count = len(frame)
    if count == 0:
        return np.empty((0, 4))
    history = np.repeat(frame.state_i.to_numpy(int), trials)
    own = np.repeat(frame.own.to_numpy(float), trials)
    other = np.repeat(frame.other.to_numpy(float), trials)
    start_a, start_b = own.copy(), other.copy()
    chosen = np.repeat(first, trials)
    outcome = np.full(len(history), np.nan)
    cap = controller.cap
    rng = np.random.default_rng(seed)
    steps = np.zeros(len(history), dtype=int)
    for stroke in range(10000):
        active = np.flatnonzero(np.isnan(outcome))
        if not len(active):
            break
        turn = stroke % 2 == 0
        i, a, b = history[active], own[active], other[active]
        r = np.full(len(active), int(turn))
        action_u = rng.random(len(history))[active]
        end_u = rng.random(len(history))[active]
        if stroke == 0:
            action = chosen[active]
        elif turn:
            action = controller.choose(i, a, b)
        else:
            action = kernel.sample(i, r, action_u)
        step = kernel.step(i, r, -a, -b, action, end_u, np.minimum(a, cap), np.minimum(b, cap))
        history[active] = step['i']
        own[active] += step['cost_a']
        other[active] += step['cost_b']
        steps[active] += 1
        end = step['reason'] >= 0
        if not np.isin(step['reason'][end], [0, 1]).all():
            raise ValueError('A natural-end simulation returned an exhaustion outcome')
        outcome[active[end]] = step['reason'][end] == 0
    if not np.isfinite(outcome).all():
        raise RuntimeError('Rally did not terminate')
    return np.column_stack((outcome, own - start_a, other - start_b, steps)).reshape(count, trials, 4).mean(1)


def match_interval(df, col, seed=SEED):
    samples = df.groupby('match_id')[col].agg(['sum', 'count']).to_numpy()
    draws = np.random.default_rng(seed).integers(len(samples), size=(10000, len(samples)))
    sums = samples[draws].sum(axis=1)
    return np.quantile(sums[:, 0] / sums[:, 1], [.025, .975])


def report_pairs(frame, hard, natural, eval_name, model, slope, budgets, support):
    outputs = []
    for percentile, actions in hard.items():
        picked = frame.loc[frame.index.intersection(actions.index)].copy()
        idx, history = picked.index, picked.state_i.to_numpy(int)
        h, n = actions.loc[idx].to_numpy(), natural.loc[idx].to_numpy()
        picked['hard_action'], picked['natural_action'] = h, n
        picked['hard_count'], picked['natural_count'] = support[history, h], support[history, n]
        picked['other_remaining_ratio'] = (budgets[percentile] - picked.other) / budgets[percentile]
        picked['other_remaining_group'] = pd.cut(picked.other_remaining_ratio, [0, .25, .5, 1],
                                                  labels=['0-25%', '25-50%', '50-100%'])
        outputs.append(picked.assign(model=model, slope=slope, evaluation=eval_name, percentile=percentile))
    return outputs


def add_scores(picked, scores):
    h, n = picked.hard_action.to_numpy(), picked.natural_action.to_numpy()
    states = picked.state_i.to_numpy(int)
    for name, score in scores.items():
        picked[f'hard_{name}'] = score[states, h]
        picked[f'natural_{name}'] = score[states, n]


def add_simulated_scores(picked, kernel, controller, trials):
    for tag in ('hard', 'natural'):
        action = picked[f'{tag}_action'].to_numpy()
        values = path_means(kernel, picked, action, controller, trials, SEED)
        for j, metric in enumerate(('win', 'own_cost', 'other_cost', 'steps')):
            picked[f'{tag}_{metric}'] = values[:, j]


def summary_table(details):
    rows = []
    grouped = details.groupby(['model', 'slope', 'evaluation', 'percentile'], sort=False)
    for keys, group in grouped:
        parts = [('all', group), *group.groupby('other_remaining_group', observed=True)]
        for label, frame in parts:
            metrics = dict(entries=len(frame), matches=frame.match_id.nunique(),
                           changed=(frame.hard_action != frame.natural_action).mean(),
                           shot_changed=(frame.hard_action // 16 != frame.natural_action // 16).mean(),
                           hard_zero_support=frame.hard_count.eq(0).mean(),
                           natural_zero_support=frame.natural_count.eq(0).mean(),
                           both_supported=(frame.hard_count.gt(0) & frame.natural_count.gt(0)).mean())
            metrics['hard_opponent_cost_higher'] = (frame.hard_other_cost > frame.natural_other_cost + 1e-10).mean()
            for metric in ('win', 'own_cost', 'other_cost'):
                delta = frame[f'natural_{metric}'] - frame[f'hard_{metric}']
                metrics[f'hard_{metric}'] = frame[f'hard_{metric}'].mean()
                metrics[f'natural_{metric}'] = frame[f'natural_{metric}'].mean()
                metrics[f'delta_{metric}'] = delta.mean()
                if frame.match_id.nunique() >= 2:
                    metrics[f'{metric}_lo'], metrics[f'{metric}_hi'] = match_interval(frame.assign(delta=delta), 'delta')
            rows.append(dict(zip(('model', 'slope', 'evaluation', 'percentile'), keys),
                             stratum=str(label), **metrics))
    return pd.DataFrame(rows)


def frontier(model_id, train, test, train_kernel, openings):
    rows = []
    h = np.arange(4096)
    evaluation = {'train_Q': (train, openings[openings.split.eq('train')]),
                  'test_Q': (test, openings[openings.split.eq('test')])}
    for weight in WEIGHTS:
        q = action_values(train, train.win - weight * train.a)
        policy = select(train_kernel, h, q)
        for scope, (model, cohort) in evaluation.items():
            i = cohort.state_i.to_numpy(int)
            win = model.solve(model.win, policy)[0][i]
            own = model.solve(model.a, policy)[0][i] + cohort.own.to_numpy()
            other = model.solve(model.b, policy)[0][i] + cohort.other.to_numpy()
            if weight == 0:
                base = (win, own)
                if scope == 'train_Q':
                    train_base = base
                else:
                    test_base = base
            base = train_base if scope == 'train_Q' else test_base
            outcome = cohort.assign(win=win - base[0], cost=own - base[1])
            win_lo, win_hi = match_interval(outcome, 'win')
            cost_lo, cost_hi = match_interval(outcome, 'cost')
            rows.append(dict(model=model_id, evaluation=scope, weight=weight, entries=len(i),
                             win=win.mean(), own_cost=own.mean(), other_cost=other.mean(),
                             delta_win=outcome.win.mean(), delta_cost=outcome.cost.mean(),
                             win_lo=win_lo, win_hi=win_hi, cost_lo=cost_lo, cost_hi=cost_hi))
    result = pd.DataFrame(rows)
    result['nondominated'] = False
    for _, f in result.groupby('evaluation'):
        indices = nondominated(list(zip(f.own_cost, f.win)))
        result.loc[f.index[indices], 'nondominated'] = True
    return result


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(args, out):
    raw_test = REPO / '01_data_16zone/results/splits/test.csv'
    test_events = baseline_events(pd.read_csv(raw_test), 'test')
    test_counts = np.zeros((4096, 8, 18), dtype=int)
    events = actor_event_index(test_events)
    np.add.at(test_counts, (test_events.state_i.to_numpy(int), events // 18, events % 18), 1)
    support = test_counts[:, :, :16].reshape(4096, 128)
    log_rows, recommendations, frontiers, convergence = [], [], [], []
    inputs = {REFIT / 'coefficients.csv', REFIT / 'config.json', RUNTIME / 'outputs/fatigue_terminal/baseline_train.npz'}
    for model_id in FROZEN_DATASETS:
        system, _, env, train_parts = build_environments(RUNTIME, model_id)
        # Use the original smoothing parameters without retuning on the test matches.
        stored = system.transition.baseline
        test_base = fit_baseline(test_events, stored.order, stored.alphas, stored.tau, fit_scope='test')
        test_parts = condition_markov(test_base.probability)
        ledger = load_ledger(RUNTIME, model_id, env['C0'].costs)
        inputs.update(source_files(REPO, model_id).values())
        from src.stamina_environment import FROZEN_DATASETS as frozen
        dataset = RUNTIME / 'outputs/budget_cql/runs' / frozen[model_id]
        inputs.update(dataset / name for name in ('costs.npz', 'common_mask.npy'))
        budgets = {p: ledger.budgets[j] for j, p in enumerate((25, 50, 75, 90)) if p in PERCENTILES}
        openings = opening_frame(ledger)
        cohorts = {'train_Q': openings.loc[openings.split.eq('test')],
                   'test_Q': openings.loc[openings.split.eq('test')]}
        for key in ('C0', 'C'):
            kernel = env[key]
            assert_exchange_symmetry(kernel)
            test_kernel = heldout_environment(kernel, train_parts, test_parts)
            assert_exchange_symmetry(test_kernel)

            def log(data):
                rec = dict(model=model_id, slope=key, **data)
                log_rows.append(rec)
                print(rec, flush=True)

            hard = hard_first_actions(kernel, openings, budgets, args.grid, log)
            if key == 'C0':
                train, test = as_stationary(kernel), as_stationary(test_kernel)
                states = np.arange(4096)
                policy = select(kernel, states, action_values(train, train.win))
                natural = pd.Series(policy[openings.state_i], index=openings.index)
                frontiers.append(frontier(model_id, train, test, kernel, openings))
                small = hard_first_actions(kernel, openings, budgets, args.coarse_grid, log)
                for p in PERCENTILES:
                    entries = cohorts['test_Q'].index.intersection(hard[p].index)
                    convergence.append(dict(model=model_id, slope=key, comparison='hard_grid',
                                            percentile=p, entries=len(entries),
                                            different=(hard[p].loc[entries] != small[p].loc[entries]).mean()))
                for evaluation, markov in [('train_Q', train), ('test_Q', test)]:
                    scores = {m: action_values(markov, reward, policy) for m, reward in
                              [('win', markov.win), ('own_cost', markov.a), ('other_cost', markov.b)]}
                    for rows in report_pairs(cohorts[evaluation], hard, natural, evaluation, model_id, key,
                                             budgets, support if evaluation == 'test_Q' else kernel.counts):
                        add_scores(rows, scores)
                        if evaluation == 'train_Q' and (rows.natural_win < rows.hard_win - 2e-9).any():
                            raise ValueError('Stationary natural policy failed optimality check')
                        recommendations.append(rows)
                continue

            end = ledger.events.loc[ledger.events.split.eq('train') & ledger.events.terminal.eq(1)]
            loads = end[['state_D_A', 'state_D_B']].to_numpy().ravel()
            cap, alternate_cap = np.quantile(loads, [.99, .975])
            test_openings = cohorts['test_Q']
            i = test_openings.state_i.to_numpy(int)
            a, b = test_openings.own.to_numpy(), test_openings.other.to_numpy()
            candidates = [('main', cap, args.load_grid), ('coarse', cap, args.coarse_load_grid),
                          ('lower_cap', alternate_cap, args.load_grid)]
            chosen = {}
            for tag, limit, intervals in candidates:
                started = perf_counter()
                controller = NaturalLoadPolicy(kernel, limit, intervals)
                chosen[tag] = controller.choose(i, a, b)
                log(dict(kind=tag, cap=limit, grid=intervals, residual=controller.grid.max_residual,
                         seconds=perf_counter() - started))
                if tag == 'main':
                    main = controller
                del controller
            for tag in ('coarse', 'lower_cap'):
                convergence.append(dict(model=model_id, slope=key, comparison=tag, percentile=None,
                                        entries=len(i), different=(chosen['main'] != chosen[tag]).mean()))
            natural = pd.Series(chosen['main'], index=test_openings.index)
            for evaluation, markov in [('train_Q', replace(kernel, exhaust=False)), ('test_Q', test_kernel)]:
                for rows in report_pairs(cohorts[evaluation], hard, natural, evaluation, model_id, key,
                                         budgets, support if evaluation == 'test_Q' else kernel.counts):
                    started = perf_counter()
                    add_simulated_scores(rows, markov, main, args.trials)
                    recommendations.append(rows)
                    log(dict(kind='rollout', evaluation=evaluation, percentile=int(rows.percentile.iloc[0]),
                             rows=len(rows), seconds=perf_counter() - started))
            del main

    details = pd.concat(recommendations, ignore_index=True)
    for tag in ('hard', 'natural'):
        details[f'{tag}_shot'] = details[f'{tag}_action'].floordiv(16).map(dict(enumerate(MID_RALLY_ACTIONS)))
        details[f'{tag}_zone'] = details[f'{tag}_action'].mod(16) + 1
    details.to_parquet(out / 'first_actions.parquet', index=False)
    summary_table(details).to_csv(out / 'summary.csv', index=False)
    pd.concat(frontiers, ignore_index=True).to_csv(out / 'cost_frontier.csv', index=False)
    pd.DataFrame(convergence).to_csv(out / 'sensitivity.csv', index=False)
    pd.DataFrame(log_rows).to_csv(out / 'solver_checks.csv', index=False)
    bindings = sorted(inputs | {Path(__file__), Path(__file__).with_name('solver.py'),
                                Path(__file__).with_name('PROTOCOL.md')}
                      | {RUNTIME / 'src' / f'{name}.py' for name in ('energy_strategy', 'estimate_markov_q',
                         'estimate_parity_markov', 'fatigue_baseline', 'ledger', 'research_frontier',
                         'stamina_bellman', 'stamina_bellman_validate', 'stamina_environment',
                         'budget_policy_comparison', 'budget_cql_contract')})
    metadata = dict(run_id=out.name, status='completed', seed=SEED, python=platform.python_version(),
                    args=vars(args), command=sys.argv, evaluation_matches=test_events.match_id.nunique(),
                    evaluation_events=len(test_events),
                    inputs={str(p.relative_to(ROOT)): hash_file(p) for p in bindings},
                    outputs={p.name: hash_file(p) for p in sorted(out.iterdir())})
    (out / 'RUN.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--grid', type=int, default=32)
    parser.add_argument('--coarse-grid', type=int, default=16)
    parser.add_argument('--load-grid', type=int, default=32)
    parser.add_argument('--coarse-load-grid', type=int, default=16)
    parser.add_argument('--trials', type=int, default=32)
    args = parser.parse_args()
    if not args.run_id or not args.run_id.replace('-', '').replace('_', '').isalnum():
        parser.error('Provide a unique alphanumeric run ID, with optional dashes and underscores')
    if min(args.grid, args.coarse_grid, args.load_grid, args.coarse_load_grid) < 2 or args.trials < 1:
        parser.error('Grid sizes must be at least 2 and trials at least 1')
    out = ROOT / '14_stamina_policy_integration/results/runs' / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    run(args, out)
