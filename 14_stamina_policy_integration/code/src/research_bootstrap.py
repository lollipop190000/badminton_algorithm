"""Refit the environment by match while evaluating frozen policies."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_fixed_q_pipeline import crossfit_offsets
from src.budget_cql_contract import digest
from src.fatigue_baseline import Baseline, baseline_events, count_levels, probabilities_at_order
from src.integrated_stamina_refit import PRIOR, fit
from src.research_validation import DATA, LEDGER
from src.stamina_bellman_validate import load_validated_grid, policy_for_grid
from src.stamina_cql import StaminaCQLPolicy
from src.stamina_environment import FROZEN_DATASETS, REFIT, REPO, TOPIC, build_environments, condition_markov, rollout
from src.stamina_historical import finish_run, new_run, write_json
from src.stamina_policy_compare import QUANTILES, sample_entries, summarize


MODELS = ('M0_v2', 'M3_v2')
BUDGETS = (25, 50)
GRID_PREFIX = '20261125-stamina-bellman-'
GRID_RUNS = {('M0_v2', 25): GRID_PREFIX + 'm0-p25-codex',
             ('M3_v2', 25): GRID_PREFIX + 'm3-p25-boundary-codex',
             **{(m, 50): GRID_PREFIX + 'tier1-codex' for m in MODELS}}


def grid_selection(specs):
    chosen = GRID_RUNS.copy()
    for spec in specs:
        key, run_id = spec.split('=', 1)
        model, percentile = key.split(':', 1)
        binding = (model, int(percentile))
        if binding not in chosen:
            raise ValueError(f'Unknown model/percentile grid binding: {key}')
        chosen[binding] = run_id
    return chosen


def fixed_policies(model, percentile, budget, kernel, inputs, grid_runs, cql=None):
    grid_id = grid_runs[model, percentile]
    grid_record = TOPIC / 'results/runs' / grid_id
    inputs.extend(grid_record / f for f in ('RUN.json', 'stamina_bellman_validation.csv',
                                             'stamina_bellman_grid_artifacts.json'))
    bellman = {}
    for parity in (0, 1):
        grid = load_validated_grid(grid_id, model, percentile, percentile, parity,
                                   total_a=budget, total_b=budget)
        bellman[parity] = policy_for_grid(kernel, grid)
    if cql is None:
        cql_dir = TOPIC / 'results/runs' / f'20261125-stamina-cql-{model[:2].lower()}-training'
        record = cql_dir / 'RUN.json'
        outputs = {x['path']: x['sha256'] for x in json.loads(record.read_text(encoding='utf-8'))['outputs']}
        inputs.append(record)
        cql = []
        for seed in range(42, 47):
            path = cql_dir / f'stamina_cql_policy_seed{seed}.pt'
            if digest(path) != outputs[path.name]:
                raise ValueError(f'Checkpoint checksum mismatch: {path}')
            inputs.append(path)
            cql.append(StaminaCQLPolicy(path, kernel.masks, kernel.costs.metadata['fingerprint']))
    return bellman, cql


def evaluation_cases(model, opening, table, kernel, inputs, trials, seed, grid_runs):
    opening = opening[opening.model_id.eq(model)]
    selected = table[table.model_id.eq(model) & table.definition.eq('hybrid')].set_index('percentile')
    budgets = selected.loc[list(QUANTILES), 'budget_J_per_kg'].to_numpy()
    # The stored grid domain is defined in the original 51-feature data contract.
    data = Path.cwd() / 'outputs/budget_cql/runs' / FROZEN_DATASETS[model]
    contract = data / 'dataset_contract.json'
    inputs.extend([contract, data / 'costs.npz', data / 'common_mask.npy'])
    domain = json.loads(contract.read_text(encoding='utf-8'))['budget_scale']
    cql = None
    for percentile in BUDGETS:
        budget = budgets[QUANTILES.index(percentile)]
        bellman, cql = fixed_policies(model, percentile, budget, kernel, inputs, grid_runs, cql)
        for parity in (0, 1):
            cohort, counts = sample_entries(opening, parity, budgets, (percentile, percentile), trials,
                                            seed + percentile + parity, domain=domain)
            yield percentile, parity, budget, cohort, counts, bellman, cql


def refit_components(events, baseline):
    order = baseline.order
    contextual = probabilities_at_order(count_levels(events), baseline.alphas, order)
    actor = contextual[0, np.arange(4096) % (16**order)].reshape(4096, 8, 18)
    probability = np.stack([actor.copy(), actor.copy()])
    probability[0, :, :, [16, 17]] = probability[0, :, :, [17, 16]]
    return condition_markov(probability)


def terminal_coefficients(terminals, offset, model, scale, weights):
    tag = model[:2]
    h, o = terminals[[f'{tag}_D_H', f'{tag}_D_R']].to_numpy(float).T
    design = np.column_stack([np.ones(len(terminals)), -h/scale, o/scale])
    rows = np.repeat(np.arange(len(terminals)), weights)
    coefficients, _ = fit(terminals.action_index.to_numpy(int)[rows], design[rows], offset[rows],
                          terminals.y.to_numpy(float)[rows], 8)
    return coefficients


def estimate_kernel(kernel, components, coef, scale):
    return replace(kernel, joint=components.joint, terminal_mass=components.terminal_mass,
                   log_odds=components.log_odds + coef[:, 0], self_slope=coef[:, 1]/scale,
                   opp_slope=coef[:, 2]/scale)


def evaluate(kernel, policy, cohort, parity, budget, seed, trace=None):
    return rollout(kernel, policy, cohort.state_i.to_numpy(int), parity, budget, budget,
                   cohort.opening_A.to_numpy(float), cohort.opening_B.to_numpy(float), seed, trace=trace)


def bellman_callback(policy):
    return lambda i, r, a, b, da, db, u: policy(i, r, a, b, u)


def run(run_id, repeats, trials, seed, grid_specs=()):
    out = new_run(run_id)
    grid_runs = grid_selection(grid_specs)
    files = [DATA / 'splits/train.csv', REFIT / 'conditional_predictions.parquet', REFIT / 'config.json',
             Path.cwd() / 'outputs/fatigue_terminal/baseline_train.npz', LEDGER / 'ledger_opening.parquet',
             LEDGER / 'ledger_budget_table.csv', REFIT / 'coefficients.csv', REPO / PRIOR / 'protocol.json']
    frame = pd.read_csv(files[0], low_memory=False)
    events = baseline_events(frame, 'train')
    terminals = pd.read_parquet(files[1]).query("split == 'train'")
    settings = json.loads(files[2].read_text(encoding='utf-8'))
    baseline = Baseline.load(files[3])
    opening, table = pd.read_parquet(files[4]), pd.read_csv(files[5], float_precision='round_trip')
    archived = pd.read_csv(files[6], float_precision='round_trip')
    protocol = json.loads(files[7].read_text(encoding='utf-8'))
    fold_args = dict(seed=protocol['seed'], folds=protocol['folds'])
    original_offset, fold = crossfit_offsets(terminals, events, baseline, **fold_args)
    np.testing.assert_allclose(original_offset, terminals.baseline_offset, atol=1e-12, rtol=0)
    terminals[['match_id']].assign(fold=fold).drop_duplicates().sort_values('match_id').to_csv(
        out / 'match_folds.csv', index=False)
    scale = settings['d_star_J_per_kg']
    matches = sorted(frame.match_id.unique())
    by_match = [np.flatnonzero(events.match_id.eq(match)) for match in matches]
    terminal_matches = pd.Index(matches).get_indexer(terminals.match_id)
    if (terminal_matches < 0).any():
        raise ValueError('Terminal fit rows contain a non-training match')
    selected = np.random.default_rng(seed).integers(len(matches), size=(repeats, len(matches)))
    pd.DataFrame(np.asarray(matches)[selected]).to_csv(out / 'match_draws.csv', index_label='replicate')
    rows = []
    for model in MODELS:
        _, _, environments, original = build_environments(Path.cwd(), model)
        kernel = environments['C']
        # When every match has weight one the probability fit must reproduce the saved baseline.
        reconstructed = refit_components(events, baseline)
        np.testing.assert_allclose(reconstructed.q, original.q, atol=1e-13, rtol=0)
        coef = terminal_coefficients(terminals, original_offset, model, scale, np.ones(len(terminals), dtype=int))
        original_coef = archived.loc[archived.model.eq(model[:2])].set_index('shot_type').loc[
            settings['shot_order'], ['a', 'beta', 'gamma']].to_numpy()
        np.testing.assert_allclose(coef, original_coef, atol=1e-6, rtol=0)
        cases = list(evaluation_cases(model, opening, table, kernel, files, trials, seed, grid_runs))
        for replicate in range(-1, repeats):
            if replicate < 0:
                experiment = kernel
            else:
                draw = selected[replicate]
                sampled = events.iloc[np.concatenate([by_match[j] for j in draw])]
                components = refit_components(sampled, baseline)
                multiplicity = np.bincount(draw, minlength=len(matches))
                offsets, _ = crossfit_offsets(terminals, events, baseline, **fold_args,
                                               match_weights=dict(zip(matches, multiplicity)))
                coefficients = terminal_coefficients(terminals, offsets, model, scale, multiplicity[terminal_matches])
                experiment = estimate_kernel(kernel, components, coefficients, scale)
            for percentile, parity, budget, cohort, counts, bellman, cql in cases:
                draw_seed = seed + 1000 + percentile + parity
                policies = [bellman_callback(bellman[parity]), *cql]
                focal = 'A' if parity == 1 else 'B'
                values = [summarize(evaluate(experiment, policy, cohort, parity, budget, draw_seed),
                                    focal)[1]['model_win_value'] for policy in policies]
                rows.append(dict(model=model, replicate=replicate, percentile=percentile, parity=parity,
                                 eligible=counts['sampled_population'], trials=trials, bellman=values[0],
                                 cql_mean=np.mean(values[1:]), difference=values[0]-np.mean(values[1:])))
            if replicate % 10 == 0:
                print(f'{model}: finished replicate {replicate + 1}/{repeats}', flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / 'bootstrap_cases.csv', index=False)
    summary = []
    averaged = results.groupby(['model', 'percentile', 'replicate']).difference.mean().reset_index()
    for (model, p), group in averaged.groupby(['model', 'percentile']):
        reference = group.loc[group.replicate.eq(-1), 'difference'].item()
        draws = group.loc[group.replicate.ge(0), 'difference']
        lo, median, hi = draws.quantile([.025, .5, .975])
        summary.append(dict(model=model, percentile=p, reference=reference, median=median, low=lo, high=hi,
                            reversed_fraction=((draws*reference) < 0).mean(), tie_fraction=(draws == 0).mean()))
    pd.DataFrame(summary).to_csv(out / 'bootstrap_summary.csv', index=False)
    write_json(out / 'config.json', dict(seed=seed, repeats=repeats, trials=trials, percentiles=BUDGETS,
                                        cql_seeds=list(range(42, 47)), weights='uniform over the two initial turns',
                                        grid_runs={f'{m}:{p}': name for (m,p), name in grid_runs.items()}))
    sources = [TOPIC / 'code/src/research_bootstrap.py', TOPIC / 'code/src/research_validation.py',
               REPO / '05_energy_budget/code/scripts/run_fixed_q_pipeline.py',
               REPO / '12_integrated_stamina_refit/code/src/integrated_stamina_refit.py']
    command = (f'python run.py exec -m src.research_bootstrap --run-id {run_id} --repeats {repeats} '
               f'--trials {trials} --seed {seed}' + ''.join(f' --bellman-run {s}' for s in grid_specs))
    finish_run(out, command, seed, files, sources,
               dict(repeats=repeats, trials_per_case=trials, match_count=len(matches)),
               'Equal p25 and p50 only. Policies, costs, action support, start states and random numbers are fixed. '
               'Empirical percentiles reflect match refits with finite paired simulation error.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--repeats', type=int, default=80)
    p.add_argument('--trials', type=int, default=1024)
    p.add_argument('--seed', type=int, default=20261130)
    p.add_argument('--bellman-run', action='append', default=[], metavar='MODEL:PERCENTILE=RUN')
    a = p.parse_args()
    if min(a.repeats, a.trials) < 1:
        p.error('repeats and trials must be positive')
    torch.set_num_threads(2)
    run(a.run_id, a.repeats, a.trials, a.seed, a.bellman_run)
