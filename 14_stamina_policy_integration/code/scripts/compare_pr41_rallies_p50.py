"""Run matched p50/p50 rallies against the PR #41 opponent."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.budget_cql_contract import digest
from src.estimate_markov_q import MID_RALLY_ACTIONS, RALLY_COLUMNS
from src.incoming_bellman import IncomingGrid, IncomingPolicy
from src.incoming_experiment import pairs_for_grid, start_values
from src.incoming_rollout import SEED, run_case
from src.ledger import load_ledger
from src.rare_simulation import checkpoint_policy
from src.stamina_bellman import StaminaValueGrid
from src.stamina_environment import REPO, TOPIC, build_environments
from src.strength_rollout import StrengthCohort


SEEDS = tuple(range(42, 47))
BELL = 'incoming'
CQL = tuple(f'cql53_seed{seed}' for seed in SEEDS)


def status(message):
    print(f'{time.strftime("%H:%M:%S")} {message}', flush=True)


def load_opponent(profile):
    with np.load(profile, allow_pickle=False) as table:
        if tuple(table['shot_labels']) != tuple(MID_RALLY_ACTIONS):
            raise ValueError('PR #41 profile action order differs from the simulator')
        joint = (table['pi'][..., None] * table['target']).reshape(256, 8, 128)
    if not np.isfinite(joint).all() or (joint < 0).any():
        raise ValueError('Invalid PR #41 probabilities')
    np.testing.assert_allclose(joint.sum(-1), 1., atol=1e-12, rtol=0.)
    cdf = joint.cumsum(axis=-1)
    cdf[..., -1] = 1.
    return cdf


def sample(cdf, history, previous, draws):
    history = history % 256
    lower = np.zeros(len(history), dtype=int)
    upper = np.full(len(history), 127, dtype=int)
    for _ in range(7):
        middle = (lower + upper) // 2
        right = draws >= cdf[history, previous, middle]
        lower = np.where(right, middle + 1, lower)
        upper = np.where(right, upper, middle)
    return lower


def verify_opponent(hits, rallies, cdf):
    rng = np.random.default_rng(rallies.path_seed.iat[0])
    previous = rallies.opening_incoming.to_numpy(copy=True)
    shot_id = {shot: i for i, shot in enumerate(MID_RALLY_ACTIONS)}
    for _, stroke in hits.groupby('stroke_no', sort=False):
        ids = stroke.trial.to_numpy()
        np.testing.assert_array_equal(stroke.previous_shot, previous[ids])
        draws = rng.random(len(rallies))
        rng.random(len(rallies))  # the matching terminal draw is consumed by the simulator
        other = stroke.loc[~stroke.controlled]
        received = other.previous_shot.map(shot_id).to_numpy(dtype=int)
        recorded = other.selected_shot.map(shot_id).to_numpy(dtype=int) * 16 + other.target_zone - 1
        np.testing.assert_array_equal(recorded, sample(cdf, other.state_i.to_numpy(), received,
                                                      draws[other.trial.to_numpy()]))
        previous[ids] = stroke.selected_shot.to_numpy()


def run(args):
    torch.set_num_threads(4)
    metadata = json.loads((args.grid.parent / 'grid.json').read_text())
    if (metadata['model'], metadata['strength'], metadata['policy'], metadata['opponent_pr'],
            metadata['budget_quantiles']) != (args.model, 'high', 'incoming', 41, [50, 50]):
        raise ValueError('Unexpected Bellman grid configuration')
    grid_hash = digest(args.grid)
    if grid_hash != metadata['raw_sha256']:
        raise ValueError('Bellman grid SHA-256 differs from grid.json')
    run_root = TOPIC / 'results/runs'
    penalty_file = run_root / '20261209-response-strengths-v1/calibration/high/penalties.npz'
    if digest(args.profile) != metadata['profile_sha256'] or digest(penalty_file) != metadata['penalty_sha256']:
        raise ValueError('Opponent or high penalties differ from the Bellman inputs')
    with np.load(penalty_file, allow_pickle=False) as table:
        penalty = table['context']
    cdf = load_opponent(args.profile)
    status(f'Loading the {args.model} environment, verified grid, and five existing CQL checkpoints')
    runtime = REPO / '.runtime'
    kernel = build_environments(runtime, args.model)[2]['C']
    cohort = StrengthCohort(runtime, load_ledger(REPO, args.model, kernel.costs), args.model)
    values = np.load(args.grid, mmap_mode='r', allow_pickle=False)
    if list(values.shape) != metadata['shape'] or str(values.dtype) != metadata['dtype']:
        raise ValueError('Restored grid shape differs from metadata')
    base = StaminaValueGrid(values, *metadata['total_budgets'], 'A',
                            metadata['attempts'][-1]['solver_residual'], 'incoming')
    grid = IncomingGrid(base, 4096, 8, 8, 8)
    checkpoints = {name: checkpoint_policy(run_root, args.model, seed, kernel, 'cpu')
                   for name, seed in zip(CQL, SEEDS, strict=True)}
    checkpoint_hashes = {name: item[1] for name, item in checkpoints.items()}
    shared_inputs = dict(model=args.model, environment='C', grid_sha256=grid_hash,
                         total_budgets=metadata['total_budgets'], profile_sha256=metadata['profile_sha256'],
                         penalty_sha256=metadata['penalty_sha256'], cql_checkpoint_sha256=checkpoint_hashes,
                         cost_fingerprint=kernel.costs.metadata['fingerprint'])
    raw_dir = args.out / 'raw'
    cases = sorted(pairs_for_grid(cohort, 50, 50), key=lambda case: case.condition)
    records, differences = [], []
    start_columns = [*RALLY_COLUMNS, 'trial', 'opening_state', 'opening_A', 'opening_B', 'opening_incoming', 'path_seed']
    try:
        for case in cases:
            policies = {BELL: IncomingPolicy(kernel, grid, penalty, focal_parity=case.parity).choose,
                        **{name: item[0] for name, item in checkpoints.items()}}
            case_inputs = dict(shared_inputs, condition=case.condition, archive_sha256=digest(case.archive),
                               path_seed=SEED + 1000 * case.condition + 1)
            reference = None
            payoffs = {}
            for name, policy in policies.items():
                status(f'Condition {case.condition:02}, {name}, {len(case.entries):,} rallies')
                label = f'condition_{case.condition:02}'
                shard = raw_dir / name / label
                marker = args.out / 'rollout' / name / (label + '.json')
                inputs = dict(case_inputs, policy=name)
                if marker.exists():
                    record = json.loads(marker.read_text())
                    if record.get('run_inputs') != inputs:
                        raise ValueError(f'Unverified or different rollout inputs in {marker}. Use a fresh --out directory.')
                else:
                    record = run_case(kernel, case, name, policy, raw_dir, args.out,
                                      penalty=np.swapaxes(penalty, 0, 1) if name == BELL else None,
                                      opponent=lambda i, previous, u: sample(cdf, i, previous, u),
                                      uses_load=name in CQL, run_inputs=inputs)
                if set(record['files']) != {'hits.parquet', 'rallies.parquet'}:
                    raise ValueError(f'Incomplete rollout file inventory in {marker}')
                for file, descriptor in record['files'].items():
                    if (shard / file).stat().st_size != descriptor['bytes'] or digest(shard / file) != descriptor['sha256']:
                        raise ValueError(f'Log integrity failure in {shard / file}')
                rallies = pd.read_parquet(shard / 'rallies.parquet')
                hits = pd.read_parquet(shard / 'hits.parquet', columns=[
                    'trial', 'stroke_no', 'previous_shot', 'selected_shot', 'controlled', 'state_i', 'target_zone'])
                if len(rallies) != len(case.entries) or len(hits) != int(rallies.simulated_strokes.sum()):
                    raise ValueError('Raw log rows do not match the simulated trials')
                verify_opponent(hits, rallies, cdf)
                if reference is None:
                    reference = rallies[start_columns]
                else:
                    pd.testing.assert_frame_equal(reference, rallies[start_columns])
                returns = hits.loc[~hits.controlled & hits.previous_shot.eq('smash')]
                record.update(strict_win=float(rallies.payoff.eq(1.).mean()),
                              opponent_smash_returns=int(len(returns)),
                              opponent_smash_counters=int(returns.selected_shot.eq('smash').sum()))
                if name == BELL:
                    record['grid_expected_penalized'] = float(start_values(grid, case)[0].mean())
                    record['simulation_minus_grid_penalized'] = (
                        record['mean_payoff_minus_penalty'] - record['grid_expected_penalized'])
                payoffs[name] = rallies.payoff.to_numpy()
                records.append({key: value for key, value in record.items() if key not in ('files', 'run_inputs')})
            differences.append(payoffs[BELL] - np.mean([payoffs[name] for name in CQL], axis=0))
    finally:
        values._mmap.close()

    conditions = pd.DataFrame(records)
    conditions.to_csv(args.out / 'conditions.csv', index=False)
    grouped = conditions.assign(strategy=np.where(conditions.policy.eq(BELL), 'Bellman high incoming', 'CQL 53'))
    summary = grouped.groupby('strategy').agg(
        rallies=('samples', 'sum'), hits=('hits', 'sum'), win_value=('model_win_value', 'mean'),
        strict_win=('strict_win', 'mean'), simultaneous_exhaustion=('both_exhaustion', 'mean'),
        mean_full_length=('full_length', 'mean'), opponent_smash_returns=('opponent_smash_returns', 'sum'),
        opponent_smash_counters=('opponent_smash_counters', 'sum')).reset_index()
    summary['opponent_smash_counter_rate'] = (summary.opponent_smash_counters / summary.opponent_smash_returns)
    summary.to_csv(args.out / 'summary.csv', index=False)
    mean = float(np.mean([d.mean() for d in differences]))
    se = float(np.sqrt(sum(d.var(ddof=1) / len(d) for d in differences)) / len(differences))
    pair = {'model': args.model, 'win_value_difference': mean, 'mc_ci_95': [mean - 1.96 * se, mean + 1.96 * se],
            'unique_matched_starts': sum(map(len, differences)), 'conditions': [case.condition for case in cases],
            'cql_seeds': list(SEEDS), 'cql_checkpoint_sha256': checkpoint_hashes,
            'budget_quantiles': [50, 50], 'grid_sha256': grid_hash,
            'opponent_sha256': metadata['profile_sha256'], 'opponent_draws_verified': True}
    (args.out / 'paired.json').write_text(json.dumps(pair, indent=2) + '\n')
    status(f'Completed: {args.out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--grid', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--model', choices=['M0_v2', 'M3_v2'], default='M0_v2')
    run(parser.parse_args())
