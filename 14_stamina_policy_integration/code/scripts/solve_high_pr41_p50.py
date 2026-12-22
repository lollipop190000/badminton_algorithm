"""Solve and archive a high incoming policy for equal median budgets."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numba
import numpy as np
import zstandard

from src.budget_policy_comparison import player_symmetric
from src.estimate_markov_q import MID_RALLY_ACTIONS
from src.incoming_bellman import sampled_residual, solve_grid
from src.incoming_experiment import pairs_for_grid, start_values
from src.ledger import load_ledger
from src.stamina_environment import REPO, TOPIC, build_environments
from src.strength_experiment import accepted
from src.strength_rollout import StrengthCohort


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def report(message):
    print(f'{time.strftime("%H:%M:%S")} {message}', flush=True)


def archive_grid(source, target):
    partial = target.with_suffix('.zst.partial')
    checksum = hashlib.sha256()
    compressor = zstandard.ZstdCompressor(level=3, threads=4, write_checksum=True)
    with source.open('rb') as raw, partial.open('xb') as compressed:
        with compressor.stream_writer(compressed, size=source.stat().st_size) as writer:
            for chunk in iter(lambda: raw.read(8 << 20), b''):
                checksum.update(chunk)
                writer.write(chunk)
    report('Checking decompressed grid against source SHA-256')
    restored = hashlib.sha256()
    size = 0
    with partial.open('rb') as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
            for chunk in iter(lambda: reader.read(8 << 20), b''):
                restored.update(chunk)
                size += len(chunk)
    if size != source.stat().st_size or restored.digest() != checksum.digest():
        raise ValueError('Decompressed grid differs from source')
    partial.replace(target)
    return {'raw_bytes': size, 'raw_sha256': checksum.hexdigest(),
            'archive_bytes': target.stat().st_size, 'archive_sha256': file_sha(target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--threads', default=8, type=int)
    parser.add_argument('--model', choices=['M0_v2', 'M3_v2'], default='M0_v2')
    parser.add_argument('--intervals', type=int, help='Use this exact final resolution on both budget axes.')
    parser.add_argument('--keep-uncompressed', action='store_true', help='Keep the verified NPY for a follow-up rollout.')
    args = parser.parse_args()
    if args.intervals is not None and args.intervals < 4:
        parser.error('--intervals must be at least 4 to allow a coarser check')
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f'{args.model[:2].lower()}-high-incoming-pr41-p50-p50.npy.zst'
    manifest = args.out / 'grid.json'
    if target.exists() or manifest.exists():
        raise FileExistsError('The completed output already exists')
    numba.set_num_threads(args.threads)
    report(f'Loading {args.model} inputs with {numba.get_num_threads()} CPU threads')
    runtime = REPO / '.runtime'
    system, strict, environments, _ = build_environments(runtime, args.model)
    kernel = environments['C']
    if not player_symmetric(system, strict) or any(
            not np.allclose(arr[0], arr[1], atol=1e-12, rtol=0.)
            for arr in (kernel.terminal_mass, kernel.log_odds)):
        raise ValueError('Cost and hazard exchange symmetry required for a shared grid')
    calibration = TOPIC / 'results/runs/20261209-response-strengths-v1/calibration/high/penalties.npz'
    with np.load(calibration, allow_pickle=False) as data:
        penalty = data['context']
    with np.load(args.profile, allow_pickle=False) as profile:
        if tuple(profile['shot_labels']) != tuple(MID_RALLY_ACTIONS):
            raise ValueError('PR #41 shot order differs from the model action order')
        opponent_joint = (profile['pi'][..., None] * profile['target']).reshape(256, 8, 128)
    if np.max(np.ptp(opponent_joint, axis=1)) <= 0.:
        raise ValueError('Opponent distribution must vary with the incoming shot')
    ledger = load_ledger(REPO, args.model, kernel.costs)
    cohort = StrengthCohort(runtime, ledger, args.model)
    pair = (50, 50)
    cases = pairs_for_grid(cohort, *pair)
    base_run, coarse, fine, query_mode, _ = accepted(cohort, pair, 1)
    if query_mode != 'bilinear' or accepted(cohort, pair, 0)[1:4] != (coarse, fine, query_mode):
        raise ValueError('Expected a shared bilinear grid for the p50/p50 archives')
    if args.intervals is None:
        levels = (coarse, fine, tuple(2 * n for n in fine))
    else:
        levels = ((args.intervals // 2,) * 2, (args.intervals,) * 2)
    budget = cases[0].total_a
    if any(case.total_a != budget or case.total_b != budget for case in cases):
        raise ValueError('Both players must have the same p50 total budget')
    attempts = []
    previous = None
    for level in levels:
        n_a, n_b = level
        source = args.out / f'grid-{n_a}x{n_b}.npy'
        report(f'Bellman grid {n_a}x{n_b}, total budget {budget:.8g} per player')
        started = time.perf_counter()
        grid = solve_grid(kernel, budget, budget, penalty, level, source,
                          opponent_joint=opponent_joint,
                          progress=lambda i, n: report(f'Grid {n_a}x{n_b} diagonal {i}/{n}'))
        try:
            seconds = time.perf_counter() - started
            checks = np.asarray([start_values(grid, case)[1] for case in cases])
            residual = sampled_residual(kernel, grid, penalty, 20261209, samples=512,
                                        opponent_joint=opponent_joint)
            if not np.isfinite(residual) or residual > 1e-10:
                raise ArithmeticError(f'Independent Bellman residual {residual:.3g}')
            change = None if previous is None else float(np.abs(checks - previous).max())
            attempts.append({'intervals': level, 'seconds': seconds, 'query_values': checks.tolist(),
                             'max_query_change': change, 'sampled_residual': residual,
                             'solver_residual': grid.base.max_residual})
            report(f'Grid {n_a}x{n_b} solved in {seconds:.1f}s, residual {residual:.3g}, change {change}')
            shape = grid.base.values.shape
            grid.base.values.flush()
        finally:
            grid.base.values._mmap.close()
        if change is None or (change > .02 and args.intervals is None):
            previous = checks
            source.unlink()
            continue
        report('Compressing accepted grid with Zstandard')
        size_and_hash = archive_grid(source, target)
        record = {'model': args.model, 'environment': 'C', 'strength': 'high',
                  'lambda': 0.05477573561641061, 'policy': 'incoming', 'opponent_pr': 41,
                  'pr40_revision': '2bde7852393384ca8a28726564657dbfbadeab63',
                  'pr41_revision': '471de00d9959e5ff691e321ae8378c582a955457',
                  'budget_quantiles': pair, 'total_budgets': [budget, budget], 'baseline_run': base_run,
                  'query_mode': query_mode, 'intervals': level, 'shape': shape, 'dtype': 'float64',
                  'refinement_within_0_02': change <= .02,
                  'state_layout': '[own previous-shot planes, opponent previous-shot planes] x 4096 histories',
                  'shot_order': list(MID_RALLY_ACTIONS), 'profile_sha256': file_sha(args.profile),
                  'penalty_sha256': file_sha(calibration), 'threads': numba.get_num_threads(),
                  'archive': target.name, 'attempts': attempts, **size_and_hash}
        manifest.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if not args.keep_uncompressed:
            source.unlink()
        report(f'Completed: {target}')
        return
    raise ArithmeticError(f'Grid refinement did not converge: {attempts}')


if __name__ == '__main__':
    main()
