"""Solve and check one M0 budget pair at a time; run with python -m src.incoming_experiment."""
import argparse
import hashlib
import itertools
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.budget_policy_comparison import player_symmetric
from src.incoming_bellman import IncomingPolicy, sampled_residual, solve_grid
from src.incoming_observed import evaluate_logged
from src.incoming_rollout import MatchedCohort, run_case
from src.ledger import load_ledger
from src.stamina_bellman_validate import load_validated_grid, policy_for_grid
from src.stamina_environment import REPO, TOPIC, build_environments

QUANTILES = (25, 50, 75, 90)
PAIRS = tuple(itertools.product(QUANTILES, repeat=2))
BASE_RUNS = (
    '20261125-stamina-bellman-m0-p25-codex',
    '20261125-stamina-bellman-tier1-codex',
    '20261125-stamina-bellman-tier2-codex',
    '20261125-stamina-bellman-tier3-codex',
)


def resolutions():
    result = {}
    for run in BASE_RUNS:
        rows = pd.read_csv(TOPIC / 'results/runs' / run / 'stamina_bellman_validation.csv')
        for row in rows.itertuples():
            if row.model_id == 'M0_v2' and row.passed and row.parity == 1:
                coarse = tuple(map(int, row.coarse_intervals.split('x')))
                fine = tuple(map(int, row.intervals.split('x')))
                result.setdefault((row.p_A, row.p_B), (run, coarse, fine))
    if set(result) != set(PAIRS):
        raise ValueError('Missing accepted baseline resolutions')
    return result


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def publish_shard(source, target):
    """Keep completed artifacts on retry and reject inconsistent partial results."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if sha(source) != sha(target):
            raise ValueError(f'Existing shard differs: {target}. Use a new run ID.')
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as partial:
        staged = Path(partial.name)
        try:
            with source.open('rb') as stream:
                shutil.copyfileobj(stream, partial)
        except BaseException:
            partial.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


def start_values(grid, case):
    e = case.entries
    a = case.total_a - e.opening_A.to_numpy()
    b = case.total_b - e.opening_B.to_numpy()
    own, other = (a, b) if case.parity else (b, a)
    v = grid.query(e.state_i.to_numpy(int), True, e.incoming.to_numpy(int), own, other)
    # Match the historical mean and the three most frequent histories at observed budgets.
    checks = [v.mean()]
    histories, counts = np.unique(e.state_i, return_counts=True)
    for history in histories[np.argsort(-counts, kind='stable')[:3]]:
        idx = np.flatnonzero(e.state_i.to_numpy() == history)
        distance = (own[idx] - np.median(own[idx]))**2 + (other[idx] - np.median(other[idx]))**2
        checks.append(v[idx[np.argmin(distance)]])
    return np.asarray(v), np.asarray(checks)


def pairs_for_grid(cohort, fp, op):
    # Reuse an A-first solve for focal B with physical budgets exchanged.
    return [cohort.case(PAIRS.index((fp, op)) * 2 + 1), cohort.case(PAIRS.index((op, fp)) * 2)]


def evaluate_baseline(kernel, frame, levels, pair, budgets, results):
    run = levels[pair][0]
    own, other = (budgets[QUANTILES.index(q)] for q in pair)
    grid = load_validated_grid(run, 'M0_v2', *pair, 1, total_a=own, total_b=other)
    try:
        policy = policy_for_grid(kernel, grid)
        def choose(h, a, b, prev):
            return policy(h, np.ones_like(h), a, b, np.zeros(len(h)))
        evaluate_logged(frame, *pair, own, other, choose, 'baseline', results)
    finally:
        grid.values._mmap.close()


def solve_pair(args, kernel, frame, cohort, levels, pair, penalty):
    fp, op = pair
    cases = pairs_for_grid(cohort, fp, op)
    ta, tb = cases[0].total_a, cases[0].total_b
    marker = args.results / 'numerical' / f'{args.policy}_p{fp}_p{op}.json'
    if marker.exists():
        raise FileExistsError(f'Already validated {marker}')
    _, coarse, fine = levels[pair]
    attempts = []
    old_checks = None
    for level in [coarse, fine] + [tuple(2*n for n in fine)]:
        with tempfile.TemporaryDirectory(prefix=f'{args.policy}-{fp}-{op}-', dir=args.scratch) as tmp:
            path = Path(tmp) / 'value.npy'
            start = time.perf_counter()
            grid = solve_grid(kernel, ta, tb, penalty, intervals=level, storage_path=path)
            try:
                seconds = time.perf_counter() - start
                predictions, checks = zip(*(start_values(grid, case) for case in cases))
                residual = sampled_residual(kernel, grid, penalty, 20261209)
                change = None if old_checks is None else float(np.max(np.abs(np.subtract(checks, old_checks))))
                record = dict(intervals=level, seconds=seconds, grid_bytes=path.stat().st_size,
                              sampled_residual=float(residual), solver_residual=float(grid.base.max_residual),
                              max_query_change=change, query_values=np.asarray(checks).tolist())
                attempts.append(record)
                if max(record['sampled_residual'], record['solver_residual']) > 1e-10:
                    raise ArithmeticError(f'Grid residual failed: {record}')
                old_checks = checks
                if change is None or change > .02:
                    print('Grid refinement', pair, level, change, flush=True)
                    continue
                record['sha256'] = sha(path)
                cases_report = []
                for case, prediction in zip(cases, predictions, strict=True):
                    policy = IncomingPolicy(kernel, grid, penalty, focal_parity=case.parity)
                    run_case(kernel, case, args.policy, policy.choose, Path(tmp)/'raw', Path(tmp)/'results',
                             penalty=np.swapaxes(penalty, 0, 1))
                    cid = PAIRS.index((case.qa, case.qb)) * 2 + case.parity
                    rally_path = Path(tmp) / 'raw' / args.policy / f'condition_{cid:02d}' / 'rallies.parquet'
                    rallies = pd.read_parquet(rally_path).sort_values('trial')
                    if len(rallies) != len(prediction):
                        raise ValueError('Missing Monte Carlo trials')
                    err = rallies.payoff_minus_penalty.to_numpy() - prediction
                    cases_report.append(dict(condition=cid, samples=len(err), grid=float(prediction.mean()),
                                             mc=float(rallies.payoff_minus_penalty.mean()),
                                             error=float(err.mean()), mc_se=float(err.std(ddof=1)/np.sqrt(len(err)))))
                    if abs(err.mean()) > .02:
                        raise ArithmeticError(f'Exact-cost Monte Carlo discrepancy: {cases_report[-1]}')
                canonical = IncomingPolicy(kernel, grid, penalty, focal_parity=1)
                def choose(h, a, b, prev):
                    return canonical.choose(h, np.ones_like(h), a, b, prev)
                evaluate_logged(frame, fp, op, ta, tb, choose, args.policy, Path(tmp)/'results')
                for group, dest in [('raw', args.raw), ('results', args.results)]:
                    stage = Path(tmp)/group
                    for item in sorted(stage.rglob('*')):
                        if item.is_file():
                            publish_shard(item, dest/item.relative_to(stage))
                save(marker, dict(policy=args.policy, focal_budget_quantile=fp, other_budget_quantile=op,
                                  attempts=attempts, cases=cases_report))
                print('Passed', marker.name, seconds, flush=True)
                return
            finally:
                grid.base.values._mmap.close()
    raise ArithmeticError(f'Refinement tolerance exceeded for {pair}: {attempts}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['observed', 'results', 'raw', 'scratch']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--policy', choices=['baseline','zone','incoming'], required=True)
    parser.add_argument('--pairs', nargs='+', default=[f'{a},{b}' for a,b in PAIRS])
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    system, strict, envs, _ = build_environments(REPO / '.runtime', 'M0_v2')
    kernel = envs['C']
    if not player_symmetric(system, strict) or any(
            not np.allclose(arr[0], arr[1], atol=1e-12, rtol=0.)
            for arr in (kernel.joint, kernel.terminal_mass, kernel.log_odds)):
        raise ValueError('Exchanging budget axes requires player symmetry')
    ledger = load_ledger(REPO, 'M0_v2', kernel.costs)
    cohort = MatchedCohort(REPO / '.runtime', ledger)
    levels = resolutions()
    frame = pd.read_parquet(args.observed / 'observed.parquet')
    for value in args.pairs:
        pair = tuple(map(int, value.split(',')))
        if args.policy == 'baseline':
            evaluate_baseline(kernel, frame, levels, pair, ledger.budgets, args.results)
        else:
            with np.load(args.observed / 'penalties.npz', allow_pickle=False) as table:
                penalty = table['context' if args.policy == 'incoming' else 'zone']
            solve_pair(args, kernel, frame, cohort, levels, pair, penalty)


if __name__ == '__main__':
    main()

