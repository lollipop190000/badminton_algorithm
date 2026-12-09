"""Full-grid and policy equivalence to the archived M0 p25/p25 result at zero penalty."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numba
import numpy as np

from src.incoming_bellman import IncomingPolicy, sampled_residual, solve_grid
from src.stamina_bellman import StaminaBellmanPolicy, StaminaValueGrid
from src.stamina_environment import TOPIC, build_environments


def audit(runtime, scratch, threads=None):
    if threads is None:
        threads = min(10, numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(threads)
    old_run = '20261125-stamina-bellman-m0-p25-codex'
    artifact = json.loads((TOPIC / 'results/runs' / old_run / 'stamina_bellman_grid_artifacts.json').read_text())
    records = {Path(x['path']).suffix: x for x in artifact[0]['files']}
    paths = {ext: runtime.parent / r['path'] for ext, r in records.items()}
    for ext, path in paths.items():
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != records[ext]['sha256']:
                raise ValueError(f'Archived reference digest mismatch for {path.name}')
    meta = json.loads(paths['.json'].read_text())
    reference = np.load(paths['.npy'], mmap_mode='r')
    na, nb = np.array(reference.shape[:2]) - 1
    ta, tb = meta['budget_a'], meta['budget_b']
    original = StaminaValueGrid(reference, ta, tb, 'A', 0., 'stamina')
    _, _, environments, _ = build_environments(runtime, 'M0_v2')
    kernel = environments['C']
    zones, shots = kernel.costs.cost_a.shape[-1], kernel.terminal_mass.shape[-1]
    histories = kernel.joint.shape[1]
    penalty = np.zeros((zones, shots, shots))
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / 'zero.npy'
        start = perf_counter()
        grid = solve_grid(kernel, ta, tb, penalty, (na, nb), path)
        seconds = perf_counter() - start
        try:
            maximum = 0.
            for i in range(na + 1):
                for plane in range(shots + 1):
                    target = 0 if plane == shots else histories
                    old = reference[i, :, target:target + histories, 0]
                    new = grid.base.values[i, :, plane * histories:(plane + 1) * histories, 0]
                    maximum = max(maximum, float(np.max(np.abs(new - old))))
            seed = 20261209
            rng = np.random.default_rng(seed)
            h = rng.integers(histories, size=4096)
            previous = rng.integers(shots, size=len(h))
            a, b = (1. - rng.random(len(h))) * ta, (1. - rng.random(len(h))) * tb
            r = np.ones(len(h), dtype=int)
            correct = StaminaBellmanPolicy(kernel, original)(h, r, a, b, None)
            found = IncomingPolicy(kernel, grid, penalty).choose(h, r, a, b, previous)
            exchanged = IncomingPolicy(kernel, grid, penalty, 0).choose(h, 1-r, b, a, previous)
            changed = int((found != correct).sum())
            exchanged_changed = int((exchanged != correct).sum())
            residual = sampled_residual(kernel, grid, penalty, seed, samples=512)
            record = dict(reference_run=old_run, model='M0_v2', environment='C', p_self=25, p_opponent=25,
                          penalty_strength=0., reference_sha256=records['.npy']['sha256'], threads=threads,
                          seed=seed, grid_shape=list(grid.base.values.shape), grid_bytes=path.stat().st_size,
                          solver_seconds=seconds, compared_grid_values=int(grid.base.values.size),
                          max_absolute_grid_difference=maximum, max_independent_residual=residual,
                          compared_policy_queries=len(h), changed_actions=changed,
                          changed_actions_after_player_exchange=exchanged_changed)
            if maximum > 1e-10 or residual > 1e-10 or changed or exchanged_changed:
                raise AssertionError(record)
            return record
        finally:
            grid.base.values._mmap.close()
            reference._mmap.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, help='Defaults to at most 10 available Numba threads')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = audit(args.runtime.resolve(), args.scratch.resolve(), args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
