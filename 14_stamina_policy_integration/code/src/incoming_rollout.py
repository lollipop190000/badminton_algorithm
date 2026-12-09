"""Reproduce Table 16 fourth-hit starts and retain every simulated stroke."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.budget_cql_contract import digest
from src.estimate_markov_q import ACTION_TO_INDEX, MID_RALLY_ACTIONS, RALLY_COLUMNS
from src.stamina_environment import FROZEN_DATASETS, REASONS, rollout
from src.stamina_policy_compare import OPTIONS, QUANTILES, sample_entries, summarize

ARCHIVE = '20261125-updated-stamina-bellman-m0-codex'
SEED = 20261125
SHOTS = np.asarray(MID_RALLY_ACTIONS)
CAUSES = np.asarray([*REASONS, 'continue'])
MODEL = 'M0_v2'


@dataclass
class Case:
    condition: int
    qa: int
    qb: int
    parity: int
    total_a: float
    total_b: float
    entries: pd.DataFrame
    audit: dict
    archive: Path


class MatchedCohort:
    """Regenerate train-only, frozen-domain sampling and match the stored trial order."""

    def __init__(self, runtime, ledger):
        runtime = Path(runtime).resolve()
        contract = runtime / 'outputs/budget_cql/runs' / FROZEN_DATASETS[MODEL] / 'dataset_contract.json'
        self.domain = json.loads(contract.read_text())['budget_scale']
        self.archive = runtime.parent / '14_stamina_policy_integration/results/runs' / ARCHIVE
        record = json.loads((self.archive / 'RUN.json').read_text())
        self.hashes = {r['path']: r['sha256'] for r in record['outputs']}
        raw = pd.read_csv(runtime / 'data/splits/train.csv', usecols=[
            *RALLY_COLUMNS, 'stroke_no', 'shot_target_zone', 'hitter', 'shot_type_standardized'])
        third = raw.loc[raw.stroke_no.eq(3)].copy()
        third['incoming'] = third.shot_type_standardized.map(ACTION_TO_INDEX)
        opening = ledger.opening.loc[ledger.opening.split.eq('train')]
        self.opening = opening.merge(third, on=RALLY_COLUMNS, validate='one_to_one', how='left', sort=False)
        if (self.opening.incoming.isna().any()
                or not (self.opening.shot_target_zone == self.opening.state_i % 16 + 1).all()
                or not (self.opening.hitter == np.where(self.opening.parity == 0, 'A', 'B')).all()):
            raise ValueError('Third stroke does not match the fourth hitter and receiving zone')
        self.budgets = ledger.budgets

    def case(self, condition):
        if condition not in range(32):
            raise ValueError('Condition must be in [0,31]')
        qa, qb = OPTIONS[condition // 2]
        parity = condition % 2
        entries, audit = sample_entries(self.opening, parity, self.budgets, (qa, qb), 20000,
                                        SEED + 1000 * condition, self.domain)
        rel = f'M0_v2/condition_{condition:02}.npz'
        source = self.archive / rel
        if digest(source) != self.hashes[rel]:
            raise ValueError(f'Published archive hash mismatch in {rel}')
        with np.load(source, allow_pickle=False) as expected:
            for field in RALLY_COLUMNS:
                np.testing.assert_array_equal(entries[field].to_numpy(str), expected[field])
            for current, original in [('state_i', 'state'), ('opening_A', 'opening_a'), ('opening_B', 'opening_b')]:
                np.testing.assert_array_equal(entries[current].to_numpy(), expected[original])
        return Case(condition, qa, qb, parity, float(self.budgets[QUANTILES.index(qa)]),
                    float(self.budgets[QUANTILES.index(qb)]), entries.reset_index(drop=True), audit, source)


class HitTrace:
    """Bridge history-aware recommendations to the published exact-cost simulator."""

    def __init__(self, condition, name, parity, incoming, choose, penalty=None, *, uses_load=False):
        self.condition = condition
        self.name = name
        self.parity = parity
        self.previous = np.asarray(incoming, dtype=np.int8).copy()
        self.active = np.arange(len(incoming))
        self.penalty = None if penalty is None else np.broadcast_to(penalty, (8, 16, 8))
        self.choose = choose
        self.uses_load = uses_load
        self.stroke = 4
        self.blocks = []
        self.penalty_total = np.zeros(len(incoming))

    def controller(self, i, r, a, b, da, db, u):
        if not (r == self.parity).all() or len(i) != len(self.active):
            raise ValueError('Fourth-hit trials must alternate turns together')
        previous = self.previous[self.active]
        if self.uses_load:
            return self.choose(i, r, a, b, da, db, previous)
        return self.choose(i, r, a, b, previous)

    def capture(self, ids, i, r, a, b, actions, da, db, out):
        np.testing.assert_array_equal(ids, self.active)
        n = len(ids)
        shot = actions // 16
        receive = i % 16
        previous = self.previous[ids]
        own = r == self.parity
        cost = np.zeros(n)
        if self.penalty is not None:
            cost[own] = self.penalty[previous[own], receive[own], shot[own]]
        self.penalty_total[ids] += cost
        self.blocks.append(pa.table(dict(
            condition=np.full(n, self.condition, np.int8), policy=np.repeat(self.name, n),
            trial=ids.astype(np.int32), stroke_no=np.full(n, self.stroke, np.int16),
            hitter=np.where(r == 1, 'A', 'B'), controlled=own,
            state_i=i.astype(np.int16), previous_shot=SHOTS[previous], receiving_zone=(receive + 1).astype(np.int8),
            selected_shot=SHOTS[shot], target_zone=(actions % 16 + 1).astype(np.int8),
            remaining_A_before=a, remaining_B_before=b, remaining_A_after=out['a'], remaining_B_after=out['b'],
            cost_A=out['cost_a'], cost_B=out['cost_b'], penalty=cost, reason=CAUSES[out['reason']])))
        self.previous[ids] = shot
        self.active = ids[out['reason'] < 0]
        self.stroke += 1


def run_case(kernel, case, name, choose, raw_dir, results_dir, penalty=None, *,
             opponent=None, uses_load=False, run_inputs=None):
    """Run all 20,000 archived starts, then publish a complete two-file condition shard."""
    cql_names = {f'cql53_seed{seed}' for seed in range(42, 47)}
    if name not in ('baseline', 'zone', 'incoming') and name not in cql_names:
        raise ValueError('Unknown policy')
    if (penalty is not None) != (name in ('zone', 'incoming')):
        raise ValueError('Penalty table must match the policy')
    if penalty is not None and (not np.isfinite(penalty).all() or np.min(penalty) < 0):
        raise ValueError('Penalty must be finite and nonnegative')
    label = f'condition_{case.condition:02}'
    raw = Path(raw_dir) / name / label
    out = Path(results_dir) / 'rollout' / name / (label + '.json')
    if out.exists() or raw.exists():
        raise FileExistsError(f'Completed or interrupted condition cannot be overwritten: {raw}')
    raw.parent.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = case.entries
    trace = HitTrace(case.condition, name, case.parity, entries.incoming, choose, penalty,
                     uses_load=uses_load)
    def sample_opponent(states, ids, draws):
        return opponent(states, trace.previous[ids], draws)
    seed = SEED + 1000 * case.condition
    result = rollout(kernel, trace.controller, entries.state_i.to_numpy(int), case.parity, case.total_a, case.total_b,
                     entries.opening_A.to_numpy(), entries.opening_B.to_numpy(), seed + 1, trace=trace.capture,
                     opponent=sample_opponent if opponent is not None else None)
    focal = 'A' if case.parity == 1 else 'B'
    outcome, metrics = summarize(result, focal)
    if name == 'baseline':
        with np.load(case.archive, allow_pickle=False) as reference:
            for actual, key in [(2*outcome, ''), (result['reason'], '__reason'), (result['first_action'], '__first_action')]:
                np.testing.assert_array_equal(actual, reference['C__bellman53' + key])
    hits = pa.concat_tables(trace.blocks)
    n = len(entries)
    assert len(hits) == int(result['steps'].sum())
    rallies = entries[RALLY_COLUMNS].copy()
    rallies = rallies.assign(condition=case.condition, policy=name, trial=np.arange(n, dtype=np.int32),
                            qa=case.qa, qb=case.qb, focal=focal, total_A=case.total_a, total_B=case.total_b,
                            opening_A=entries.opening_A, opening_B=entries.opening_B,
                            opening_state=entries.state_i, opening_incoming=SHOTS[entries.incoming.to_numpy(int)],
                            sampling_seed=seed, path_seed=seed+1,
                            simulated_strokes=result['steps'], reason=CAUSES[result['reason']], payoff=outcome,
                            penalty_total=trace.penalty_total, payoff_minus_penalty=outcome-trace.penalty_total,
                            remaining_A=result['remaining_a'], remaining_B=result['remaining_b'])
    with tempfile.TemporaryDirectory(dir=raw.parent) as tmp:
        stage = Path(tmp) / label
        stage.mkdir()
        for table, filename in [(hits, 'hits.parquet'), (pa.Table.from_pandas(rallies, preserve_index=False), 'rallies.parquet')]:
            pq.write_table(table, stage / filename, compression='zstd')
            if pq.ParquetFile(stage / filename).metadata.num_rows != len(table):
                raise ValueError(f'Parquet row count mismatch: {filename}')
        files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(stage.iterdir())}
        stage.rename(raw)
    summary = dict(condition=case.condition, qa=case.qa, qb=case.qb, focal=focal, policy=name, hits=len(hits),
                   **case.audit, **metrics, mean_penalty=float(trace.penalty_total.mean()),
                   mean_payoff_minus_penalty=float(rallies.payoff_minus_penalty.mean()), files=files)
    if run_inputs is not None:
        summary['run_inputs'] = run_inputs
    with out.open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return summary


def run_baseline(runtime, raw_dir, results_dir, conditions):
    from src.ledger import load_ledger
    from src.stamina_bellman_validate import load_validated_grid, policy_for_grid
    from src.stamina_environment import build_environments

    kernel = build_environments(runtime, MODEL)[2]['C']
    ledger = load_ledger(runtime, MODEL, kernel.costs)
    cohort = MatchedCohort(runtime, ledger)
    grid_runs = json.loads((cohort.archive / 'config.json').read_text())['bellman_run']
    for cond in conditions:
        case = cohort.case(cond)
        for grid_run in grid_runs:
            try:
                grid = load_validated_grid(grid_run, MODEL, case.qa, case.qb, case.parity,
                                           total_a=case.total_a, total_b=case.total_b)
            except FileNotFoundError:
                continue
            break
        else:
            raise FileNotFoundError(f'Missing archived validated grid for {cond}')
        controller = policy_for_grid(kernel, grid)
        summary = run_case(kernel, case, 'baseline', lambda i,r,a,b,prev: controller(i,r,a,b,None),
                           raw_dir, results_dir)
        print(f"condition {cond:02}: {summary['hits']} strokes, value {summary['model_win_value']:.5f}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--results-dir', required=True, type=Path)
    parser.add_argument('--conditions', nargs='+', type=int, default=range(32))
    args = parser.parse_args()
    run_baseline(args.runtime.resolve(), args.raw_dir, args.results_dir, args.conditions)

