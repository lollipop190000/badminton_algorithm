"""Resolve the published M0 and M3 matched-domain cohorts and trace one condition."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.budget_cql_contract import digest
from src.estimate_markov_q import ACTION_TO_INDEX, RALLY_COLUMNS
from src.incoming_rollout import ARCHIVE, MatchedCohort, run_case
from src.stamina_environment import FROZEN_DATASETS, build_environments
from src.stamina_bellman_validate import load_validated_grid, policy_for_grid
from src.ledger import load_ledger

MODELS = ('M0_v2', 'M3_v2')
STRENGTHS = ('low', 'middle', 'high')
POLICIES = ('zone', 'incoming')
ARCHIVES = {'M0_v2': (ARCHIVE,), 'M3_v2': tuple(
    f'20261125-updated-stamina-bellman-m3-{group}-codex' for group in ('low', 'mid', 'high', 'p90'))}


class ArchiveGroup(MatchedCohort):
    """Reuse the fourth-hit sampler and trial-level checks for each published archive."""

    def __init__(self, archive, opening, budgets, domain):
        self.archive = archive
        self.opening = opening
        self.budgets = budgets
        self.domain = domain
        record = json.loads((archive / 'RUN.json').read_text(encoding='utf-8'))
        self.hashes = {r['path']: r['sha256'] for r in record['outputs']}
        config_path = archive / 'config.json'
        if record['status'] != 'completed' or digest(config_path) != record['config']['sha256']:
            raise ValueError(f'Invalid archived evaluation: {archive.name}')
        self.config = json.loads(config_path.read_text(encoding='utf-8'))


class StrengthCohort:
    """The original 32 start distributions, paired across policies within each cost model."""

    def __init__(self, runtime, ledger, model):
        if model not in MODELS:
            raise ValueError('Expected M0_v2 or M3_v2')
        self.model = model
        runtime = Path(runtime).resolve()
        contract = json.loads((runtime/'outputs/budget_cql/runs'/FROZEN_DATASETS[model]/'dataset_contract.json').read_text())
        raw = pd.read_csv(runtime/'data/splits/train.csv', usecols=[
            *RALLY_COLUMNS, 'stroke_no', 'shot_target_zone', 'hitter', 'shot_type_standardized'])
        third = raw[raw.stroke_no.eq(3)].copy()
        third['incoming'] = third.shot_type_standardized.map(ACTION_TO_INDEX)
        opening = ledger.opening.loc[ledger.opening.split.eq('train')].merge(
            third, on=RALLY_COLUMNS, validate='one_to_one', how='left', sort=False)
        if (opening.incoming.isna().any() or not (opening.shot_target_zone == opening.state_i % 16 + 1).all()
                or not (opening.hitter == np.where(opening.parity == 0, 'A', 'B')).all()):
            raise ValueError('Historical fourth-hit state disagrees with third stroke')
        topic = runtime.parent/'14_stamina_policy_integration/results/runs'
        self.by_condition = {}
        for run_id in ARCHIVES[model]:
            arch = ArchiveGroup(topic/run_id, opening, ledger.budgets, contract['budget_scale'])
            cfg = arch.config
            if not (cfg['model'] == [model] and cfg['cohort'] == 'domain' and cfg['environments'] == ['C']
                    and cfg['samples'] == 20000 and cfg['seed'] == 20261125):
                raise ValueError('Expected the matched-domain, 20,000-trial archive')
            for f in sorted((arch.archive/model).glob('condition_*.npz')):
                condition = int(f.stem.split('_')[-1])
                if condition in self.by_condition:
                    raise ValueError(f'Duplicate archived condition {model} {condition}')
                self.by_condition[condition] = arch
        if set(self.by_condition) != set(range(32)):
            raise ValueError('Archived condition set is incomplete')

    def case(self, condition):
        arch = self.by_condition[condition]
        if self.model == 'M0_v2':
            return arch.case(condition)
        # The reviewed M0 sampler embeds M0_v2 in its archive file name.
        # Use the same sampler, IDs, seeds and budget order with M3 archives.
        from src.incoming_rollout import Case, SEED
        from src.stamina_policy_compare import OPTIONS, QUANTILES, sample_entries
        qa, qb = OPTIONS[condition//2]
        parity = condition % 2
        entries, audit = sample_entries(arch.opening, parity, arch.budgets, (qa, qb), 20000,
                                        SEED + 1000*condition, arch.domain)
        rel = f'{self.model}/condition_{condition:02}.npz'
        path = arch.archive/rel
        if digest(path) != arch.hashes[rel]:
            raise ValueError(f'Historical archive checksum mismatch: {path}')
        with np.load(path, allow_pickle=False) as data:
            for col in RALLY_COLUMNS:
                np.testing.assert_array_equal(entries[col].to_numpy(str), data[col])
            for col, key in [('state_i','state'), ('opening_A','opening_a'), ('opening_B','opening_b')]:
                np.testing.assert_array_equal(entries[col].to_numpy(), data[key])
        return Case(condition, qa, qb, parity, arch.budgets[QUANTILES.index(qa)], arch.budgets[QUANTILES.index(qb)],
                    entries.reset_index(drop=True), audit, path)


def run_strength_case(kernel, case, policy, choose, raw_dir, results_dir, penalty=None):
    """Use the same physical budgets, original outcome, and per-step draws for each policy."""
    return run_case(kernel, case, policy, choose, raw_dir, results_dir, penalty=penalty)


def baseline(runtime, results_dir, raw_dir, model, conditions):
    kernel = build_environments(runtime, model)[2]['C']
    cohort = StrengthCohort(runtime, load_ledger(runtime, model, kernel.costs), model)
    for cond in conditions:
        case = cohort.case(cond)
        archive = cohort.by_condition[cond]
        for source in archive.config['bellman_run']:
            try:
                grid = load_validated_grid(source, model, case.qa, case.qb, case.parity,
                                           total_a=case.total_a, total_b=case.total_b)
            except FileNotFoundError:
                continue
            break
        else:
            raise FileNotFoundError(f'Validated grid missing: {model}, condition {cond}')
        ctl = policy_for_grid(kernel, grid)
        answer = run_strength_case(kernel, case, 'baseline', lambda i,r,a,b,prev: ctl(i,r,a,b,None),
                                   raw_dir/model/'baseline', results_dir/model/'baseline')
        print(f"{model} {cond:02}: reproduced {answer['samples']} trials, {answer['hits']} strokes", flush=True)


def audit_m3_baseline(runtime, results_dir, raw_dir):
    """Cross-check the 32 historical aggregates and every controlled action count."""
    model = 'M3_v2'
    rows = []
    for run in ARCHIVES[model]:
        archive = runtime.parent/'14_stamina_policy_integration/results/runs'/run
        manifest = json.loads((archive/'RUN.json').read_text(encoding='utf-8'))
        hashes = {r['path']: r['sha256'] for r in manifest['outputs']}
        tables = []
        for name in ['policy_metrics.csv','recommendations.csv','evaluation_domain.csv']:
            path = archive/model/name
            if digest(path) != hashes[f'{model}/{name}']:
                raise ValueError(f'Archive hash mismatch: {path}')
            tables.append(pd.read_csv(path,float_precision='round_trip'))
        metrics, choices, domain = tables
        for row in metrics.to_dict('records'):
            cond = int(row['condition'])
            label = f'condition_{cond:02}'
            source = results_dir/model/'baseline/rollout/baseline'/(label+'.json')
            meta = json.loads(source.read_text(encoding='utf-8'))
            numeric = [k for k in row if k in meta and pd.api.types.is_number(row[k])]
            diff = max(abs(meta[k]-row[k]) for k in numeric)
            if diff > 1e-10:
                raise ValueError(f'Historical M3 numerical discrepancy: {cond} {diff}')
            audited = domain.loc[domain.condition.eq(cond)].iloc[0]
            if any(meta[k] != audited[k] for k in ['candidates','eligible','sampled_population','above_frozen_scale']):
                raise ValueError(f'Historical M3 population discrepancy: {cond}')
            hits = pd.read_parquet(raw_dir/model/'baseline/baseline'/label/'hits.parquet',
                                   columns=['controlled','selected_shot','target_zone'])
            own = hits.loc[hits.controlled]
            actions = own.selected_shot.map(ACTION_TO_INDEX).to_numpy(int)*16+own.target_zone.to_numpy()-1
            observed = np.bincount(actions,minlength=128)
            part = choices.loc[choices.condition.eq(cond)]
            expected = np.zeros(128,dtype=int)
            expected[part.shot*16+part.zone-1] = part.recommendations
            np.testing.assert_array_equal(observed,expected)
            rows.append(dict(model=model,condition=cond,archive=run,trials=meta['samples'],simulated_strokes=len(hits),
                             controlled_strokes=len(own),compared_numeric_fields=len(numeric),
                             max_absolute_aggregate_discrepancy=diff,different_action_counts=int((observed!=expected).sum())))
    if sorted(row['condition'] for row in rows) != list(range(32)):
        raise ValueError('Incomplete or duplicate M3 archive conditions')
    return pd.DataFrame(rows).sort_values('condition')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('runtime','results-dir','raw-dir'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--conditions', nargs='+', type=int, default=range(32))
    parser.add_argument('--audit-m3', action='store_true')
    args = parser.parse_args()
    if args.audit_m3:
        if args.model != 'M3_v2':
            parser.error('--audit-m3 requires --model M3_v2')
        audit = audit_m3_baseline(args.runtime.resolve(), args.results_dir, args.raw_dir)
        with (args.results_dir/'strength_m3_baseline_reproduction.csv').open('x',encoding='utf-8',newline='') as f:
            audit.to_csv(f,index=False)
    else:
        baseline(args.runtime.resolve(), args.results_dir, args.raw_dir, args.model, args.conditions)
