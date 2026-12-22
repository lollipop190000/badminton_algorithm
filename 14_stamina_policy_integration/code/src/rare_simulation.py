"""Trace frozen 53-feature CQL on the archived, trial-matched paper cohort."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.budget_cql_contract import digest
from src.estimate_markov_q import RALLY_COLUMNS
from src.incoming_rollout import SEED
from src.ledger import load_ledger
from src.stamina_cql import StaminaCQLPolicy
from src.stamina_environment import build_environments
from src.stamina_paired_rollout import rollout_environments
from src.stamina_policy_compare import summarize
from src.strength_rollout import StrengthCohort, MODELS

ARCHIVE = '20261125-updated-stamina-cql-paired-codex'
SEEDS = tuple(range(42, 47))


class ReceivingTrace:
    """Wrap only environment C in the original four-environment simulation."""

    def __init__(self, kernel, incoming, parity):
        self.kernel = kernel
        self.parity = parity
        self.previous = np.asarray(incoming, dtype=np.uint8).copy()
        self.active = np.arange(len(incoming), dtype=np.int32)
        self.stroke = 4
        self.blocks = []

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def step(self, i, r, a, b, actions, u, da, db):
        out = self.kernel.step(i, r, a, b, actions, u, da, db)
        ids = self.active
        if len(ids) != len(actions) or not (r == (self.parity + self.stroke - 4) % 2).all():
            raise ValueError('The surviving original trials must remain ordered on alternating turns')
        self.blocks.append(pa.table(dict(
            trial=ids, stroke_no=np.full(len(ids), self.stroke, dtype=np.int16),
            controlled=(r == self.parity), state_i=i.astype(np.uint16),
            previous_shot=self.previous[ids], receiving_zone=(i % 16 + 1).astype(np.uint8),
            selected_action=actions.astype(np.uint8), reason=out['reason'].astype(np.int8))))
        self.previous[ids] = actions // 16
        self.active = ids[out['reason'] < 0]
        self.stroke += 1
        return out

    def table(self):
        if self.active.size:
            raise ValueError('Rallies still active')
        return pa.concat_tables(self.blocks)


def outputs(path):
    record = json.loads((path/'RUN.json').read_bytes())
    if record['status'] != 'completed':
        raise ValueError(f'Unfinished archive: {path.name}')
    return {item['path']:item['sha256'] for item in record['outputs']}


def checked(path, relative, hashes):
    file = path/relative
    if digest(file) != hashes[relative]:
        raise ValueError(f'Archived file hash differs: {file}')
    return file


def checkpoint_policy(runs, model, seed, kernel, device):
    training = runs / f'20261125-stamina-cql-{model[:2].lower()}-training'
    file = checked(training, f'stamina_cql_policy_seed{seed}.pt', outputs(training))
    return StaminaCQLPolicy(file, kernel.masks, kernel.costs.metadata['fingerprint'], device), digest(file)


def check_starts(case, original):
    for field in RALLY_COLUMNS:
        np.testing.assert_array_equal(case.entries[field].to_numpy(str), original[field])
    for column, saved in [('state_i','state'), ('opening_A','opening_a'), ('opening_B','opening_b')]:
        np.testing.assert_array_equal(case.entries[column].to_numpy(), original[saved])


def trace_model(runtime, results, raw, model, seeds, conditions, device):
    runs = runtime.parent/'14_stamina_policy_integration/results/runs'
    archive = runs/ARCHIVE
    hashes = outputs(archive)
    config = json.loads((archive/'config.json').read_bytes())
    if (config['cohort']!='domain' or config['samples']!=20000 or config['seed']!=SEED
            or config['environments']!=['A','B','C','C0'] or config['cql_runs'][model]!=f'20261125-stamina-cql-{model[:2].lower()}-training'):
        raise ValueError('Unrecognized original cohort or environment')
    envs = build_environments(runtime, model)[2]
    kernel = envs['C']
    cohort = StrengthCohort(runtime, load_ledger(runtime, model, kernel.costs), model)
    reco = pd.read_csv(checked(archive,model+'/recommendations.csv',hashes))
    metrics = pd.read_csv(checked(archive,model+'/policy_metrics.csv',hashes),float_precision='round_trip')
    policies = {seed:checkpoint_policy(runs,model,seed,kernel,device) for seed in seeds}
    for c in conditions:
        case = cohort.case(c)
        e = case.entries
        archive_file = checked(archive, f'{model}/condition_{c:02}.npz', hashes)
        with np.load(archive_file,allow_pickle=False) as original:
            check_starts(case,original)
            for seed,(policy,ck_hash) in policies.items():
                rel = Path(model)/f'seed{seed}'/f'condition_{c:02}'
                hits_file = raw/rel/'hits.parquet'
                mark = results/'simulation_cases'/rel.with_suffix('.json')
                if mark.exists():
                    if digest(hits_file)!=json.loads(mark.read_bytes())['hits_sha256']:
                        raise ValueError(f'Modified prior shard: {rel}')
                    continue
                if hits_file.exists():
                    raise FileExistsError(hits_file)
                name = f'cql53_seed{seed}'
                trace = ReceivingTrace(kernel, e.incoming, case.parity)
                with_trace = {k:(trace if k=='C' else envs[k]) for k in config['environments']}
                out = rollout_environments(with_trace,policy,e.state_i.to_numpy(int),case.parity,
                    case.total_a,case.total_b,e.opening_A.to_numpy(),e.opening_B.to_numpy(),SEED+1000*c+1)['C']
                outcome, summary = summarize(out, 'A' if case.parity else 'B')
                for key,actual in [('',2*outcome),('__reason',out['reason']),('__first_action',out['first_action'])]:
                    np.testing.assert_array_equal(actual,original['C__'+name+key])
                rows = reco[(reco.condition==c)&(reco.environment=='C')&(reco.policy==name)]
                expected_counts = np.zeros(128,np.int64)
                expected_counts[rows.shot.to_numpy()*16+rows.zone.to_numpy()-1] = rows.recommendations
                np.testing.assert_array_equal(out['recommendations'],expected_counts)
                archived = metrics[(metrics.condition==c)&(metrics.environment=='C')&(metrics.policy==name)].iloc[0]
                max_error = max(abs(summary[k]-archived[k]) for k in summary)
                if max_error > 1e-10:
                    raise ValueError(f'Archived scalar metrics differ: {rel} {max_error}')
                hits = trace.table()
                if hits.num_rows!=int(out['steps'].sum()):
                    raise ValueError('Missing simulated strokes')
                hits_file.parent.mkdir(parents=True,exist_ok=True)
                mark.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory(dir=hits_file.parent) as temp:
                    staged = Path(temp)/'hits.parquet'
                    pq.write_table(hits,staged,compression='zstd')
                    staged.rename(hits_file)
                audit = dict(model=model,seed=seed,condition=c,qa=case.qa,qb=case.qb,
                    focal='A' if case.parity else 'B',archive=ARCHIVE,archive_sha256=digest(archive_file),
                    checkpoint_sha256=ck_hash,start_fields_matched=6,
                    verified_first_actions=len(e),verified_payoffs=len(e),verified_reasons=len(e),
                    verified_action_cells=128,max_historical_metric_error=max_error,
                    payoff=float(summary['model_win_value']),all_strokes=hits.num_rows,
                    focal_strokes=int(expected_counts.sum()),hits_bytes=hits_file.stat().st_size,
                    hits_sha256=digest(hits_file),path_seed=SEED+1000*c+1)
                with mark.open('x',encoding='utf-8') as f:
                    json.dump(audit,f,indent=2,allow_nan=False)
                print(model,seed,c,'matched',len(e),'trials',hits.num_rows,'strokes',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('runtime','results','raw'):
        cli.add_argument('--'+flag,type=Path,required=True)
    cli.add_argument('--model',choices=MODELS,required=True)
    cli.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    cli.add_argument('--conditions',nargs='+',type=int,choices=range(32),default=range(32))
    cli.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    args=cli.parse_args()
    trace_model(args.runtime.resolve(),args.results,args.raw,args.model,args.seeds,args.conditions,args.device)
