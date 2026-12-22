"""Read published M0 decisions and query the numerically validated M3 baselines."""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.estimate_markov_q import ORDER_COLUMNS
from src.incoming_experiment import publish_shard
from src.incoming_observed import evaluate_logged, feasible
from src.stamina_bellman_validate import load_validated_grid, policy_for_grid
from src.stamina_environment import build_environments
from src.strength_observed import LEGACY_RUN, TOPIC, archived_file


PERCENTILES = (25,50,75,90)
PAIRS = tuple(product(PERCENTILES,repeat=2))


def levels(repo,model):
    table=pd.read_csv(repo/TOPIC/'results/runs/20261125-opening-cost-ledger-codex/ledger_budget_table.csv',
                      float_precision='round_trip')
    rows=table.loc[table.model_id.eq(model)&table.definition.eq('hybrid')]
    if sorted(rows.percentile.tolist())!=list(PERCENTILES):
        raise ValueError(f'{model}: unexpected budget quantiles')
    return rows.set_index('percentile').budget_J_per_kg.to_dict()


def restore_m0(repo,run):
    published=repo/TOPIC/'results/runs'/LEGACY_RUN
    wide=pd.read_parquet(archived_file(published,'logged_predictions.parquet'))
    observed=pd.read_parquet(run/'calibration/M0_v2/observed.parquet')
    budgets=levels(repo,'M0_v2')
    audits=[]
    with TemporaryDirectory(dir=run) as scratch:
        tmp=Path(scratch)
        for fp,op in PAIRS:
            old=wide.loc[wide.p_focal.eq(fp)&wide.p_other.eq(op)].set_index(ORDER_COLUMNS).sort_index()
            actual=feasible(observed,budgets[fp],budgets[op]).set_index(ORDER_COLUMNS).sort_index()
            cols=['split','state_i','parity','own_remaining','other_remaining','incoming','actual','receive_zone']
            pd.testing.assert_frame_equal(old[cols],actual[cols],check_exact=True)
            for policy in ('baseline','zone','incoming'):
                rows=actual.reset_index()
                action=old[policy+'_action'].to_numpy(int)
                if np.any((action<0)|(action>=128)): raise ValueError('Invalid published action')
                rows['action'],rows['predicted'],rows['target_zone']=action,action//16,action%16+1
                rows['policy'],rows['p_focal'],rows['p_other']=policy,fp,op
                output=tmp/f'{policy}_p{fp}_p{op}.parquet'
                rows.to_parquet(output,index=False)
                group='baseline' if policy=='baseline' else 'middle'
                publish_shard(output,run/'M0_v2'/group/'logged'/output.name)
            audits.append(dict(p_focal=fp,p_other=op,decisions=len(actual),rows_verified=3*len(actual)))
        summary=tmp/'m0_published_decision_audit.csv'
        pd.DataFrame(audits).to_csv(summary,index=False)
        publish_shard(summary,run/summary.name)


def historical_bindings(repo):
    runs=repo/TOPIC/'results/runs'
    config=json.loads((runs/'20261125-updated-stamina-bellman-m3-all-codex/config.json').read_text())
    bindings={}
    for name in config['bellman_run']:
        records=pd.read_csv(runs/name/'stamina_bellman_validation.csv')
        for row in records.itertuples():
            if row.model_id=='M3_v2' and row.passed and getattr(row,'environment','C')=='C':
                bindings.setdefault((int(row.p_A),int(row.p_B),int(row.parity)),
                     (name,getattr(row,'query_mode','bilinear'),row.grid_file))
    if len(bindings)!=32: raise ValueError('Expected 32 validated M3 baseline directions')
    return bindings


def evaluate_m3(repo,run):
    model='M3_v2'
    kernel=build_environments(repo/'.runtime',model)[2]['C']
    budgets=levels(repo,model)
    frame=pd.read_parquet(run/'calibration'/model/'observed.parquet')
    checks=historical_bindings(repo)
    audits=[]
    with TemporaryDirectory(dir=run) as scratch:
        tmp=Path(scratch)
        for fp,op in PAIRS:
            # Each pair is expressed in focal/opponent coordinates.
            name,mode,artifact=checks[fp,op,1]
            if checks[op,fp,0]!=(name,mode,artifact):
                raise ValueError('Physical role exchange uses a different archived M3 policy')
            ta,tb=budgets[fp],budgets[op]
            grid=load_validated_grid(name,model,fp,op,1,total_a=ta,total_b=tb)
            rev=load_validated_grid(name,model,op,fp,0,total_a=tb,total_b=ta)
            try:
                canonical=policy_for_grid(kernel,grid)
                def choose(h,a,b,prev):
                    return canonical(h,np.ones_like(h),a,b,np.zeros_like(h))
                evaluate_logged(frame,fp,op,ta,tb,choose,'baseline',tmp)
                piece=tmp/'logged'/f'baseline_p{fp}_p{op}.parquet'
                rows=pd.read_parquet(piece)
                b=rows.loc[rows.parity.eq(0)]
                h=b.state_i.to_numpy(int)
                physical=policy_for_grid(kernel,rev)(h,np.zeros_like(h),b.other_remaining.to_numpy(),
                                b.own_remaining.to_numpy(),np.zeros_like(h))
                np.testing.assert_array_equal(physical,b.action)
                expected=len(feasible(frame,ta,tb))
                if len(rows)!=expected or rows.duplicated(ORDER_COLUMNS).any():
                    raise ValueError('M3 baseline does not cover every eligible decision exactly once')
                audits.append(dict(model=model,p_focal=fp,p_other=op,query_mode=mode,
                    source_run=name,grid_file=artifact,decisions=len(rows),focal_B_rechecked=len(b),
                    mismatches=int(np.count_nonzero(physical!=b.action))))
                publish_shard(piece,run/model/'baseline/logged'/piece.name)
                print('Verified M3 baseline',fp,op,len(rows),mode,flush=True)
            finally:
                grid.values._mmap.close()
                rev.grid.values._mmap.close()
        audit=tmp/'m3_logged_baseline_audit.csv'
        pd.DataFrame(audits).to_csv(audit,index=False)
        publish_shard(audit,run/audit.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path)
    parser.add_argument('run',type=Path)
    a=parser.parse_args()
    restore_m0(a.repo,a.run)
    evaluate_m3(a.repo,a.run)
