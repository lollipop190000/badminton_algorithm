"""Trace the reported discovery diagnostic against PR 39 and topic 14 cohorts."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.estimate_markov_q import ORDER_COLUMNS, RALLY_COLUMNS
from src.estimate_parity_markov import build_parity_events
from src.incoming_observed import feasible, SHOTS


def audit(repo, prepared, out):
    """Recount observed events and the published our/opponent/our sequence table."""
    source=repo/'03_cql_v2_policy/results/runs/20261208-regular-axelsen-rally-analysis'
    files=repo/'01_data_16zone/results/splits'
    raw=pd.concat([pd.read_csv(files/f'{s}.csv') for s in ('train','validation','test')],ignore_index=True)
    contains=lambda labels:labels.str.contains('axelsen',case=False,regex=False)
    ax=raw.loc[contains(raw.player_A)|contains(raw.player_B)].sort_values(ORDER_COLUMNS)
    evt=build_parity_events(ax,'axelsen').events[ORDER_COLUMNS].assign(eligible=True)
    ax=ax.merge(evt,how='left',on=ORDER_COLUMNS,validate='one_to_one')
    ax['is_axelsen']=contains(ax.player_A.where(ax.hitter.eq('A'),ax.player_B))
    ax['eligible']=ax.eligible.eq(True)
    ax['prior']=ax.groupby(RALLY_COLUMNS).shot_type_standardized.shift()
    ax['both']=ax.eligible & ax.groupby(RALLY_COLUMNS).eligible.shift().eq(True)
    ax['triple']=ax.both & ax.groupby(RALLY_COLUMNS).eligible.shift(2).eq(True)
    ax_source=pd.read_csv(source/'calibration/observed_shot_shares.csv')
    observed=ax.loc[ax.eligible & ax.is_axelsen].groupby('shot_type_standardized').size().sort_index()
    baseline=ax_source.set_index(ax_source.columns[0])[ax_source.columns[1]].sort_index()
    np.testing.assert_array_equal(observed.index,baseline.index)
    np.testing.assert_array_equal(observed,baseline)
    records=[]
    def append(pop, cohort, role, count, counter, **extra):
        records.append(dict(population=pop, cohort=cohort, role=role,after_smash=int(count),
                            counter_smash=int(counter),counter_rate=counter/count if count else np.nan,**extra))
    for role,selected in [('axelsen',ax.is_axelsen),('opponent_of_axelsen',~ax.is_axelsen)]:
        for method in ['eligible','both','triple']:
            sample=ax.loc[selected & ax[method] & ax.prior.eq('smash')]
            append('observed_PR39_20_matches',method,role,len(sample),sample.shot_type_standardized.eq('smash').sum())
    sequences=pd.read_parquet(source/'comparison/three_stroke_sequences.parquet')
    seq=sequences.query("model=='M0' and family=='Bellman' and opponent_reply=='smash'").copy()
    seq['counter']=seq['count'].where(seq.our_next.eq('smash'),0)
    for keys in [('opponent',),('opponent','condition')]:
        for group,frame in seq.groupby(list(keys)):
            group=group if isinstance(group,tuple) else (group,)
            append('simulated_PR39', 'complete_three_shot_sequence','controlled',frame['count'].sum(),
                   frame.counter.sum(),**dict(zip(keys, group)))
    obs=pd.read_parquet(prepared/'observed.parquet')
    b=pd.read_csv(repo/'14_stamina_policy_integration/results/runs/20261125-opening-cost-ledger-codex/ledger_budget_table.csv')
    budgets=b.query("model_id=='M0_v2' and definition=='hybrid'").set_index('percentile').budget_J_per_kg
    after=obs.loc[obs.incoming.eq(SHOTS.index('smash'))]
    for split,events in after.groupby('split'):
        for p,q in product(budgets.index,repeat=2):
            sub=feasible(events,budgets[p],budgets[q])
            for role,frame in [('both',sub),('A',sub[sub.parity.eq(1)]),('B',sub[sub.parity.eq(0)])]:
                append('observed_topic14',split,role,len(frame),frame.actual.eq(SHOTS.index('smash')).sum(),
                       p_focal=p,p_other=q)
    pd.DataFrame(records).to_csv(out/'discovery_denominator_audit.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','prepared','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    audit(args.repo,args.prepared,args.out)
