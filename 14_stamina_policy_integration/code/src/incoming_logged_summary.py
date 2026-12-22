"""Paired reception-level summaries with match-cluster resampling."""
from itertools import product
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from src.incoming_observed import SHOTS
from src.estimate_markov_q import ORDER_COLUMNS


POLICIES = ('baseline','zone','incoming')
PERCENTILES = (25,50,75,90)
KEYS = [*ORDER_COLUMNS, 'p_focal','p_other']


def paired_rows(files):
    pieces = [pd.read_parquet(path) for path in files]
    if not pieces:
        raise ValueError('No policy predictions')
    raw = pd.concat(pieces,ignore_index=True)
    if raw.duplicated(KEYS+['policy']).any() or set(raw.policy)!=set(POLICIES):
        raise ValueError('Duplicate decision or missing prediction policy')
    shared = ['match_id','set_id','rally_id','stroke_no','p_focal','p_other','split','receive_zone','incoming','actual']
    wide = raw.pivot(index=shared,columns='policy',values='predicted')
    wide = wide.rename(columns={'incoming':'incoming_prediction'}).reset_index()
    if wide.isna().any().any() or wide.duplicated(KEYS).any():
        raise ValueError('Policy decision keys do not match')
    return wide


def match_statistics(frame, context, response, weights, draws):
    index = np.flatnonzero(context)
    match_ids, codes = np.unique(frame.match_id,return_inverse=True)
    den = np.bincount(codes[index],weights=weights[index],minlength=len(match_ids))
    points, samples = {},{}
    names = list(POLICIES)
    if response != 'match':
        names.append('observed')
    for name in names:
        col = {'observed':'actual','incoming':'incoming_prediction'}.get(name,name)
        selected = frame[col].to_numpy()[index]
        success = selected == (frame.actual.to_numpy()[index] if response=='match' else response)
        num = np.bincount(codes[index],weights=weights[index]*success,minlength=len(match_ids))
        points[name] = num.sum() / den.sum() if den.sum() else np.nan
        total = draws @ den
        samples[name] = np.divide(draws @ num,total,out=np.full(len(total),np.nan),where=total>0)
    return den.sum(),(den>0).sum(),points,samples


def analyze(out, files=None):
    out = Path(out)
    wide = paired_rows(files if files is not None else sorted((out/'logged').glob('*.parquet')))
    if set(map(tuple,wide[['p_focal','p_other']].drop_duplicates().to_numpy()))!=set(product(PERCENTILES,repeat=2)):
        raise ValueError('Expected all 16 budget scenarios')
    rows, differences, all_pairs = [], [], []
    for split in ('validation','test'):
        sub = wide[wide.split.eq(split)].copy()
        if sub.empty:
            raise ValueError(f'Missing split {split}')
        for population,frame in [('p50_p50',sub[sub.p_focal.eq(50)&sub.p_other.eq(50)]),
                                  ('within_hit_equal_budgets',sub)]:
            frame = frame.reset_index(drop=True)
            weights = 1/frame.groupby(ORDER_COLUMNS).actual.transform('size').to_numpy()
            n_matches = frame.match_id.nunique()
            draws = np.random.default_rng(20261209).multinomial(n_matches,np.full(n_matches,1/n_matches),size=2000)
            incoming = frame.incoming.to_numpy()
            cases = [('all','match',np.ones(len(frame),bool))]
            for prev, candidates in [('smash',['smash','defensive_shot']),
                                     ('drop',['high_clear','under_clear']),('hairpin',['high_clear','under_clear'])]:
                cases.extend((prev,SHOTS.index(resp),incoming==SHOTS.index(prev)) for resp in candidates)
            for prev,response,mask in cases:
                den,matches,points,boots = match_statistics(frame,mask,response,weights,draws)
                desc = dict(split=split,cohort=population,incoming=prev,
                            response=SHOTS[response] if isinstance(response,int) else response,
                            unique_receipts=round(den),matches=int(matches))
                for model,value in points.items():
                    ci = np.nanquantile(boots[model],[.025,.975]) if np.isfinite(value) else [np.nan,np.nan]
                    rows.append(dict(**desc,policy=model,rate=value,low=ci[0],high=ci[1],
                                     weighted_numerator=den*value))
                for left,right in [('zone','baseline'),('incoming','zone'),('incoming','baseline')]:
                    delta = boots[left]-boots[right]
                    ci = np.nanquantile(delta,[.025,.975]) if np.isfinite(delta).any() else [np.nan,np.nan]
                    differences.append(dict(**desc,left=left,right=right,delta=points[left]-points[right],
                                            low=ci[0],high=ci[1]))
            for policy,col in [('observed','actual'),('baseline','baseline'),('zone','zone'),
                               ('incoming','incoming_prediction')]:
                counts = np.zeros((16,8,8))
                np.add.at(counts,(frame.receive_zone.to_numpy()-1,incoming,frame[col]),weights)
                for z,prev,resp in np.ndindex(counts.shape):
                    den = counts[z,prev].sum()
                    all_pairs.append(dict(split=split,cohort=population,policy=policy,receive_zone=z+1,
                                     incoming=SHOTS[prev],response=SHOTS[resp],weighted_count=counts[z,prev,resp],
                                     unique_receipts=round(den),rate=counts[z,prev,resp]/den if den else np.nan))
    for name, records in [('logged_accuracy_and_responses',rows),('logged_paired_differences',differences),
                          ('logged_all_combinations',all_pairs)]:
        pd.DataFrame(records).to_csv(out/f'{name}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    analyze(parser.parse_args().run)
