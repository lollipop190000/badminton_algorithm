"""Recount identical openings and all controlled simulated shots across policies."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.budget_cql_contract import digest
from src.estimate_markov_q import ACTION_TO_INDEX, MID_RALLY_ACTIONS
from src.rare_simulation import SEEDS
from src.strength_rollout import MODELS
from src.strength_rollout_assets import CONFIGS, source_dirs

COHORTS = ('simulated_first_focal','simulated_all_focal')
GROUP = ['model','cohort','policy','strength']
SHOTS = np.array(MID_RALLY_ACTIONS)
NCELLS = 8*16*8


def combine_seeds(frame, keys):
    group=frame.groupby(keys,sort=False)
    counts=group[['count','denominator']].sum()
    counts['rate']=counts['count']/counts.denominator.replace(0,np.nan)
    stats=group.rate.agg(seed_mean_rate='mean',seed_min_rate='min',seed_max_rate='max')
    stats['n_seeds']=group.seed.nunique()
    stats['n_seeds_with_support']=group.rate.count()
    return counts.join(stats).reset_index()


def read_counts(file, cql):
    common=['trial','stroke_no','controlled','state_i','previous_shot','receiving_zone']
    columns=common+(['selected_action','reason'] if cql else ['selected_shot','target_zone','reason'])
    hit=pq.read_table(file,columns=columns).to_pandas()
    if cql:
        previous=hit.previous_shot.to_numpy(np.int64)
        action=hit.selected_action.to_numpy(np.int64)
        ended=hit.reason.to_numpy()>=0
    else:
        previous=hit.previous_shot.map(ACTION_TO_INDEX).to_numpy(np.int64)
        action=hit.selected_shot.map(ACTION_TO_INDEX).to_numpy(np.int64)*16+hit.target_zone.to_numpy(np.int64)-1
        ended=hit.reason.ne('continue').to_numpy()
    trial=hit.trial.to_numpy()
    state=hit.state_i.to_numpy(np.int64)
    zone=hit.receiving_zone.to_numpy(np.int64)-1
    own=hit.controlled.to_numpy()
    step=hit.stroke_no.to_numpy()
    np.testing.assert_array_equal(state%16,zone)
    np.testing.assert_array_equal(own,step%2==0)
    start=step==4
    np.testing.assert_array_equal(trial[start],np.arange(20000))
    first=np.stack([state[start],previous[start]],axis=1)
    live=np.arange(20000)
    pre=np.zeros(20000,np.int64)
    prior_target=np.zeros(20000,np.int64)
    starts=np.flatnonzero(np.r_[True,np.diff(step)!=0])
    for i,(lo,hi) in enumerate(zip(starts,np.r_[starts[1:],len(step)])):
        sl=slice(lo,hi)
        np.testing.assert_array_equal(trial[sl],live)
        if step[lo]!=4+i:
            raise ValueError('Discontinuous stroke order')
        if i:
            np.testing.assert_array_equal(previous[sl],pre[live])
            np.testing.assert_array_equal(zone[sl],prior_target[live])
        pre[live]=action[sl]//16
        prior_target[live]=action[sl]%16
        live=live[~ended[sl]]
    if len(live):
        raise ValueError('Unfinished simulated rallies')
    cell=(previous*16+zone)*8+action//16
    counts=np.stack([np.bincount(cell[mask],minlength=NCELLS) for mask in (start,own)]).reshape(2,8,16,8)
    return first,counts,len(hit)


def seed_frames(cubes):
    rows=[]
    incoming,zone,response=np.indices((8,16,8)).reshape(3,-1)
    for (model,policy,strength,seed),stack in cubes.items():
        for cohort,counts in zip(COHORTS,stack):
            if cohort==COHORTS[0] and counts.sum()!=640000:
                raise ValueError('Unexpected opening sample count')
            rows.append(pd.DataFrame(dict(model=model,cohort=cohort,policy=policy,strength=strength,seed=seed,
                incoming_index=incoming,receiving_zone=zone+1,response_index=response,
                incoming=SHOTS[incoming],response=SHOTS[response],count=counts.ravel())))
    return pd.concat(rows,ignore_index=True)


def conditional(frame,keys,zone=False):
    fields=keys+['incoming_index','incoming']+(['receiving_zone'] if zone else [])
    count=frame.groupby(fields+['response_index','response'],sort=False)['count'].sum().reset_index()
    count['denominator']=count.groupby(fields,sort=False)['count'].transform('sum')
    count['rate']=count['count']/count.denominator.replace(0,np.nan)
    return count


def rare_summary(pairs,labels):
    keys=GROUP+['seed']
    merged=pairs.merge(labels[['incoming_index','response_index','rare','unobserved']],
                       on=['incoming_index','response_index'],validate='many_to_one')
    total=merged.groupby(keys,sort=False)['count'].sum().rename('denominator')
    pieces=[]
    for flag in ('rare','unobserved'):
        counts=merged[merged[flag]].groupby(keys,sort=False)['count'].sum()
        frame=total.to_frame().join(counts.rename('count')).fillna(0).reset_index()
        frame['rate']=frame['count']/frame.denominator
        pieces.append(frame.assign(category=flag))
    return pd.concat(pieces,ignore_index=True)


def recount(results,raw,strength_results,strength_raw,prior_results,prior_raw):
    cubes={}
    audits=[]
    for model in MODELS:
        for c in range(32):
            reference=None
            for strength,policy,seed in [(s,p,0) for s,p in CONFIGS]+[('none','cql53',s) for s in SEEDS]:
                cql=policy=='cql53'
                if cql:
                    rel=Path(model)/f'seed{seed}'/f'condition_{c:02}'
                    mark=json.loads((results/'simulation_cases'/rel.with_suffix('.json')).read_bytes())
                    if (mark['condition'],mark['seed'],mark['model'])!=(c,seed,model):
                        raise ValueError('Invalid CQL case identity')
                    file=raw/rel/'hits.parquet'
                    expected_hash=mark['hits_sha256']
                else:
                    meta,folder=source_dirs(strength_results,strength_raw,prior_results,prior_raw,model,strength,policy)
                    label=f'condition_{c:02}'
                    mark=json.loads((meta/'rollout'/policy/(label+'.json')).read_bytes())
                    expected_hash=mark['files']['hits.parquet']['sha256']
                    file=folder/policy/label/'hits.parquet'
                if digest(file)!=expected_hash:
                    raise ValueError(f'Simulated raw hash differs: {file}')
                first,count,hits=read_counts(file,cql)
                if reference is None:
                    reference=first
                else:
                    np.testing.assert_array_equal(first,reference)
                if cql:
                    if count[1].sum()!=mark['focal_strokes'] or hits!=mark['all_strokes']:
                        raise ValueError('Recount differs from original CQL validation')
                    audits.append(mark)
                key=(model,policy,strength,seed)
                if key not in cubes:
                    cubes[key]=np.zeros_like(count)
                cubes[key]+=count
            print(model,c,'verified all trial openings and transitions',flush=True)
    labels=pd.read_csv(results/'train_response_pairs.csv')
    base=seed_frames(cubes)
    pairseed=conditional(base,GROUP+['seed'])
    zoneseed=conditional(base,GROUP+['seed'],zone=True)
    pair_keys=GROUP+['incoming_index','response_index','incoming','response']
    catseed=rare_summary(pairseed,labels)
    tables=dict(rare_sim_pairs=combine_seeds(pairseed,pair_keys),
                rare_sim_zone_pairs=combine_seeds(zoneseed,pair_keys+['receiving_zone']),
                rare_sim_seed_pairs=pairseed,rare_sim_seed_zone_pairs=zoneseed,
                rare_sim_summary=combine_seeds(catseed,GROUP+['category']).rename(columns={'count':'total_count'}),
                rare_sim_seed_summary=catseed,rare_sim_cql_reproduction=pd.DataFrame(audits))
    # Previously published full-path Bellman counts give an independent check over every cell.
    archived=pd.read_csv(strength_results/'strength_rollout_response_all.csv')
    match=archived.rename(columns=dict(previous_shot='incoming',selected_shot='response',recommendations='expected'))
    got=tables['rare_sim_zone_pairs']
    got=got[(got.policy!='cql53')&(got.cohort==COHORTS[1])]
    checked=got.merge(match,on=['model','policy','strength','incoming','response','receiving_zone'],validate='one_to_one')
    if len(checked)!=14336 or not checked['count'].eq(checked.expected).all():
        raise ValueError('Previous complete Bellman response counts differ')
    return tables


def write(results,tables):
    for name,frame in tables.items():
        if name=='rare_sim_seed_zone_pairs':
            file=results/(name+'.parquet')
            if file.exists():
                raise FileExistsError(file)
            frame.to_parquet(file,index=False,compression='zstd')
        else:
            with (results/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
                frame.to_csv(f,index=False,lineterminator='\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('results','raw','strength-results','strength-raw','prior-results','prior-raw'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    tables=recount(args.results,args.raw,args.strength_results,args.strength_raw,args.prior_results,args.prior_raw)
    args.out.mkdir(exist_ok=True,parents=True)
    write(args.out,tables)
