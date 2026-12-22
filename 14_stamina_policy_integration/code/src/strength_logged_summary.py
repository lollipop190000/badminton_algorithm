"""Paired accuracy, response distributions and sensitivity to lambda on logged strokes."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.estimate_markov_q import ORDER_COLUMNS
from src.incoming_observed import SHOTS
from src.strength_logged_baseline import PAIRS
from src.strength_observed import FACTORS, MODELS, TOPIC, LEGACY_RUN, archived_file


KEYS=[*ORDER_COLUMNS,'p_focal','p_other']
CONTEXT=['split','state_i','parity','own_remaining','other_remaining','incoming','receive_zone','actual']
POLICIES=[('baseline','baseline'), *[(p,l) for l in FACTORS for p in ('zone','incoming')]]
OBSERVED=('observed','observed')


def action_field(pair):
    policy, strength = pair
    return f'{policy}_{strength}_action'


def decisions(run,model):
    shared=None
    for policy,level in POLICIES:
        paths=[run/model/level/'logged'/f'{policy}_p{a}_p{b}.parquet' for a,b in PAIRS]
        rows=pd.concat((pd.read_parquet(p,columns=[*KEYS,*CONTEXT,'policy','action','predicted','target_zone'])
                        for p in paths),ignore_index=True)
        if (not rows.policy.eq(policy).all() or rows.duplicated(KEYS).any() or rows.isna().any().any()
                or not rows.action.between(0,127).all() or not rows.predicted.eq(rows.action//16).all()
                or not rows.target_zone.eq(1+rows.action%16).all()
                or set(map(tuple,rows[['p_focal','p_other']].drop_duplicates().to_numpy()))!=set(PAIRS)):
            raise ValueError(f'Invalid {model}/{level}/{policy} decisions')
        rows=rows.set_index(KEYS).sort_index()
        if shared is None: shared=rows[CONTEXT].copy()
        else: pd.testing.assert_frame_equal(shared[CONTEXT],rows[CONTEXT],check_exact=True)
        shared[action_field((policy,level))]=rows.action.astype(np.uint8)
    return shared.reset_index()


def cases(frame):
    previous=frame.incoming.to_numpy()
    yield 'all','match',np.ones(len(frame),dtype=bool)
    for shot,replies in [('smash',('smash','defensive_shot')),('drop',('high_clear','under_clear')),
                         ('hairpin',('high_clear','under_clear'))]:
        for reply in replies:
            yield shot,reply,previous==SHOTS.index(shot)


def cohorts(frame):
    yield 'p50_p50',frame.loc[frame.p_focal.eq(50)&frame.p_other.eq(50)].reset_index(drop=True)
    yield 'within_hit_equal_budgets',frame.reset_index(drop=True)


def weights_and_bootstrap(frame):
    weights=1/frame.groupby(ORDER_COLUMNS,sort=False).actual.transform('size').to_numpy()
    ids,code=np.unique(frame.match_id,return_inverse=True)
    draws=np.random.default_rng(20261209).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000)
    return weights,code,draws


def estimate(frame,mask,response,columns,weights,code,draws):
    k=draws.shape[1]
    den=np.bincount(code[mask],weights=weights[mask],minlength=k)
    n=float(den.sum())
    bootstrap_den=draws@den
    points,intervals={},{}
    include=columns if response=='match' else {**columns,OBSERVED:frame.actual.to_numpy()}
    target=frame.actual.to_numpy()[mask] if response=='match' else SHOTS.index(response)
    for name,pred in include.items():
        num=np.bincount(code[mask],weights=weights[mask]*(pred[mask]==target),minlength=k)
        points[name]=num.sum()/n if n else np.nan
        intervals[name]=np.divide(draws@num,bootstrap_den,out=np.full(len(draws),np.nan),
                                  where=bootstrap_den>0)
    return round(n),int((den>0).sum()),points,intervals


def ci(values):
    return np.nanquantile(values,[.025,.975]) if np.isfinite(values).any() else (np.nan,np.nan)


def contrast_pairs():
    baseline=POLICIES[0]
    for strength in FACTORS:
        yield ('zone',strength),baseline
        yield ('incoming',strength),baseline
        yield ('incoming',strength),('zone',strength)
    for policy in ('zone','incoming'):
        yield (policy,'middle'),(policy,'low')
        yield (policy,'high'),(policy,'middle')
        yield (policy,'high'),(policy,'low')


def analyze_model(model,wide,lambdas):
    rates,contrasts,combinations=[],[],[]
    for split,sub in wide.groupby('split'):
        for cohort,frame in cohorts(sub):
            w,code,draws=weights_and_bootstrap(frame)
            picks={key:frame[action_field(key)].to_numpy()//16 for key in POLICIES}
            for incoming,response,mask in cases(frame):
                n,m,pt,bt=estimate(frame,mask,response,picks,w,code,draws)
                row=dict(model=model,split=split,cohort=cohort,incoming=incoming,response=response,
                         unique_receipts=n,matches=m)
                for key,point in pt.items():
                    policy,strength=key
                    lo,hi=ci(bt[key])
                    rates.append(dict(**row,policy=policy,strength=strength,**{'lambda':lambdas.get(strength,0.)},
                                      rate=point,low=lo,high=hi,weighted_numerator=point*n))
                for left,right in contrast_pairs():
                    lo,hi=ci(bt[left]-bt[right])
                    contrasts.append(dict(**row,left_policy=left[0],left_strength=left[1],right_policy=right[0],
                                          right_strength=right[1],delta=pt[left]-pt[right],low=lo,high=hi))
            for (policy,strength),pred in {**picks,OBSERVED:frame.actual.to_numpy()}.items():
                counts=np.zeros((16,8,8))
                np.add.at(counts,(frame.receive_zone.to_numpy()-1,frame.incoming.to_numpy(),pred),w)
                for z,s,t in np.ndindex(counts.shape):
                    total=counts[z,s].sum();count=counts[z,s,t]
                    combinations.append(dict(model=model,split=split,cohort=cohort,policy=policy,strength=strength,
                            receive_zone=z+1,incoming=SHOTS[s],response=SHOTS[t],weighted_count=count,
                            unique_receipts=round(total),rate=count/total if total else np.nan))
    return rates,contrasts,combinations


def compare_costs(frames):
    # Intersect at each nominal budget pair before normalizing per physical stroke.
    context=['split','state_i','parity','incoming','receive_zone','actual']
    columns=[*KEYS,*context,*map(action_field,POLICIES)]
    common=frames['M0_v2'][columns].merge(frames['M3_v2'][columns],on=KEYS,
                how='inner',suffixes=('_m0','_m3'),validate='one_to_one')
    for name in context:
        if not common[name+'_m0'].eq(common[name+'_m3']).all():
            raise ValueError(f'Cost models disagree on observed {name}')
        common[name]=common[name+'_m0']
    result=[]
    for split,sub in common.groupby('split'):
        for cohort,frame in cohorts(sub):
            w,code,draws=weights_and_bootstrap(frame)
            picks={(model,key):frame[action_field(key)+'_'+model].to_numpy()//16
                   for model in ('m0','m3') for key in POLICIES}
            agreement={}
            for key in POLICIES:
                identical_shot=picks['m0',key] == picks['m3',key]
                identical_action=frame[action_field(key)+'_m0'].eq(frame[action_field(key)+'_m3']).to_numpy()
                estimates={}
                for label,status in [('shot',identical_shot),('action',identical_action)]:
                    denominators=np.bincount(code,weights=w,minlength=draws.shape[1])
                    numerators=np.bincount(code,weights=w*status,minlength=draws.shape[1])
                    lower,upper=ci((draws@numerators)/(draws@denominators))
                    estimates.update({f'model_{label}_agreement':numerators.sum()/denominators.sum(),
                                      f'model_{label}_agreement_low':lower,f'model_{label}_agreement_high':upper})
                agreement[key]=estimates
            for incoming,response,mask in cases(frame):
                n,m,pt,bt=estimate(frame,mask,response,picks,w,code,draws)
                for key in POLICIES:
                    left,right=('m3',key),('m0',key)
                    lo,hi=ci(bt[left]-bt[right])
                    result.append(dict(split=split,cohort=cohort,incoming=incoming,response=response,
                         unique_receipts=n,matches=m,policy=key[0],strength=key[1],
                         m3_rate=pt[left],m0_rate=pt[right],delta=pt[left]-pt[right],low=lo,high=hi,
                         **(agreement[key] if response=='match' else {})))
    return result


def audit_action_support(repo,model,frame):
    contract=repo/'03_cql_v2_policy/results/budget_cql/runs'/f'20261104-budget-cql-integrated-{model[:2]}-codex'
    support=np.load(contract/'common_mask.npy',allow_pickle=False).reshape(4096,128)
    audits=[]
    for policy,strength in POLICIES:
        for split,rows in frame.groupby('split'):
            h=rows.state_i.to_numpy(int)
            chosen=rows[action_field((policy,strength))].to_numpy(int)
            allowed=support[h,chosen]
            if not allowed.all():
                raise ValueError(f'{model}/{policy}/{strength}: recommendation outside frozen support')
            audits.append(dict(model=model,policy=policy,strength=strength,split=split,
                               budget_stroke_decisions=len(rows),supported=int(allowed.sum())))
    return audits


def m0_reference_audit(repo,rates,contrasts,combinations):
    legacy=repo/TOPIC/'results/runs'/LEGACY_RUN
    records=[]
    sources=[
        ('logged_accuracy_and_responses.csv',rates,['split','cohort','incoming','response','policy'],
         ['rate','low','high','weighted_numerator','unique_receipts','matches']),
        ('logged_paired_differences.csv',contrasts,['split','cohort','incoming','response','left','right'],
         ['delta','low','high','unique_receipts','matches']),
        ('logged_all_combinations.csv',combinations,
         ['split','cohort','policy','receive_zone','incoming','response'],['weighted_count','unique_receipts','rate'])]
    for name,group,keys,numeric in sources:
        data=pd.DataFrame(group)
        keep=data.model.eq('M0_v2')
        if 'strength' in data:
            keep &= data.strength.isin(('baseline','middle','observed'))
        else:
            keep &= data.left_strength.eq('middle') & data.right_strength.isin(('middle','baseline'))
            data=data.rename(columns={'left_policy':'left','right_policy':'right'})
        ours=data.loc[keep,keys+numeric].set_index(keys).sort_index()
        original=pd.read_csv(archived_file(legacy,name)).set_index(keys).sort_index()[numeric]
        pd.testing.assert_index_equal(original.index,ours.index)
        delta=ours.to_numpy(dtype=float)-original.to_numpy(dtype=float)
        np.testing.assert_allclose(ours.to_numpy(dtype=float),original.to_numpy(dtype=float),
                                   rtol=0.,atol=1e-8,equal_nan=True)
        records.append(dict(source=name,rows=len(ours),max_absolute_difference=np.nanmax(np.abs(delta))))
    return records


def summarize(run,repo=None):
    if repo is None:
        from src.stamina_environment import REPO
        repo=REPO
    run=Path(run)
    schedule=json.loads((run/'calibration/strengths.json').read_text())['lambda_by_level']
    rates,contrasts,combinations=[],[],[]
    frames={}; support=[]
    for model in MODELS:
        frames[model]=decisions(run,model)
        support.extend(audit_action_support(repo,model,frames[model]))
        frames[model].to_parquet(run/f'strength_logged_predictions_{model}.parquet',compression='zstd',index=False)
        r,c,k=analyze_model(model,frames[model],schedule)
        rates.extend(r);contrasts.extend(c);combinations.extend(k)
    for name,rows in [('rates',rates),('contrasts',contrasts),('all_combinations',combinations),
                      ('common_cost',compare_costs(frames)),('support_audit',support),
                      ('m0_reference_audit',m0_reference_audit(repo,rates,contrasts,combinations))]:
        pd.DataFrame(rows).to_csv(run/f'strength_logged_{name}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    summarize(parser.parse_args().run)
