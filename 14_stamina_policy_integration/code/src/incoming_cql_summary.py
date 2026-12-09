"""Compare the re-fitted CQL with identical-state historical predictions and rollouts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.incoming_cql_eval import PRIOR_RUN, SMASH
from src.incoming_cql_train import MODELS, SEEDS, TOPIC
from src.rare_simulation import ARCHIVE, checked, outputs


BELLMAN=["baseline",*(f'{p}_{s}' for p in ('zone','incoming') for s in ('low','middle','high'))]
CAUSES=['natural_win','natural_loss','self_exhaustion','opponent_exhaustion','both_exhaustion']
NAME={k:k for k in BELLMAN}|{'cql':'cql53'}


def observed(run):
    f=pd.read_parquet(run/'observed_predictions.parquet')
    rows, contrasts = [], []
    for model,g in f.groupby('model'):
        received=g.incoming.eq(SMASH).to_numpy()
        actual=g.actual.to_numpy()
        match=pd.Categorical(g.match_id)
        matches=len(match.categories)
        group=match.codes
        rng=np.random.default_rng(20261209)
        boot=rng.multinomial(matches,np.repeat(1./matches,matches),2000)
        estimates={}
        cols={'actual':None,'cql53':[f'cql53_seed{s}_action' for s in SEEDS],
              'cql61':[f'cql61_seed{s}_action' for s in SEEDS]} | {
               k:[f'{k if k!="baseline" else "baseline_baseline"}_action'] for k in BELLMAN}
        for key,fields in cols.items():
            action=actual[:,None] if fields is None else g[fields].to_numpy()//16
            n=action.shape[1]
            for metric,pop,hits in [('accuracy',np.ones(len(g),bool),action==actual[:,None]),
                                     ('counter_smash',received,action==SMASH),('defense_after_smash',received,action==0)]:
                if key=='actual' and metric=='accuracy':
                    continue
                hit_count=int(hits[pop].sum())
                den=np.bincount(group[pop],minlength=matches)
                hit=np.bincount(group[pop],weights=hits[pop].mean(1),minlength=matches)
                dist=(boot @ hit)/(boot @ den)
                estimates[key,metric]=(hit_count/(int(pop.sum())*n),dist)
                low,high=np.quantile(dist,[.025,.975])
                rows.append(dict(model=model,policy=key,metric=metric,unique_receipts=int(pop.sum()),seeds=n,
                                 count=hit_count,denominator=int(pop.sum())*n,rate=hit_count/(int(pop.sum())*n),
                                 low=low,high=high))
        for ref in ('cql53',*BELLMAN):
            for m in ('accuracy','counter_smash','defense_after_smash'):
                new,dist=estimates['cql61',m]
                baseline,prev=estimates[ref,m]
                low,high=np.quantile(dist-prev,[.025,.975])
                contrasts.append(dict(model=model,metric=m,policy='cql61',comparator=ref,
                                      difference=new-baseline,low=low,high=high))
    return pd.DataFrame(rows),pd.DataFrame(contrasts)


def simulation(repo,run):
    top=repo/TOPIC/'results/runs'
    prior=top/PRIOR_RUN
    stats=pd.read_csv(checked(prior,'response_comparison.csv',outputs(prior)))
    prev=pd.read_csv(checked(prior,'rare_sim_cql_reproduction.csv',outputs(prior)))
    strengths=top/'20261209-response-strengths-v1'
    bell=pd.read_csv(checked(strengths,'strength_rollout_summary.csv',outputs(strengths)))
    paired=[]
    final=[]
    archive=top/ARCHIVE
    hashes=outputs(archive)
    for model in MODELS:
        g=pd.read_csv(run/model/'conditions.csv')
        if len(g)!=160 or g[['seed','condition']].duplicated().any() or not g.samples.eq(20000).all():
            raise ValueError('Incomplete matched simulation')
        legacy=prev.loc[prev.model.eq(model)]
        if len(legacy)!=160 or not legacy.verified_payoffs.eq(20000).all():
            raise ValueError('Archived 53-feature payoff reproduction is incomplete')
        simulations=stats.query("model==@model and incoming=='smash' and response=='smash' and cohort in ['simulation_fourth','simulation_all']")
        lookup=simulations.set_index(['policy_key','cohort'])
        old_actual=np.empty((32,5))
        with np.load(run/model/'matched_trials.npz',allow_pickle=False) as new:
            for c in range(32):
                with np.load(checked(archive,f'{model}/condition_{c:02}.npz',hashes),allow_pickle=False) as old:
                    old_payoffs=np.stack([old[f'C__cql53_seed{s}'] for s in SEEDS])
                old_actual[c]=old_payoffs.mean(1)/2
                current=new['payoff2'][c]
                selected=g.loc[g.condition.eq(c)].sort_values('seed')
                np.testing.assert_allclose(current.mean(1)/2,selected.model_win_value,rtol=0,atol=1e-15)
                if not np.array_equal(new['receptions'][c].sum(1),selected.all_receiving_smash):
                    raise ValueError('Replay counter-smash denominator changed')
                d=(current.astype(float)-old_payoffs).mean(axis=0)/2
                paired.append(dict(model=model,condition=c,difference=d.mean(),mc_se=d.std(ddof=1)/np.sqrt(len(d))))
        np.testing.assert_allclose(old_actual,legacy.pivot(index='condition',columns='seed',values='payoff'),atol=1e-15,rtol=0.)
        for key in ['cql',*BELLMAN]:
            first=lookup.loc[key,'simulation_fourth']
            all_hits=lookup.loc[key,'simulation_all']
            score=old_actual.mean() if key=='cql' else bell[
                bell.model.eq(model)&(bell.policy+'_'+bell.strength).replace('baseline_baseline','baseline').eq(key)].payoff.item()
            final.append(dict(model=model,policy=NAME[key],expected_reward=score,
                              first_counter_count=int(first['count']),first_smash_receptions=int(first.denominator),
                              first_counter_rate=first.rate,all_counter_count=int(all_hits['count']),
                              all_smash_receptions=int(all_hits.denominator),all_counter_rate=all_hits.rate,
                              seeds=int(first.n_seeds)))
        seed=g.groupby('seed')[['first_counter_smash','first_receiving_smash','all_counter_smash','all_receiving_smash']].sum()
        v=dict(model=model,policy='cql61',expected_reward=g.model_win_value.mean(),
               first_counter_count=int(seed.first_counter_smash.sum()),first_smash_receptions=int(seed.first_receiving_smash.sum()),
               first_counter_rate=(seed.first_counter_smash/seed.first_receiving_smash).mean(),
               all_counter_count=int(seed.all_counter_smash.sum()),all_smash_receptions=int(seed.all_receiving_smash.sum()),
               all_counter_rate=(seed.all_counter_smash/seed.all_receiving_smash).mean(),seeds=len(SEEDS))
        final.append(v)
    pair=pd.DataFrame(paired)
    totals=[]
    for m,g in pair.groupby('model'):
        d=g.difference.mean()
        se=np.linalg.norm(g.mc_se)/len(g)
        totals.append(dict(model=m,policy='cql61',comparator='cql53',difference=d,mc_se=se,low=d-1.96*se,high=d+1.96*se))
    return pd.DataFrame(final),pair,pd.DataFrame(totals)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    a=p.parse_args()
    names=['observed_metrics','observed_paired','simulation_comparison','payoff_condition_paired','payoff_paired']
    for name,frame in zip(names,[*observed(a.results),*simulation(a.repo,a.results)],strict=True):
        frame.to_csv(a.results/f'{name}.csv',index=False,lineterminator='\n')


if __name__=='__main__':
    main()
