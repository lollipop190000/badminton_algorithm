"""Nested match CV; resumable independent full-parameter objective searches.

Each outer fold freezes all decisions before reading its test scores.
Partial optimization is reported explicitly rather than called convergence.
"""
import argparse
import fcntl
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from engine import *
from data import digest

SEED=190312
OBJECTIVES={'nll':np.array([1.,0,0]),'crps':np.array([0.,1,0]),'brier':np.array([0.,0,1]),'equal':np.ones(3)/3}
MODEL_NAMES={1:'L',2:'A',3:'C'}
KIND_NAMES={0:'B',1:'C',2:'D'}


def json_safe(x):
    if isinstance(x,dict):return {k:json_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [json_safe(v) for v in x]
    if isinstance(x,np.ndarray):return json_safe(x.tolist())
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return None
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    return x


def prior_kernel(run):
    path=run/'shuttleset_common_prior.npz'
    if path.exists():
        with np.load(path) as f:return f['prior']
    rows=[];meta=[]
    for split in ('train','validation','test'):
        source=ROOT/f'01_data_16zone/results/splits/{split}.csv'
        f=pd.read_csv(source).sort_values(['match_id','set_id','rally_id','stroke_no'])
        meta.append(dict(split=split,rows=len(f),years=sorted(f.year.unique().tolist()),videos=f.video.dropna().unique().tolist(),sha256=digest(source)))
        for _,q in f.groupby(['match_id','set_id','rally_id'],sort=False):
            acts=q.shot_type_standardized.map(dict(zip(SHOTS,range(N)))).fillna(-1).to_numpy(int)
            for j in range(3,len(q)):
                if min(acts[j-3:j+1])<0 or acts[j]>=8:continue
                y=1 if q.hitter.iloc[j]==q.actual_rally_winner.iloc[j] else 0
                terminal=bool(q.terminal.iloc[j])
                z=-1 if terminal or j+1==len(q) else acts[j+1]
                if not terminal and not 0<=z<8:continue
                state=int(acts[j-3]*N*N+acts[j-2]*N+acts[j-1])
                rows.append(dict(group=state*N+acts[j],action=acts[j],event=y if terminal else 2,next_action=z,valid_event=True))
    dd=pd.DataFrame(rows);p=fit_kernel(dd,np.ones(len(dd),bool),10.)
    np.savez_compressed(path,prior=p)
    # The raw release years must be disjoint before using the source prior.
    years=set(y for x in meta for y in x['years'])
    overlap=2025 in years
    dump(run/'dataset_overlap.json',dict(shuttleset=meta,BFMD_year=2025,year_overlap=overlap,prior_allowed=not overlap,limitation='BFMD also trained historical M3 transfer: no independent cost-calibration claim'))
    if overlap:raise ValueError('Dataset overlap requires match-level removal before using prior')
    return p


def folds(d):
    names=np.array(sorted(d.match.unique()));names=names[np.random.default_rng(SEED).permutation(len(names))]
    return [names[i:i+2].tolist() for i in range(0,len(names),2)]


def choose_kernel(d,outer_train,outer_names,prior):
    # Two inner folds, with all outer training matches used once for validation.
    names=np.array(outer_names);half=[names[::2].tolist(),names[1::2].tolist()]
    pairs=[]
    for valnames in half:
        val=d.match.isin(valnames).to_numpy();pairs.append((outer_train&~val,val))
    candidates=[]
    for alpha in (3.,10.,30.,100.):
        for ps in (0.,10.,50.):
            values=[]
            for train,val in pairs:
                base=fit_kernel(d,train,alpha,prior,ps)
                rows=np.flatnonzero(val&d.valid_event.to_numpy()&(d.action.to_numpy()<8)&((d.event.to_numpy()!=2)|(d.next_action.to_numpy()<8)))
                p=base[d.group.to_numpy(int)[rows]]
                m,_,_=metrics(p,d.event.to_numpy(int)[rows],d.next_action.to_numpy(int)[rows])
                values.append(m['stroke_nll'])
            candidates.append(dict(alpha=alpha,prior_strength=ps,inner_stroke_nll=float(np.mean(values))))
    choice=min(candidates,key=lambda x:x['inner_stroke_nll'])
    return choice,pairs,candidates


def objective_value(ms,baselines,w):
    if ms is None:return 1e8
    vals=[]
    for m,b in zip(ms,baselines):
        if m is None:return 1e8
        terms=[]
        for key,weight in zip(('stroke_nll','crps','winner_brier'),w):
            if weight==0:continue
            v=m.get(key)
            if v is None or not np.isfinite(v):return 1e8
            terms.append(weight*v/b[key])
        vals.append(sum(terms))
    return float(np.mean(vals))


def fit_model(contexts,model,kind,folder,args,seed):
    folder.mkdir(parents=True,exist_ok=True)
    ledger=folder/'candidates.jsonl';cache={}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            r=json.loads(line);cache[(tuple(r['theta']),r['mc'])]=r
    scales=np.exp(np.mean([np.log(c.scales) for c in contexts],axis=0));n=5 if model==1 else 3
    frozen=json.loads((ROOT/'18_critical_power_capacity/results/stage2-20261203/FROZEN.json').read_text())
    old=frozen['models'][{1:'M-Logistic',2:'M-Additional',3:'M-Calibrated'}[model]]
    starts=[c.starts[np.linspace(0,len(c.starts)-1,min(args.search_starts,len(c.starts)),dtype=int)] for c in contexts]
    baselines=[c.evaluate(np.r_[c.scales,[0,0]],0,args.search_mc,seed,starts=s) for c,s in zip(contexts,starts)]
    dump(folder/'search_design.json',dict(scales=scales,seed=seed,search_mc=args.search_mc,search_start_rows=[s.tolist() for s in starts],baseline=baselines,train_matches=[sorted(c.d.loc[c.train,'match'].unique()) for c in contexts],evaluation_matches=[sorted(c.d.loc[c.evalmask,'match'].unique()) for c in contexts],donor_k=args.donors,source='original PR33 scalar() plus annotation-causal inputs'))
    def evaluate(theta,mc,source):
        theta=list(map(float,theta));key=(tuple(theta),mc)
        if key in cache:return cache[key]
        before=time.time();ms=[];error=None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                for c,s in zip(contexts,starts):ms.append(c.evaluate(theta,model,mc,seed,starts=s))
        except (ValueError,FloatingPointError,OverflowError) as e:ms=None;error=str(e)
        rec=json_safe(dict(theta=theta,mc=mc,metrics=ms,error=error,source=source,seconds=time.time()-before))
        with ledger.open('a') as f:f.write(json.dumps(rec,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        cache[key]=rec;return rec
    selections={};optimizers=[]
    def unpack(x):return np.r_[scales*np.exp(x[:3]),x[3:]]
    def pack(t):return np.r_[np.log(np.asarray(t[:3])/scales),t[3:]]
    bounds=[(-6.907755,9.210341)]*3+([(0.,30.)]*2 if model==1 else [])
    for oi,(name,w) in enumerate(OBJECTIVES.items()):
        done=folder/(name+'_selected.json')
        if done.exists():selections[name]=json.loads(done.read_text());continue
        mc=0 if name=='nll' else args.search_mc
        def fun(x):return objective_value(evaluate(unpack(x),mc,name)['metrics'],baselines,w)
        # Explicit null limit, distinct physical limits, and prior warm start.
        warm=[np.r_[scales,[0,0] if model==1 else []],np.array(old)]
        for factors in ([1e6,1,1],[1,1e6,1],[1,1,1e6],[1e6,1e6,1e6]):warm.append(np.r_[scales*factors,[0,0] if model==1 else []])
        for t in warm:evaluate(t,mc,'limit_or_PR33_warm')
        rng=np.random.default_rng(seed+100*oi)
        for restart in range(args.restarts):
            population=np.column_stack([rng.uniform(lo,hi,max(5,args.popsize*n)) for lo,hi in bounds])
            population[0]=np.clip(pack(old),np.array(bounds)[:,0],np.array(bounds)[:,1])
            if selections:population[1]=np.clip(pack(next(iter(selections.values()))['theta']),np.array(bounds)[:,0],np.array(bounds)[:,1])
            res=differential_evolution(fun,bounds,init=population,seed=seed+oi*100+restart,maxiter=args.maxiter,popsize=args.popsize,polish=False,tol=2e-4,atol=1e-7,updating='immediate')
            optimizers.append(dict(objective=name,restart=restart,success=bool(res.success),message=str(res.message),iterations=int(res.nit),nfev=int(res.nfev),value=float(res.fun)))
            print(folder.name,name,restart,res.fun,res.nit,flush=True)
        pool=[v for (_,m),v in cache.items() if m==mc and v['metrics'] is not None]
        best=min(pool,key=lambda x:objective_value(x['metrics'],baselines,w))
        x0=pack(best['theta'])
        if np.all(x0>=np.array(bounds)[:,0]) and np.all(x0<=np.array(bounds)[:,1]):
            local=minimize(fun,x0,method='Powell',bounds=bounds,options={'maxiter':8,'maxfev':args.local_evals,'xtol':1e-3,'ftol':1e-5})
            optimizers.append(dict(objective=name,method='local_Powell',success=bool(local.success),message=str(local.message),nfev=int(local.nfev),value=float(local.fun)))
        pool=[v for (_,m),v in cache.items() if m==mc and v['metrics'] is not None]
        best=min(pool,key=lambda x:objective_value(x['metrics'],baselines,w))
        x=pack(best['theta']);near=((x[:3]-np.array(bounds)[:3,0]<.2)|(np.array(bounds)[:3,1]-x[:3]<.2)).any()
        # Expand only if a finite optimum sits at a searched physical boundary.
        if near and (x[:3]<=np.array(bounds)[:3,1]).all() and (x[:3]>=np.array(bounds)[:3,0]).all():
            expanded=[(lo-2,hi+2) if j<3 else (lo,hi) for j,(lo,hi) in enumerate(bounds)]
            res=differential_evolution(fun,expanded,x0=x,seed=seed+oi+900,maxiter=12,popsize=args.popsize,polish=False,tol=2e-4)
            optimizers.append(dict(objective=name,method='expanded_bound_DE',success=bool(res.success),message=str(res.message),nfev=int(res.nfev),value=float(res.fun)))
            pool=[v for (_,m),v in cache.items() if m==mc and v['metrics'] is not None];best=min(pool,key=lambda x:objective_value(x['metrics'],baselines,w))
        chosen=dict(theta=best['theta'],inner_objective=objective_value(best['metrics'],baselines,w),inner_metrics=best['metrics'],objective=name,mc=mc,selection='minimum mean inner-fold normalized objective; no outer test selection',candidate_count=len(pool),optimization_status='finite budget; global convergence unproven',optimizers=[x for x in optimizers if x['objective']==name])
        dump(done,json_safe(chosen));selections[name]=chosen
    return selections


def save_evaluation(ex,theta,model,path,mc,seeds,objective):
    path.mkdir(parents=True,exist_ok=True)
    if (path/'DONE.json').exists():return
    metrics_rows=[];stroke=None;rallies=[]
    for seed in seeds:
        t=time.time();m,ss,rr,p,lens,wins,hist=ex.evaluate(theta,model,mc,seed,details=True)
        metrics_rows.append(dict(seed=seed,objective=objective,n_strokes=len(ex.rows),n_rallies=len(ex.starts),mc=mc,**m,seconds=time.time()-t))
        if stroke is None:
            stroke=ex.d.iloc[ex.rows][['match','rally_id','stroke_no','group','hitter','event','next_action','complete_rally']].copy()
            for k,v in ss.items():stroke[k]=v
            for z in range(N+2):stroke[f'p{z}']=p[:,z]
            stroke.to_parquet(path/'stroke.parquet',index=False,compression='zstd')
            ep,sp,unmet=hist
            hh=ex.d[['match','rally_id','stroke_no','hitter','observed_pair','terminal']].copy()
            for player in (0,1):
                hh[f'E{player}']=ep[:,player];hh[f'S{player}']=sp[:,player];hh[f'Smax{player}']=theta[1]*ep[:,player]/theta[0];hh[f'unmet{player}']=unmet[:,player];hh[f'cost{player}']=ex.cost[:,player]
            hh['imputed']=ex.imputed;hh.to_parquet(path/'history.parquet',index=False,compression='zstd')
        r=ex.d.iloc[ex.starts][['match','rally_id','winner','n_hits']].copy();r['seed']=seed
        for k,v in rr.items():r[k]=v
        rallies.append(r)
        np.savez_compressed(path/f'ensemble_{seed}.npz',length=lens,winner=wins,start_rows=ex.starts)
    pd.concat(rallies,ignore_index=True).to_parquet(path/'rally.parquet',index=False,compression='zstd')
    pd.DataFrame(metrics_rows).to_csv(path/'metrics.csv',index=False)
    dump(path/'DONE.json',dict(theta=list(theta),model=model,kind=ex.kind,mc=mc,seeds=seeds,probability_sha256=digest(path/'stroke.parquet'),rally_sha256=digest(path/'rally.parquet')))


def training_feasibility_guard(ex,model,selections,search_folder):
    """Filter exclusively by refit TRAINING probability constraints.

    Inner-admissible Calibrated parameters can become inadmissible after
    rebuilding donors/calibration on all outer training matches. No held-out
    outcomes or scores are consulted when selecting the next inner-ranked fit.
    """
    if model!=3:return selections
    design=json.loads((search_folder/'search_design.json').read_text());baselines=design['baseline']
    records=[json.loads(s) for s in (search_folder/'candidates.jsonl').read_text().splitlines()]
    output={}
    for obj,old in selections.items():
        try:ex.fit(old['theta'],model);output[obj]=old;continue
        except ValueError as exc:reason=str(exc)
        pool=[r for r in records if r['mc']==old['mc'] and r['metrics'] is not None]
        pool.sort(key=lambda r:objective_value(r['metrics'],baselines,OBJECTIVES[obj]))
        invalid=0;chosen=None
        for record in pool:
            try:ex.fit(record['theta'],model);chosen=record;break
            except ValueError:invalid+=1
        if chosen is None:raise ValueError('No outer-training admissible Calibrated candidate')
        rec=dict(old);rec.update(theta=chosen['theta'],inner_metrics=chosen['metrics'],inner_objective=objective_value(chosen['metrics'],baselines,OBJECTIVES[obj]),selection='minimum inner objective among candidates admissible after calibration on all outer TRAINING matches',training_feasibility_guard=dict(unfiltered_inner_theta=old['theta'],reason=reason,rejected_inner_ranked_candidates=invalid,test_outcomes_consulted=False))
        output[obj]=rec
    return output


def run_fold(args):
    run=args.run;run.mkdir(parents=True,exist_ok=True)
    d,fc,off=load(run);outer=folds(d);fold=args.fold;folder=run/f'fold{fold}'
    folder.mkdir(exist_ok=True)
    lock=(folder/'active.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('This fold is already running')
    prior=prior_kernel(run);test=d.match.isin(outer[fold]).to_numpy();tr=~test
    choice,pairs,grid=choose_kernel(d,tr,sorted(d.loc[tr,'match'].unique()),prior)
    dump(folder/'baseline_selection.json',dict(choice=choice,grid=grid,test_matches=outer[fold],outer_fold=fold,inner_folds=[dict(train=sorted(d.loc[a,'match'].unique()),validation=sorted(d.loc[b,'match'].unique())) for a,b in pairs]))
    frozen_path=folder/'FROZEN.json'
    frozen=json.loads(frozen_path.read_text()) if frozen_path.exists() else dict(outer_test_matches=outer[fold],baseline=choice,models={},protocol=dict(maxiter=args.maxiter,restarts=args.restarts,popsize=args.popsize,local_evals=args.local_evals,search_mc=args.search_mc,search_starts=args.search_starts,donors=args.donors),scope='imputation-dependent full-cohort analysis; 13 complete rallies analyzed separately')
    for kind in args.kinds:
        contexts=[Context(d,fc,off,a,b,kind,args.donors,choice['alpha'],prior,choice['prior_strength']) for a,b in pairs]
        for model in (1,2,3):
            name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model]
            selection=fit_model(contexts,model,kind,folder/name,args,SEED+fold*1000+kind*100+model)
            frozen['models'][name]=selection;dump(frozen_path,frozen)
    # All requested model decisions are now frozen before any test metrics.
    if len(frozen['models'])<len(args.kinds)*3:raise ValueError('Incomplete freeze')
    # Rebuilding the TRAIN donor/calibration law can change its feasible set.
    for kind in args.kinds:
        check_ex=Context(d,fc,off,tr,test,kind,args.donors,choice['alpha'],prior,choice['prior_strength'])
        name=KIND_NAMES[kind]+'-C'
        frozen['models'][name]=training_feasibility_guard(check_ex,3,frozen['models'][name],folder/name)
    frozen['scope']='imputation-dependent full-cohort analysis; 13 complete rallies analyzed separately'
    dump(frozen_path,frozen)
    for kind in args.kinds:
        ex=Context(d,fc,off,tr,test,kind,args.donors,choice['alpha'],prior,choice['prior_strength'])
        dump(folder/f'input_{KIND_NAMES[kind]}.json',dict(train_matches=sorted(d.loc[tr,'match'].unique()),test_matches=outer[fold],transfer=ex.transfer_model,scales=ex.scales,imputed_intervals=int(ex.imputed.sum()),donor_levels={str(k):int(v) for k,v in zip(*np.unique(ex.level,return_counts=True))}))
        pd.DataFrame(dict(row=np.arange(len(d)),imputed=ex.imputed,donor_source=ex.donor_source,cost0=ex.cost[:,0],cost1=ex.cost[:,1])).to_parquet(folder/f'cost_{KIND_NAMES[kind]}.parquet',index=False)
        for model in (1,2,3):
            name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model]
            for obj,selection in frozen['models'][name].items():
                mc=args.final_mc if obj=='equal' else args.other_mc
                seeds=[SEED+901,SEED+1901,SEED+2901] if obj=='equal' else [SEED+901]
                save_evaluation(ex,selection['theta'],model,folder/'evaluation'/name/obj,mc,seeds,obj)
        if kind==args.kinds[0]:save_evaluation(ex,np.r_[ex.scales,[0,0]],0,folder/'evaluation'/'Natural'/'equal',args.final_mc,[SEED+901,SEED+1901,SEED+2901],'equal')
    dump(folder/'DONE.json',dict(fold=fold,models=list(frozen['models']),test_matches=outer[fold],frozen_sha256=digest(frozen_path)))
    print('fold finished',fold,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--fold',type=int,required=True)
    ap.add_argument('--maxiter',type=int,default=24);ap.add_argument('--restarts',type=int,default=2);ap.add_argument('--popsize',type=int,default=6);ap.add_argument('--local-evals',type=int,default=120)
    ap.add_argument('--search-mc',type=int,default=64);ap.add_argument('--search-starts',type=int,default=128);ap.add_argument('--final-mc',type=int,default=2048);ap.add_argument('--other-mc',type=int,default=256);ap.add_argument('--donors',type=int,default=4);ap.add_argument('--kinds',type=int,nargs='+',default=[0,1,2]);a=ap.parse_args()
    run_fold(a)


if __name__=='__main__':main()
