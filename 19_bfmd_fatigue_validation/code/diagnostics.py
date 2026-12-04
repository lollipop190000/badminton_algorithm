"""Actual-state audits, identifiability, parameter recovery and cost controls."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import differential_evolution, minimize
from fit import *


@njit(cache=True)
def replay_precision(new,h,terminal,cost,dt,fc,off,theta,kind,steps):
    n=len(h);E0,S0,Pc=theta[:3];E=np.full(2,E0);S=np.full(2,S0);ep=np.zeros((n,2));sp=np.zeros((n,2))
    for i in range(n):
        if new[i]:E[:]=E0;S[:]=S0
        ep[i]=E;sp[i]=S
        if terminal[i]:continue
        for p in (0,1):
            if kind==2:
                lo,hi=off[i:i+2];t=dt[i]/(hi-lo)
                for j in range(lo,hi):E[p],S[p]=update(E[p],S[p],fc[j,p],t,E0,S0,Pc,steps)
            else:E[p],S[p]=update(E[p],S[p],cost[i,p],dt[i],E0,S0,Pc,steps)
    return ep,sp


@njit(cache=True)
def physical_latent(base,ep,sp,h,theta,kind,donors,cost,dt,fc,foff,flat,voff,canonical):
    out=base[:,2:].copy();k=donors.shape[-1]
    for g in range(G):
        if canonical[g]<g:out[g]=out[canonical[g]];continue
        for z in range(N):
            if base[g,z+2]==0:continue
            total=0.
            for j in range(voff[g],voff[g+1]):
                row=flat[j];r=1-h[row]
                for kk in range(k):total+=okdonor(g,z,kk,ep[row,r],sp[row,r],theta,kind,donors,cost,dt,h,fc,foff,True)
            mean=total/((voff[g+1]-voff[g])*k)
            if mean<=0:return out,False
            out[g,z]=base[g,z+2]/mean
        if out[g].sum()>1-base[g,0]+1e-12:return out,False
    return out,True


def context_for(run,fold,kind,model=1):
    d,fc,off=load(run);fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());test=d.match.isin(folds(d)[fold]).to_numpy();ch=fr['baseline']
    ex=Context(d,fc,off,~test,test,kind,4,ch['alpha'],prior_kernel(run),ch['prior_strength'])
    name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model];theta=np.array(fr['models'][name]['equal']['theta'])
    return ex,theta,name


def state_audit(run):
    folder=run/'diagnostics';folder.mkdir(exist_ok=True)
    rows=[];jac=[];precision=[];physical=[]
    for fold in range(6):
        for kind in (0,1,2):
            ex,_,_=context_for(run,fold,kind)
            fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text())
            for model in (1,2,3):
                name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model];theta=np.array(fr['models'][name]['equal']['theta']);theta,ep,sp,la,lb,latent,unmet=ex.fit(theta,model)
                ix=ex.rows;h=ex.h[ix];E=ep[ix]/theta[0];S=sp[ix]/theta[1];cap=theta[1]*E;ratio=np.divide(sp[ix],cap,out=np.zeros_like(cap),where=cap>1e-12)
                cont=ex.evalmask&~ex.terminal;power=ex.cost[cont,:2]/ex.dt[cont,None];dem=np.maximum(ex.cost[cont,:2]-theta[2]*ex.dt[cont,None],0)
                p=predict(ix,ex.groups,ex.h,ep,sp,theta,model,kind,ex.base,la,lb,latent,ex.donors,ex.cost,ex.dt,ex.frames,ex.off)
                delta=p-ex.base[ex.groups[ix]]
                rec=dict(fold=fold,model=name,n=len(ix),S_zero=float((sp[ix]<=1e-10).mean()),S_cap=float(np.isclose(sp[ix],cap,rtol=1e-5,atol=1e-9).mean()),E_near0=float((E<=1e-6).mean()),E_near1=float((E>=1-1e-6).mean()),P_above_CP=float((power>theta[2]).mean()),D_zero=float((dem<=1e-12).mean()),successful_motion_infeasible=float(unmet[cont].mean()),observed_success_infeasible=float(unmet[cont&ex.d.observed_pair.to_numpy()].mean()),mean_abs_WLQ_change=float(abs(delta).mean()),max_WLQ_change=float(abs(delta).max()),hitter_receiver_fatigue_corr=float(np.corrcoef(1-S[np.arange(len(ix)),h],1-S[np.arange(len(ix)),1-h])[0,1]),imputed_history_fraction=float(ex.imputed[cont].mean()),min_probability=float(p.min()),probability_sum_error=float(abs(p.sum(1)-1).max()))
                rows.append(rec)
                # Finite-difference Jacobian in log physical coordinates; betas linear.
                deriv=[];center=np.r_[np.log(theta[:3]),theta[3:]]
                def pred(x):
                    tt=np.r_[np.exp(x[:3]),x[3:]]
                    try:return ex.evaluate(tt,model,details=True)[3]
                    except ValueError:return None
                for j in range(len(center)):
                    dx=1e-3;lo=center.copy();hi=center.copy();lo[j]-=dx;hi[j]+=dx
                    if j>=3 and lo[j]<0:lo[j]=0
                    a=pred(lo);b=pred(hi)
                    if a is None or b is None:deriv.append(np.full(p.size,np.nan))
                    else:deriv.append(((b-a)/(hi[j]-lo[j])).ravel())
                jmat=np.column_stack(deriv)
                if np.isfinite(jmat).all():
                    sv=np.linalg.svd(jmat,compute_uv=False);condition=float(sv[0]/sv[-1]) if sv[-1]>0 else None
                    for j,s in enumerate(sv):jac.append(dict(fold=fold,model=name,index=j,singular_value=s,condition=condition,rank=int((sv>sv[0]*1e-8).sum())))
                else:jac.append(dict(fold=fold,model=name,status='boundary feasibility invalidates finite difference'))
                if fold==0:
                    e2,s2=replay_precision(ex.new,ex.h,ex.terminal,ex.cost,ex.dt,ex.frames,ex.off,theta,kind,8 if kind==2 else 64)
                    aa,bb=la,lb
                    if model==1:aa,bb=calibration(ex.base,ex.h,s2,theta,ex.flat,ex.voff,ex.canonical)
                    p2=predict(ix,ex.groups,ex.h,e2,s2,theta,model,kind,ex.base,aa,bb,latent,ex.donors,ex.cost,ex.dt,ex.frames,ex.off)
                    precision.append(dict(model=name,E_normalized_max=float(abs(ep-e2).max()/theta[0]),S_normalized_max=float(abs(sp-s2).max()/theta[1]),probability_max=float(abs(p-p2).max()),method='frame 1->8 substeps' if kind==2 else 'interval 8->64 substeps'))
                if kind<2 and model>=2:
                    pp=latent
                    valid=True
                    if model==3:pp,valid=physical_latent(ex.base,ep,sp,ex.h,theta,kind,ex.donors,ex.cost,ex.dt,ex.frames,ex.off,ex.flat,ex.voff,ex.canonical)
                    if valid:
                        p2=predict(ix,ex.groups,ex.h,ep,sp,theta,model,kind,ex.base,la,lb,pp,ex.donors,ex.cost,ex.dt,ex.frames,ex.off,True)
                        m,_,_=metrics(p2,ex.d.event.to_numpy(int)[ix],ex.d.next_action.to_numpy(int)[ix]);physical.append(dict(fold=fold,model=name,valid=True,max_probability_change=float(abs(p-p2).max()),**m))
                    else:physical.append(dict(fold=fold,model=name,valid=False,reason='full-path feasibility violates Calibrated latent probability constraint'))
                # Fixed PR33 transfer parameters, re-calibrating only mandated train WLQ offsets.
                old=json.loads((ROOT/'18_critical_power_capacity/results/stage2-20261203/FROZEN.json').read_text())['models'][{1:'M-Logistic',2:'M-Additional',3:'M-Calibrated'}[model]]
                try:
                    m=ex.evaluate(old,model);physical.append(dict(fold=fold,model=name,experiment='fixed_PR33_parameters',**m))
                except ValueError as exc:physical.append(dict(fold=fold,model=name,experiment='fixed_PR33_parameters',valid=False,reason=str(exc)))
                print('state audit',fold,name,flush=True)
    pd.DataFrame(rows).to_csv(folder/'state_degeneracy.csv',index=False);pd.DataFrame(jac).to_csv(folder/'jacobian.csv',index=False);pd.DataFrame(precision).to_csv(folder/'integration_precision.csv',index=False);pd.DataFrame(physical).to_csv(folder/'physical_and_transfer.csv',index=False)
    # All near-optimal sets, rather than an arbitrary single parameter estimate.
    near=[]
    for path in run.glob('fold*/*/candidates.jsonl'):
        design=json.loads((path.parent/'search_design.json').read_text());base=design['baseline'];pool=[json.loads(s) for s in path.read_text().splitlines()]
        for obj,w in OBJECTIVES.items():
            selected=json.loads((path.parent/(obj+'_selected.json')).read_text());mc=selected['mc'];rr=[r for r in pool if r['mc']==mc and r['metrics'] is not None]
            good=[r for r in rr if objective_value(r['metrics'],base,w)<=selected['inner_objective']+.001]
            if not good:continue
            ts=np.array([r['theta'] for r in good])
            for p in range(ts.shape[1]):near.append(dict(fold=path.parent.parent.name,model=path.parent.name,objective=obj,parameter=p,low=ts[:,p].min(),high=ts[:,p].max(),n_near_optimal=len(good)))
    pd.DataFrame(near).to_csv(folder/'near_optimal_ranges.csv',index=False)


def profile(run):
    folder=run/'diagnostics';folder.mkdir(exist_ok=True)
    path=folder/'profile.csv'
    if path.exists():return
    ex,theta,name=context_for(run,0,1,1)
    # Profile uses outer-training rows only, not outer held-out responses.
    ex.rows=np.flatnonzero(ex.train & ex.d.valid_event.to_numpy() & (ex.d.action.to_numpy()<8)&((ex.d.event.to_numpy()!=2)|(ex.d.next_action.to_numpy()<8)))
    center=np.r_[np.log(theta[:3]),theta[3:]];records=[]
    def loss(x):
        try:return ex.evaluate(np.r_[np.exp(x[:3]),x[3:]],1)['stroke_nll']
        except ValueError:return 1e8
    for axis in range(3):
        for shift in np.linspace(-4,4,9):
            fixed=center[axis]+shift;free=[j for j in range(5) if j!=axis]
            bounds=[(center[j]-6,center[j]+6) if j<3 else (0,30) for j in free]
            def fun(v):
                x=center.copy();x[axis]=fixed;x[free]=v;return loss(x)
            fit=minimize(fun,center[free],method='Powell',bounds=bounds,options={'maxfev':100,'xtol':1e-3,'ftol':1e-7})
            records.append(dict(model=name,axis=axis,fixed=float(np.exp(fixed)),log_shift=shift,nll=float(fit.fun),optimizer_success=bool(fit.success),message=str(fit.message),other_coordinates=json.dumps(fit.x.tolist())))
    pd.DataFrame(records).to_csv(path,index=False)


@njit(cache=True)
def generate_paths(starts,groups,h,ep,sp,theta,model,kind,base,la,lb,latent,donors,cost,dt,fc,off,seed,maxsteps=256):
    n=len(starts);gg=np.full((n,maxsteps),-1,np.int32);hh=np.full((n,maxsteps),-1,np.int8);yy=np.full((n,maxsteps),-1,np.int8);zz=np.full((n,maxsteps),-1,np.int8);don=np.full((n,maxsteps),-1,np.int32);prob=np.zeros((n,maxsteps,N+2));e_true=np.zeros((n,maxsteps,2));s_true=np.zeros_like(e_true)
    for rep in range(n):
        row=starts[rep];g=groups[row];hit=h[row];E=ep[row].copy();S=sp[row].copy()
        for t in range(maxsteps):
            p=prob_one(g,hit,E,S,theta,model,kind,base,la,lb,latent,donors,cost,dt,h,fc,off)
            gg[rep,t]=g;hh[rep,t]=hit;prob[rep,t]=p;e_true[rep,t]=E;s_true[rep,t]=S
            u=randu(seed,rep,0,t,1);total=0.;out=0
            for j in range(N+2):
                total+=p[j]
                if u<total:out=j;break
            if out<2:yy[rep,t]=out;break
            z=out-2;yy[rep,t]=2;zz[rep,t]=z
            ok=np.empty(donors.shape[-1],np.int32);count=0
            for k in range(donors.shape[-1]):
                if model<2 or okdonor(g,z,k,E[1-hit],S[1-hit],theta,kind,donors,cost,dt,h,fc,off):ok[count]=k;count+=1
            if not count:break
            ix=donors[g,z,ok[int(randu(seed,rep,0,t,2)*count)]];don[rep,t]=ix
            for role in (0,1):
                dst=hit if role==0 else 1-hit;src=h[ix] if role==0 else 1-h[ix]
                if kind==2:
                    lo,hi=off[ix:ix+2];step=dt[ix]/(hi-lo)
                    for f in range(lo,hi):E[dst],S[dst]=update(E[dst],S[dst],fc[f,src],step,theta[0],theta[1],theta[2],1)
                else:E[dst],S[dst]=update(E[dst],S[dst],cost[ix,src],dt[ix],theta[0],theta[1],theta[2])
            g=(g%(N**3))*N+z;hit=1-hit
    return gg,hh,yy,zz,don,prob,e_true,s_true


@njit(cache=True)
def path_likelihood(starts,gg,hh,yy,zz,don,ep,sp,theta,model,kind,base,la,lb,latent,donors,cost,dt,h,fc,off):
    total=0.;count=0;prob=np.zeros((gg.shape[0],gg.shape[1],N+2));ee=np.zeros((gg.shape[0],gg.shape[1],2));ss=np.zeros_like(ee)
    for rep in range(len(starts)):
        E=ep[starts[rep]].copy();S=sp[starts[rep]].copy()
        for t in range(gg.shape[1]):
            if yy[rep,t]<0:break
            g=gg[rep,t];hit=hh[rep,t]
            p=prob_one(g,hit,E,S,theta,model,kind,base,la,lb,latent,donors,cost,dt,h,fc,off);prob[rep,t]=p;ee[rep,t]=E;ss[rep,t]=S
            y=yy[rep,t];pr=p[y] if y<2 else p[zz[rep,t]+2]
            if pr<=0:return 1e8,prob,ee,ss
            total-=np.log(pr);count+=1
            if y<2:break
            ix=don[rep,t]
            for role in (0,1):
                dst=hit if role==0 else 1-hit;src=h[ix] if role==0 else 1-h[ix]
                if kind==2:
                    lo,hi=off[ix:ix+2];step=dt[ix]/(hi-lo)
                    for f in range(lo,hi):E[dst],S[dst]=update(E[dst],S[dst],fc[f,src],step,theta[0],theta[1],theta[2],1)
                else:E[dst],S[dst]=update(E[dst],S[dst],cost[ix,src],dt[ix],theta[0],theta[1],theta[2])
    return total/count,prob,ee,ss


def synthetic(run,kinds=(0,1,2)):
    folder=run/'synthetic';folder.mkdir(exist_ok=True);results=[]
    for kind in kinds:
        ex,_,_=context_for(run,0,kind,1)
        train_starts=np.array([q.index[3] for _,q in ex.d[ex.train].groupby('rally_id',sort=False) if len(q)>=4 and ex.groups[q.index[3]]>=0 and ex.d.action.iloc[q.index[3]]<8],np.int32)
        for regime in ('active','near_null'):
            for seed in (SEED+11,SEED+29):
                path=folder/f'{KIND_NAMES[kind]}_{regime}_{seed}.json'
                if path.exists():results.append(json.loads(path.read_text()));continue
                theta=np.r_[ex.scales*np.array([2.,2.,.5] if regime=='active' else [1e4,1e4,1e4]),[4.,4.]]
                tt,ep,sp,la,lb,lat,_=ex.fit(theta,1);rng=np.random.default_rng(seed);starts=rng.choice(train_starts,400,replace=True)
                generated=generate_paths(starts,ex.groups,ex.h,ep,sp,tt,1,kind,ex.base,la,lb,lat,ex.donors,ex.cost,ex.dt,ex.frames,ex.off,seed)
                gg,hh,yy,zz,don,ptrue,etrue,strue=generated
                if not np.all(np.any((yy==0)|(yy==1),axis=1)):raise ValueError('Censored synthetic paths')
                np.savez_compressed(path.with_suffix('.npz'),starts=starts,g=gg,h=hh,y=yy,z=zz,donor=don,prob=ptrue,E=etrue,S=strue)
                ledger=path.with_suffix('.jsonl');cache={}
                if ledger.exists():
                    for line in ledger.read_text().splitlines():
                        old=json.loads(line);cache[tuple(old['theta'])]=old['nll']
                def evaluate(x,details=False):
                    pars=np.r_[ex.scales*np.exp(x[:3]),x[3:]]
                    key=tuple(pars)
                    if key in cache and not details:return cache[key]
                    t,e,s,a,b,l,_=ex.fit(pars,1)
                    result=path_likelihood(starts,gg,hh,yy,zz,don,e,s,t,1,kind,ex.base,a,b,l,ex.donors,ex.cost,ex.dt,ex.h,ex.frames,ex.off)
                    loss=float(result[0]);cache[key]=loss
                    if not details:
                        with ledger.open('a') as f:f.write(json.dumps(dict(theta=pars.tolist(),nll=loss))+'\n')
                    return (pars,result) if details else loss
                optim=[]
                for restart in range(2):
                    fit=differential_evolution(evaluate,[(-6.9,9.21)]*3+[(0,20)]*2,seed=seed+restart,maxiter=30,popsize=6,polish=False,tol=1e-4)
                    optim.append(dict(success=bool(fit.success),message=str(fit.message),nfev=int(fit.nfev)))
                best=min(cache,key=cache.get);x=np.r_[np.log(np.array(best[:3])/ex.scales),best[3:]];est,(loss,pest,eest,sest)=evaluate(x,True)
                mask=yy>=0
                rec=dict(cost=KIND_NAMES[kind],regime=regime,seed=seed,n_rallies=len(starts),n_strokes=int(mask.sum()),true_theta=theta.tolist(),estimated_theta=est.tolist(),relative_parameter_error=(abs(est-theta)/theta).tolist(),E_normalized_rmse=float(np.sqrt(np.mean((eest[mask]/est[0]-etrue[mask]/theta[0])**2))),S_normalized_rmse=float(np.sqrt(np.mean((sest[mask]/est[1]-strue[mask]/theta[1])**2))),probability_rmse=float(np.sqrt(np.mean((pest[mask]-ptrue[mask])**2))),nll=loss,optimizers=optim,calibration_law='same original train-visit calibration law for generation and recovery; not refitted on synthetic visits')
                dump(path,rec);results.append(rec);print('synthetic',kind,regime,seed,flush=True)
    pd.DataFrame([{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in x.items()} for x in results]).to_csv(folder/'summary.csv',index=False)


def controls(run,fold):
    folder=run/'controls'/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'DONE.json').exists():return
    d,fc,off=load(run);test=d.match.isin(folds(d)[fold]).to_numpy();train=~test;prior=prior_kernel(run);fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());ch=fr['baseline'];names=sorted(d.loc[train,'match'].unique())
    theta0=np.array(fr['models']['C-L']['equal']['theta']);selected={};rows=[]
    for control in ('representative','constant_cost','constant_power','conditional_donor','B_refit'):
        contexts=[]
        for va_names in (names[::2],names[1::2]):
            va=d.match.isin(va_names).to_numpy();contexts.append(Context(d,fc,off,train&~va,va,3 if control=='B_refit' else 1,4,ch['alpha'],prior,ch['prior_strength'],None if control=='B_refit' else control))
        scales=np.exp(np.mean([np.log(ex.scales) for ex in contexts],axis=0));ledger=folder/(control+'_candidates.jsonl');cache={}
        if ledger.exists():
            for line in ledger.read_text().splitlines():
                r=json.loads(line);cache[tuple(r['theta'])]=r['objective']
        def fun(x):
            theta=np.r_[scales*np.exp(x[:3]),x[3:]];key=tuple(theta)
            if key in cache:return cache[key]
            vals=[ex.evaluate(theta,1)['stroke_nll'] for ex in contexts];v=float(np.mean(vals));cache[key]=v
            with ledger.open('a') as f:f.write(json.dumps(dict(theta=theta.tolist(),objective=v))+'\n')
            return v
        for restart in range(2):fit=differential_evolution(fun,[(-6.9,9.21)]*3+[(0,30)]*2,seed=SEED+fold*10+restart,maxiter=24,popsize=6,polish=False,tol=1e-4)
        best=min(cache,key=cache.get);selected[control]=dict(theta=list(best),inner_nll=cache[best],n_candidates=len(cache));dump(folder/'FROZEN.json',selected)
        ex=Context(d,fc,off,train,test,3 if control=='B_refit' else 1,4,ch['alpha'],prior,ch['prior_strength'],None if control=='B_refit' else control)
        # Separate fixed-physics/beta-only diagnostic from all-parameter refit.
        def beta_loss(b):return np.mean([c.evaluate(np.r_[theta0[:3],b],1)['stroke_nll'] for c in contexts])
        beta=minimize(beta_loss,theta0[3:],method='L-BFGS-B',bounds=[(0,30)]*2)
        for label,theta in [('all_parameter_nll',np.array(best)),('fixed_physics_beta_refit',np.r_[theta0[:3],beta.x])]:
            save_evaluation(ex,theta,1,folder/control/label,512,[SEED+901],label)
        dump(folder/(control+'_transfer.json'),dict(transfer=ex.transfer_model,objective='NLL-only control; full physical and Logistic parameters independent',selection=selected[control]))
        print('control',fold,control,flush=True)
    dump(folder/'DONE.json',dict(fold=fold,controls=list(selected)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--stage',choices=['states','profile','synthetic','controls','all'],default='all');ap.add_argument('--fold',type=int);ap.add_argument('--kinds',type=int,nargs='+',default=[0,1,2]);a=ap.parse_args()
    if a.stage in ('states','all'):state_audit(a.run)
    if a.stage in ('profile','all'):profile(a.run)
    if a.stage in ('synthetic','all'):synthetic(a.run,a.kinds)
    if a.stage in ('controls','all'):
        for fold in (range(6) if a.fold is None else [a.fold]):controls(a.run,fold)


if __name__=='__main__':main()
