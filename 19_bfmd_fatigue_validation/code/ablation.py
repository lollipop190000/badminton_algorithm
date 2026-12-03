"""NLL diagnostic ablations with separate fixed-scale and full refits.

These deliberately altered dynamics are not substituted into the main model.
No-CP retains simultaneous recovery R(1-S/M)-P; it is NOT Pc=0.
Free-rally CRPS/Brier optimization belongs to the unchanged nine main models.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import differential_evolution, minimize
from fit import *

VARIANTS={0:'full',1:'long_only',2:'short_only',3:'no_recovery',4:'no_CP_simultaneous_recovery',5:'simple_cumulative',6:'recent_power'}


@njit(cache=True)
def variant_replay(new,h,terminal,cost,dt,theta,mode):
    E0,S0,Pc=theta[:3];E=np.full(2,E0);S=np.full(2,S0);C=np.zeros(2);recent=np.zeros(2);ep=np.zeros((len(h),2));sp=np.zeros_like(ep)
    for i in range(len(h)):
        if new[i]:E[:]=E0;S[:]=S0;C[:]=0;recent[:]=0
        ep[i]=E;sp[i]=S
        if terminal[i]:continue
        for p in (0,1):
            c=cost[i,p];t=dt[i];power=c/t;C[p]+=c
            if mode==0:E[p],S[p]=update(E[p],S[p],c,t,E0,S0,Pc)
            elif mode==1:E[p]*=np.exp(-c/E0);S[p]=S0*E[p]/E0
            elif mode==2:
                if power>=Pc:S[p]=max(0.,S[p]-(power-Pc)*t)
                else:S[p]=S0-(S0-S[p])*np.exp(-(Pc-power)*t/S0)
                E[p]=E0
            elif mode==3:
                if power>=Pc:E[p],S[p]=update(E[p],S[p],c,t,E0,S0,Pc)
                else:E[p]*=np.exp(-c/E0);S[p]=min(S[p],S0*E[p]/E0)
            elif mode==4:
                # Removing the threshold still allows recovery at all powers.
                M=S0*E[p]/E0;step=t/32;k=power/E0
                for j in range(32):
                    mid=M*np.exp(-k*step*(j+.5));cap=M*np.exp(-k*step*(j+1))
                    if mid<=0:S[p]=0.
                    else:
                        equilibrium=mid*(1-power/Pc)
                        S[p]=min(cap,max(0.,equilibrium+(S[p]-equilibrium)*np.exp(-Pc*step/mid)))
                E[p]*=np.exp(-c/E0)
            elif mode==5:E[p]=E0;S[p]=S0/(1+C[p]/E0)
            else:
                tau=E0/Pc;recent[p]=recent[p]*np.exp(-t/tau)+power*(-np.expm1(-t/tau))
                E[p]=E0;S[p]=S0*np.exp(-recent[p]/Pc)
    return ep,sp


@njit(cache=True)
def fixed_cap_replay(new,h,terminal,cost,dt,theta):
    E0,S0,Pc=theta[:3];S=np.full(2,S0);ep=np.full((len(h),2),E0);sp=np.zeros((len(h),2))
    for i in range(len(h)):
        if new[i]:S[:]=S0
        sp[i]=S
        if terminal[i]:continue
        for p in (0,1):
            power=cost[i,p]/dt[i]
            if power>=Pc:S[p]=max(0.,S[p]-(power-Pc)*dt[i])
            else:S[p]=S0-(S0-S[p])*np.exp(-(Pc-power)*dt[i]/S0)
    return ep,sp


def probabilities(ex,theta,mode,rows):
    theta=np.asarray(theta,float)
    ep,sp=fixed_cap_replay(ex.new,ex.h,ex.terminal,ex.cost,ex.dt,theta) if mode==2 else variant_replay(ex.new,ex.h,ex.terminal,ex.cost,ex.dt,theta,mode)
    la,lb=calibration(ex.base,ex.h,sp,theta,ex.flat,ex.voff,ex.canonical)
    return predict(rows,ex.groups,ex.h,ep,sp,theta,1,1,ex.base,la,lb,ex.base[:,2:],ex.donors,ex.cost,ex.dt,ex.frames,ex.off)


def run_fold(run,fold):
    folder=run/'ablation'/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'DONE.json').exists():return
    d,fc,off=load(run);prior=prior_kernel(run);fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());ch=fr['baseline'];test=d.match.isin(folds(d)[fold]).to_numpy();train=~test;names=sorted(d.loc[train,'match'].unique());contexts=[]
    for nn in (names[::2],names[1::2]):
        va=d.match.isin(nn).to_numpy();contexts.append(Context(d,fc,off,train&~va,va,1,4,ch['alpha'],prior,ch['prior_strength']))
    scales=np.exp(np.mean([np.log(c.scales) for c in contexts],axis=0));original=np.array(fr['models']['C-L']['equal']['theta']);selections={}
    output=[]
    for mode,name in VARIANTS.items():
        selected=folder/(name+'_FROZEN.json')
        def score(theta):
            return float(np.mean([metrics(probabilities(ex,theta,mode,ex.rows),d.event.to_numpy(int)[ex.rows],d.next_action.to_numpy(int)[ex.rows])[0]['stroke_nll'] for ex in contexts]))
        if selected.exists():rec=json.loads(selected.read_text())
        else:
            ledger=folder/(name+'_candidates.jsonl');cache={}
            if ledger.exists():
                for line in ledger.read_text().splitlines():
                    r=json.loads(line);cache[tuple(r['theta'])]=r['nll']
            def fun(x):
                theta=np.r_[scales*np.exp(x[:3]),x[3:]];key=tuple(theta)
                if key in cache:return cache[key]
                val=score(theta);cache[key]=val
                with ledger.open('a') as f:f.write(json.dumps(dict(theta=theta.tolist(),nll=val))+'\n')
                return val
            optim=[]
            for seed in (SEED+fold*10,SEED+fold*10+1):
                fit=differential_evolution(fun,[(-6.9,9.21)]*3+[(0,30)]*2,maxiter=24,popsize=6,seed=seed,polish=False,tol=1e-4);optim.append(dict(success=bool(fit.success),message=str(fit.message),nfev=int(fit.nfev)))
            best=min(cache,key=cache.get)
            beta=minimize(lambda b:score(np.r_[original[:3],b]),original[3:],method='L-BFGS-B',bounds=[(0,30)]*2)
            rec=dict(mode=mode,name=name,theta=list(best),inner_nll=cache[best],fixed_physics_theta=np.r_[original[:3],beta.x].tolist(),optimizers=optim,scope='stroke NLL diagnostic only; main free-rally objectives separately completed',active_parameters='E0,beta_e,beta_f' if mode in (1,5) else 'E0,S0,Pc,beta_e,beta_f',noCP_definition='dS/dt=-P+R(1-S/Smax), R>0, concurrent recovery' if mode==4 else None)
            dump(selected,rec)
        selections[name]=rec
        ex=Context(d,fc,off,train,test,1,4,ch['alpha'],prior,ch['prior_strength'])
        for fitname,theta in [('full_refit',rec['theta']),('fixed_physics',rec['fixed_physics_theta'])]:
            p=probabilities(ex,theta,mode,ex.rows);m,ss,_=metrics(p,d.event.to_numpy(int)[ex.rows],d.next_action.to_numpy(int)[ex.rows]);s=d.iloc[ex.rows][['match','rally_id','stroke_no']].copy()
            s['variant']=name;s['fit']=fitname;s['fold']=fold
            for k,v in ss.items():s[k]=v
            output.append(s)
        print('ablation',fold,name,flush=True)
    pd.concat(output,ignore_index=True).to_parquet(folder/'stroke.parquet',index=False,compression='zstd');dump(folder/'DONE.json',dict(fold=fold,variants=list(selections)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--fold',type=int,required=True);a=ap.parse_args();run_fold(a.run,a.fold)


if __name__=='__main__':main()
