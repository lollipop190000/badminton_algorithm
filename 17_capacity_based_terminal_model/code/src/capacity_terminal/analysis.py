"""Continuous-resource CRN simulation, grid validation, tactics and sensitivities."""
from dataclasses import asdict,replace
import json,gc,time
import numpy as np
import pandas as pd
from numba import njit,set_num_threads,config as numba_config
from . import TOPIC,ENERGY,RALLY,write_json
from .model import Parameters,DemandCDF,ceiling,replay
from .fitting import load
from .numerics import load_solution,transition_cache,solve,save_solution,starts,project,interpolate,gridpoints

def stationary_A(k):
    v=np.zeros((2,4096));nxt=(np.arange(4096)[:,None]*16+np.arange(16))%4096
    for it in range(1000):
        qa=k['event'][:,:,1]+k['event'][:,:,2]*np.sum(k['receive']*v[1,nxt][:,None,:],axis=2)
        qb=k['event'][:,:,0]+k['event'][:,:,2]*np.sum(k['receive']*v[0,nxt][:,None,:],axis=2)
        vn=np.stack([np.where(k['support'],qa,-1).max(1),np.sum(k['empirical']*qb,axis=1)])
        err=abs(vn-v).max();v=vn
        if err<1e-10:break
    return v,np.where(k['support'],qa,-1),dict(iterations=it+1,residual=float(err))

@njit(cache=True)
def cat(w,u):
    total=0.
    for i in range(len(w)):
        total+=w[i]
        if u<total:return i
    return len(w)-1

@njit(cache=True)
def bracket1(grid,x):
    x=min(grid[-1],max(grid[0],x));i=min(len(grid)-2,max(0,np.searchsorted(grid,x,side='right')-1))
    return i,(x-grid[i])/(grid[i+1]-grid[i])

@njit(cache=True)
def project1(E,S,E0,S0,floor,eg,sg,variant):
    cap=S0*(floor+(1-floor)*E/E0) if variant==3 else S0
    i,u=bracket1(eg,E/E0);j,w=bracket1(sg,S/cap if cap>0 else 0.);ns=len(sg)
    return np.array([i*ns+j,i*ns+j+1,(i+1)*ns+j,(i+1)*ns+j+1]),np.array([(1-u)*(1-w),(1-u)*w,u*(1-w),u*w])

@njit(cache=True)
def action_scores(q,state,E,S,E0,S0,floor,eg,sg,variant):
    ia,wa=project1(E[0],S[0],E0,S0,floor,eg,sg,variant);ib,wb=project1(E[1],S[1],E0,S0,floor,eg,sg,variant)
    vals=np.zeros(8)
    for a in range(8):
        for j in range(4):
            for k in range(4):vals[a]+=wa[j]*wb[k]*q[state,a,ia[j],ib[k]]
    return vals

@njit(cache=True)
def cdf1(cdf,loggrid,z,a,j,S):
    if S<=0:return 0.
    i,w=bracket1(loggrid,np.log(S));return cdf[z,a,j,i]*(1-w)+cdf[z,a,j,i+1]*w

@njit(cache=True)
def draw1(cdf,loggrid,z,a,j,u):
    i=min(len(loggrid)-2,max(0,np.searchsorted(cdf[z,a,j],u,side='right')-1))
    lo=cdf[z,a,j,i];hi=cdf[z,a,j,i+1];w=(u-lo)/(hi-lo) if hi>lo else 0.
    return np.exp(loggrid[i]*(1-w)+loggrid[i+1]*w)

@njit(cache=True)
def sim(event,K,dest,support,pi,loads,cdf,loggrid,q,eg,sg,Aq,heuristics,initial,uniforms,E0,S0,tau,floor,variant,env,policy,grid_mode=False,nd=3):
    n=len(initial);wins=np.zeros(n);kind=np.full(n,-1,np.int32);length=np.zeros(n,np.int32)
    for t in range(n):
        state=int(initial[t,0]);role=int(initial[t,1]);E=initial[t,2:4].copy();S=initial[t,4:6].copy()
        if grid_mode:
            for p in range(2):
                ii,ww=project1(E[p],S[p],E0,S0,floor,eg,sg,variant);ix=ii[cat(ww,uniforms[0,t,5+p])]
                E[p]=eg[ix//len(sg)]*E0;cap=S0*(floor+(1-floor)*E[p]/E0) if variant==3 else S0;S[p]=sg[ix%len(sg)]*cap
        for step in range(uniforms.shape[0]-1):
            u=uniforms[step+1,t];h=role;r=1-role;z=state%16
            if role==1 or policy==0:a=cat(pi[state],u[0])
            elif policy==1:a=np.argmax(Aq[state])
            elif policy in [2,3]:a=np.argmax(action_scores(q,state,E,S,E0,S0,floor,eg,sg,variant))
            elif policy==4:
                best=-1.;a=0
                for aa in range(8):
                    if not support[state,aa]:continue
                    ww=0.
                    for j in range(16):ww+=dest[state,aa,j]*(1-cdf1(cdf,loggrid,z,aa,j,S[r]))
                    ww*=1-event[state,aa,0]
                    if ww>best:best=ww;a=aa
            else:a=int(heuristics[policy-5,state])
            L,W,C=event[state,a];length[t]=step+1
            if u[1]<L:kind[t]=0;wins[t]=role;break
            if env!=2 and u[1]<L+W:kind[t]=1;wins[t]=1-role;break
            j=cat(dest[state,a] if env==2 else K[state,a],u[2]);rank=u[3]
            F=cdf1(cdf,loggrid,z,a,j,S[r]) if env!=0 else 1.
            if env!=0 and rank>F:kind[t]=2;wins[t]=1-role;break
            if grid_mode:rank=(min(nd-1,int(rank/max(F,1e-300)*nd))+.5)/nd*F
            br=draw1(cdf,loggrid,z,a,j,rank);donor=min(10,int(rank*11))
            lh,lr,bh,_,dt=loads[z,a,j,donor]
            if not grid_mode and env!=0 and br>S[r]:kind[t]=2;wins[t]=1-role;break
            shot=heuristics[2,a]
            E[h]=max(0,E[h]-shot)
            for p in range(2):
                cL=lh if p==h else lr;B=bh if p==h else br
                E[p]=max(0,E[p]-cL);cap=S0*(floor+(1-floor)*E[p]/E0) if variant==3 else S0
                after=min(cap,max(0,S[p]-B))
                S[p]=S0 if variant==0 else after if variant==1 else cap-(cap-after)*np.exp(-dt/tau)
                if grid_mode:
                    ii,ww=project1(E[p],S[p],E0,S0,floor,eg,sg,variant);ix=ii[cat(ww,u[5+p])]
                    E[p]=eg[ix//len(sg)]*E0;cap=S0*(floor+(1-floor)*E[p]/E0) if variant==3 else S0;S[p]=sg[ix%len(sg)]*cap
            state=(state*16+j)%4096;role=1-role
    return wins,length,kind

def run(out):
    set_num_threads(min(6,numba_config.NUMBA_NUM_THREADS));cfg=json.loads((TOPIC/'code/configs/capacity_terminal.json').read_text());f,k,d,dest,base=load(out)
    ch=json.loads((out/'C_selection_frozen.json').read_text());p=Parameters(**ch['choices']['long_short']['parameters'])
    sc=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy()
    av,aq,adiag=stationary_A(k);np.savez_compressed(out/'stationary_A.npz',value=av,action_value=aq,**adiag)
    # C_additive gets its own optimized policy on the same full history.
    label='additive_combined_3x5'
    if not (out/(label+'_completed.json')).exists():
        eg,sg=gridpoints(f,p,d['loads'],3,5,'combined');tr=transition_cache(d['loads'],float(d['sigma']),p,eg,sg,sc,3)
        v,q,diag=solve(k,k['receive'],tr,1,out,label,cfg['bellman_tolerance']);save_solution(out,label,v,q,eg,sg,diag,p,3);del tr,v,q;gc.collect()
    cv,cq,ce,cs=load_solution(out,'combined_4x9');addv,addq,ae,ass=load_solution(out,label)
    cdf=DemandCDF(d['loads'],float(d['sigma']),cfg['cdf_points'])
    initial=starts(f,p);n=cfg['mc_samples'];rng=np.random.default_rng(cfg['seed']+17);pick=rng.integers(0,len(initial),n)
    ini=np.array([[initial[i]['state'],initial[i]['role'],*initial[i]['E'],*initial[i]['S']] for i in pick],dtype=float)
    # Expected unconditional costs use the same valid-shot destination model.
    means=d['loads'].mean(3);hcost=np.sum(dest*means[np.arange(4096)%16,:,:,0],axis=2)+sc[None,:]
    opponent=np.sum(dest*means[np.arange(4096)%16,:,:,3],axis=2)
    heur=np.zeros((3,4096));heur[0]=np.argmax(np.where(k['support'],-hcost,-np.inf),axis=1)
    heur[1]=np.argmax(np.where(k['support'],opponent,-np.inf),axis=1);heur[2,:8]=sc
    names=['empirical','A','C_additive','C_replace','immediate_W','own_cost_min','opponent_B_max']
    rows=[];paired=[];gridrows=[];sens=[];archives=[]
    for seed in cfg['mc_seeds']:
        uniforms=np.random.default_rng(seed+815).random((cfg['mc_max_strokes']+1,n,7))
        for env in range(3):
            archive={}
            for policy,name in enumerate(names):
                q,eg,sg=(addq,ae,ass) if policy==2 else (cq,ce,cs)
                w,length,kind=sim(k['event'],k['receive'],dest,k['support'],k['empirical'],d['loads'],cdf.cdf,cdf.loggrid,q,eg,sg,aq,heur,ini,uniforms,p.E0,p.S0,p.tau,p.floor,3,env,policy)
                censor=kind<0;se=w.std(ddof=1)/np.sqrt(n)
                rows.append(dict(environment=['A','C_additive','C_replace'][env],policy=name,seed=seed,n=n,win_lower=float(w.mean()),win_upper=float((w+censor).mean()),se=float(se),censored=int(censor.sum()),mean_strokes=float(length.mean()),capacity_end_fraction=float((kind==2).mean()),resource_mode='continuous'))
                archive[name]=w;archives.append(pd.DataFrame(dict(environment=env,policy=name,seed=seed,trial=np.arange(n),win=w,censored=censor,length=length)))
            for name,w in archive.items():
                delta=w-archive['empirical'];se=delta.std(ddof=1)/np.sqrt(n)
                paired.append(dict(environment=['A','C_additive','C_replace'][env],policy=name,reference='empirical',seed=seed,difference=float(delta.mean()),se=float(se),low95=float(delta.mean()-1.96*se),high95=float(delta.mean()+1.96*se)))
            dd=archive['C_replace']-archive['immediate_W'];se=dd.std(ddof=1)/np.sqrt(n)
            paired.append(dict(environment=['A','C_additive','C_replace'][env],policy='C_replace',reference='immediate_W',seed=seed,difference=float(dd.mean()),se=float(se),low95=float(dd.mean()-1.96*se),high95=float(dd.mean()+1.96*se)))
            pd.DataFrame(rows).to_csv(out/'policy_cross_evaluation.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired_policy_mc.csv',index=False)
        # Same-grid MC versus Bellman, and genuinely continuous-state MC above.
        w,length,kind=sim(k['event'],k['receive'],dest,k['support'],k['empirical'],d['loads'],cdf.cdf,cdf.loggrid,cq,ce,cs,aq,heur,ini,uniforms,p.E0,p.S0,p.tau,p.floor,3,2,3,True,3)
        vals=np.array([interpolate(cv[int(r[1]),int(r[0])],r[2:4],r[4:6],p,ce,cs) for r in ini]);se=w.std(ddof=1)/np.sqrt(n)
        continuous=next(r['win_lower'] for r in rows if r['seed']==seed and r['environment']=='C_replace' and r['policy']=='C_replace')
        gridrows.append(dict(grid='combined_4x9',seed=seed,n=n,Bellman=float(vals.mean()),grid_MC=float(w.mean()),continuous_MC=continuous,se=float(se),censored=int((kind<0).sum()),grid_MC_pass=bool(abs(w.mean()-vals.mean())<=4*se+1e-5),continuous_minus_Bellman=float(continuous-vals.mean())))
        # Frozen-policy physical-parameter sensitivity, not parameter selection.
        for key,p2,scale,initialfrac in [('floor_zero',replace(p,floor=0),1.,1.),('no_recovery',replace(p,variant='no_recovery'),1.,1.),('static',replace(p,variant='static'),1.,1.),('tau_half',replace(p,tau=p.tau/2),1.,1.),('tau_double',replace(p,tau=p.tau*2),1.,1.),('E0_half',replace(p,E0=p.E0/2),1.,1.),('B_0.75',p,.75,1.),('B_1.25',p,1.25,1.),('initial_S_0.7',p,1.,.7)]:
            dd=d['loads'].copy();dd[...,2:4]*=scale;cc=DemandCDF(dd,float(d['sigma']),cfg['cdf_points']) if scale!=1 else cdf
            ii=ini.copy();ii[:,2:4]*=p2.E0/p.E0;ii[:,4:6]*=initialfrac
            # Policy is still queried at original fitted grid parameters: frozen policy.
            w,length,kind=sim(k['event'],k['receive'],dest,k['support'],k['empirical'],dd,cc.cdf,cc.loggrid,cq,ce,cs,aq,heur,ii,uniforms,p2.E0,p2.S0,p2.tau,p2.floor,['static','no_recovery','recovery','long_short'].index(p2.variant),2,3)
            sens.append(dict(setting=key,seed=seed,win_lower=float(w.mean()),win_upper=float((w+(kind<0)).mean()),n=n,censored=int((kind<0).sum()),scope='frozen normalized-state policy; structural sensitivity, not refit'))
        del uniforms;gc.collect()
        print('continuous MC complete seed',seed,flush=True)
    pd.DataFrame(gridrows).to_csv(out/'continuous_grid_mc.csv',index=False);pd.DataFrame(sens).to_csv(out/'policy_sensitivity.csv',index=False)
    pd.concat(archives,ignore_index=True).to_parquet(out/'paired_mc_trials.parquet',index=False,compression='zstd')
    strategy(out,f,k,d,dest,p,cq,ce,cs,aq,sc)
    write_json(out/'analysis_completed.json',dict(n=n,seeds=cfg['mc_seeds'],cross_comparisons=len(rows),grid_checks=gridrows))

def strategy(out,f,k,d,dest,p,q,eg,sg,aq,sc):
    """Select trajectories generated by the policy, never hand-construct tactics."""
    from .model import advance
    initial=starts(f,p);cdf=DemandCDF(d['loads'],float(d['sigma']));rng=np.random.default_rng(20261202)
    records=[];alternatives=[];candidates=[]
    for trial in range(100):
        r=initial[int(rng.integers(len(initial)))];E=r['E'].copy();S=r['S'].copy();state=r['state'];role=r['role'];trace=[];alts=[]
        for stepno in range(1,101):
            z=state%16;qh=interpolate(q[state],E,S,p,eg,sg)
            # Expected immediate probabilities and costs for every allowed action.
            probF=np.array([[np.interp(np.log(max(S[1-role],1e-300)),cdf.loggrid,cdf.cdf[z,a,j]) if S[1-role]>0 else 0 for j in range(16)] for a in range(8)])
            w=(1-k['event'][state,:,0])*np.sum(dest[state]*(1-probF),axis=1)
            a=int(np.argmax(qh)) if role==0 else int(rng.choice(8,p=k['empirical'][state]))
            uu=rng.random(3);L=k['event'][state,a,0];j=int(rng.choice(16,p=dest[state,a]));rank=uu[1]
            B=float(np.exp(np.interp(rank,cdf.cdf[z,a,j],cdf.loggrid)));dd=d['loads'][z,a,j,min(10,int(rank*11))]
            lh,lr,bh,_,dt=dd;fail=B>S[1-role];natural=uu[0]<L
            en=E.copy();sn=S.copy();recovery=np.zeros(2)
            if not natural and not fail:
                en[role]=max(0,en[role]-sc[a])
                for pp,cl,bb in [(role,lh,bh),(1-role,lr,B)]:
                    before=max(0,sn[pp]-bb);ee,ss,_=advance(en[pp],sn[pp],cl,bb,dt,p);en[pp]=ee;sn[pp]=ss;recovery[pp]=max(0,ss-min(before,float(ceiling(ee,p))))
            for aa in range(8):
                if k['support'][state,aa]:alts.append(dict(trial=trial,stroke=stepno,state=state,hitter='AB'[role],shot=k['shots'][aa],chosen=aa==a,immediate_W=w[aa],Bellman_A=qh[aa] if role==0 else np.nan))
            trace.append(dict(trial=trial,stroke=stepno,state=state,z1=state//256+1,z2=state//16%16+1,z3=state%16+1,hitter='AB'[role],shot=k['shots'][a],destination=j+1,immediate_W=w[a],Bellman_A=qh[a] if role==0 else np.nan,
              E_A=E[0],E_B=E[1],S_A=S[0],S_B=S[1],B_H=bh,B_R=B,dt=dt,recovery_A=recovery[0],recovery_B=recovery[1],next_E_A=en[0],next_E_B=en[1],next_S_A=sn[0],next_S_B=sn[1],receiver_failure=fail and not natural,hitter_error=natural,
              reason='argmax interpolated action values' if role==0 else 'empirical opponent draw'))
            if natural or fail:break
            E,S=en,sn;state=(state*16+j)%4096;role=1-role
        records.extend(trace);alternatives.extend(alts);candidates.append(dict(trial=trial,length=len(trace),capacity_finish=trace[-1]['receiver_failure']))
    full=pd.DataFrame(records);full.to_parquet(out/'generated_policy_traces.parquet',index=False,compression='zstd')
    cand=pd.DataFrame(candidates);chosen=int(cand.sort_values(['capacity_finish','length','trial'],ascending=[False,False,True]).iloc[0].trial)
    full[full.trial.eq(chosen)].to_csv(out/'representative_buildup.csv',index=False)
    pd.DataFrame(alternatives).query('trial == @chosen').to_csv(out/'buildup_action_alternatives.csv',index=False)
    # Resource-policy map on actual test histories with largest A/replace difference.
    first=f[f.eligible&f.split.eq('test')].head(200)
    maps=[]
    for _,row in first.iterrows():
        for own in [.4,.7,1.]:
            for opp in [.25,.5,.75,1.]:
                E=np.ones(2)*p.E0;S=np.array([own,opp])*p.S0;vals=interpolate(q[int(row.state)],E,S,p,eg,sg);a=int(vals.argmax())
                maps.append(dict(state=int(row.state),own_s=own,opponent_s=opp,shot=k['shots'][a],A_shot=k['shots'][int(aq[int(row.state)].argmax())],value=float(vals[a])))
    pd.DataFrame(maps).to_csv(out/'resource_policy_map.csv',index=False)
