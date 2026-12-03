"""Preliminary real-data stroke NLL stage. No test-set selection.

Run only after downloading the three pinned upstream inputs (see RESUME).
This is stage 1, not the complete research18 optimization.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import differential_evolution
from scipy.special import expit
from core import advance, check, scores

HASHES={
 'stroke_loads.parquet':'31eb959ffd4e6bbae0cb79873e91bb628d4b995c12e189b2508388fb44284477',
 'C_M3_v2.parquet':'0f82a7016bace6703007ac7011c4383db4837264f026f9bec8b4cc4083dd2dad',
 'natural_kernel.npz':'4e1a39a9bc57b05b3353df96e6495c3f27b2f8947837de344a29a149a129e491'}
KEY=['match_id','set_id','rally_id']
G=4096*8

def verify(path):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=HASHES[path.name]:raise ValueError('Hash mismatch: '+str(path))
    return actual

def load(folder):
    for p in HASHES:verify(folder/p)
    with np.load(folder/'natural_kernel.npz',allow_pickle=False) as k:
        shots=list(k['shots']); event=k['event'];receive=k['receive'];policy=k['empirical']
    if len(shots)!=8 or event.shape!=(4096,8,3) or receive.shape!=(4096,8,16):
        raise ValueError('Unexpected archived kernel shape')
    base=check(np.concatenate([event[...,:2],event[...,2,None]*receive],axis=-1)).reshape(G,18)
    d=pd.read_parquet(folder/'C_M3_v2.parquet',columns=['r','i','j','s','player','next_zone','C_total_J_per_kg'])
    if len(d)!=2097152 or d.duplicated(['r','i','j','s','player']).any():
        raise ValueError('Incomplete or duplicate cost tensor')
    a=d.s.map(dict(zip(shots,range(8))))
    if a.isna().any() or not d.r.isin([0,1]).all() or not d.i.between(0,4095).all() or not d.next_zone.between(1,16).all() or not d.player.isin(['A','B']).all():
        raise ValueError('Invalid frozen cost indices')
    if not np.array_equal(d.j.to_numpy(),(d.i.to_numpy()%256)*16+d.next_zone.to_numpy()-1):
        raise ValueError('Non-sliding state')
    cost=np.full((2,4096,8,16,2),np.nan)
    cost[d.r.to_numpy(int),d.i.to_numpy(int),a.to_numpy(int),d.next_zone.to_numpy(int)-1,d.player.map({'A':0,'B':1}).to_numpy(int)]=d.C_total_J_per_kg
    if not np.isfinite(cost).all() or (cost<0).any():raise ValueError('Invalid cost')
    # This baseline pools player roles; fail closed if frozen costs do not exchange symmetrically.
    if not np.allclose(cost[0],cost[1,...,::-1],rtol=1e-12,atol=1e-12):
        raise ValueError('Role symmetry not verified; use parity-specific calibration')
    f=pd.read_parquet(folder/'stroke_loads.parquet').sort_values(KEY+['stroke_no']).reset_index(drop=True)
    if f.duplicated(KEY+['stroke_no']).any():raise ValueError('Duplicate stroke')
    if (f.groupby('match_id').split.nunique()!=1).any():raise ValueError('Split leakage')
    f['action']=f.shot_type_standardized.map(dict(zip(shots,range(8)))).fillna(-1).astype(int)
    f['group']=f.state*8+f.action
    h=f.hitter.map({'A':0,'B':1}).to_numpy(int)
    dt=f.dt.to_numpy(float); z=f.next_zone.fillna(0).to_numpy(int)-1
    prefix=f.stroke_no.to_numpy()<4
    interval=f.interval_valid.to_numpy(bool)&np.isfinite(dt)&(dt>0)
    mid=interval&~prefix&f.state.between(0,4095).to_numpy()&f.action.ge(0).to_numpy()&(z>=0)&(z<16)
    c=f[['M3_A','M3_B']].to_numpy(float)+f[['cshot_A','cshot_B']].to_numpy(float)
    c[mid]=cost[1-h[mid],f.state.to_numpy(int)[mid],f.action.to_numpy(int)[mid],z[mid]]
    valid_edge=(interval&prefix|mid)&np.isfinite(c).all(1)&(c>=0).all(1)
    # Invalid past intervals invalidate later predictions, never replace them with zero.
    pass_edge=valid_edge|f.terminal.eq(1).to_numpy()
    past=pd.Series(pass_edge).groupby([f[k] for k in KEY],sort=False).transform(lambda s:s.shift(fill_value=True).cummin()).to_numpy(bool)
    eligible=f.eligible.to_numpy(bool)&past&f.state.between(0,4095).to_numpy()&f.action.ge(0).to_numpy()&((f.event.to_numpy()!=2)|valid_edge)
    train=eligible&f.split.eq('train').to_numpy()
    val=eligible&f.split.eq('validation').to_numpy()
    if not train.any() or not val.any():raise ValueError('No train or validation rows')
    # The test rows are neither calibrated nor scored during the search.
    return f,c,dt,h,z,valid_edge,train,val,base,cost[1,...,1].reshape(G,16),policy

def time_routes(f,dt,z,valid,train):
    idx=np.flatnonzero(train&valid)
    st=f.state.to_numpy(int)[idx];a=f.action.to_numpy(int)[idx];zz=z[idx]
    tv=[];starts=np.zeros(G*16,np.int64);sizes=np.zeros(G*16,np.int64)
    full=np.arange(G*16);fs=full//128;fa=full//16%8;fz=full%16
    backoffs=[]
    for keys,target,minimum in [
        (np.zeros(len(idx),int),np.zeros(len(full),int),1),
        (a,fa,1),
        (a*16+zz,fa*16+fz,5),
        ((st%16)*128+a*16+zz,(fs%16)*128+fa*16+fz,5),
        ((st%256)*128+a*16+zz,(fs%256)*128+fa*16+fz,5),
        (st*128+a*16+zz,full,5)]:
        cnt=np.bincount(keys,minlength=int(target.max())+1)
        off=np.cumsum(cnt)-cnt+len(tv)
        order=np.lexsort((dt[idx],keys))
        tv.extend(dt[idx][order].tolist())
        use=cnt[target]>=minimum
        starts[use]=off[target[use]];sizes[use]=cnt[target[use]]
        backoffs.append(int(use.sum()))
    if (sizes==0).any():raise ValueError('Missing time donors')
    return np.array(tv),starts.reshape(G,16),sizes.reshape(G,16),backoffs

def visit_routes(f,train):
    # All observed state/action train visits, not only successful continuations.
    idx=np.flatnonzero(train);st=f.state.to_numpy(int);a=f.action.to_numpy(int)
    gr=f.group.to_numpy(int)
    by={}
    for i in idx:
        for width in (1,16,256,4096):
            by.setdefault((width,st[i]%width,a[i]),[]).append(i)
    flat=[];offset=[0];fallback=0
    for g in range(G):
        s,act=divmod(g,8)
        exact=by.get((4096,s,act))
        if exact is not None:chosen=exact
        else:
            fallback+=1
            candidates=next((by[(w,s%w,act)] for w in (256,16,1) if (w,s%w,act) in by),idx)
            # Only unseen groups use a fixed, deterministic representative subsample.
            chosen=np.asarray(candidates)[np.linspace(0,len(candidates)-1,min(16,len(candidates)),dtype=int)]
        flat.extend(chosen);offset.append(len(flat))
    return np.array(flat,np.int64),np.array(offset,np.int64),fallback

@njit(cache=True)
def scalar(E,S,c,t,E0,S0,Pc,steps):
    M=S0*E/E0;P=c/t;k=P/E0;En=E*np.exp(-c/E0);Mn=S0*En/E0
    d=max(P-Pc,0.)
    if P>=Pc:
        if d==0:return En,min(S,Mn)
        u=0.
        if k*M>d:u=min(t,np.log(k*M/d)/k)
        upper=min(M-d*t,Mn,M*np.exp(-k*u)-d*(t-u))
        return En,max(0.,min(S-d*t,upper))
    step=t/steps
    for n in range(steps):
        mid=M*np.exp(-k*step*(n+.5));cap=M*np.exp(-k*step*(n+1))
        weight=-np.expm1(-(Pc-P)*step/mid) if mid>0 else 0.
        S=min(cap,max(0.,S+(mid-S)*weight))
    return En,S

@njit(cache=True)
def replay(new,c,dt,valid,h,E0,S0,Pc,steps):
    E=np.full(2,E0);S=np.full(2,S0);sh=np.empty(len(c));sr=np.empty(len(c))
    for i in range(len(c)):
        if new[i]:E[:]=E0;S[:]=S0
        sh[i]=S[h[i]];sr[i]=S[1-h[i]]
        if valid[i]:
            for p in range(2):E[p],S[p]=scalar(E[p],S[p],c[i,p],dt[i],E0,S0,Pc,steps)
    return sh,sr

@njit(cache=True)
def frac(c,S,Pc,times,start,size):
    lo=0;hi=size
    while lo<hi:
        m=(lo+hi)//2
        if max(c-Pc*times[start+m],0.)<=S:hi=m
        else:lo=m+1
    return (size-lo)/size

@njit(cache=True)
def rrows(groups,sr,Pc,cr,times,starts,sizes):
    out=np.empty((len(groups),16))
    for i in range(len(groups)):
        g=groups[i]
        for z in range(16):out[i,z]=frac(cr[g,z],sr[i],Pc,times,starts[g,z],sizes[g,z])
    return out

@njit(cache=True)
def means(sr,Pc,cr,times,starts,sizes,flat,off):
    out=np.empty((len(off)-1,16))
    for g in range(len(out)):
        for z in range(16):
            total=0.
            for j in range(off[g],off[g+1]):total+=frac(cr[g,z],sr[flat[j]],Pc,times,starts[g,z],sizes[g,z])
            out[g,z]=total/(off[g+1]-off[g])
    return out

@njit(cache=True)
def sigmoid(x):
    if x>=0:return 1/(1+np.exp(-x))
    ex=np.exp(x);return ex/(1+ex)

@njit(cache=True)
def logits(base,hH,hR,be,bf,flat,off):
    a=np.empty(len(base));b=np.empty(len(base))
    for g in range(len(base)):
        n=off[g+1]-off[g]
        for mode in range(2):
            target=base[g,mode];lo=-60.-be-bf;hi=60.+be+bf
            for _ in range(50):
                m=(lo+hi)/2;tot=0.
                for j in range(off[g],off[g+1]):
                    i=flat[j]
                    if mode==0:tot+=sigmoid(m+be*hH[i])
                    else:tot+=(1-sigmoid(a[g]+be*hH[i]))*sigmoid(m+bf*hR[i])
                if tot/n<target:lo=m
                else:hi=m
            if mode==0:a[g]=(lo+hi)/2
            else:b[g]=(lo+hi)/2
    return a,b

def finite_json(value):
    return {k:(float(v) if np.isfinite(v) else None) for k,v in value.items()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--maxiter',type=int,default=8);ap.add_argument('--popsize',type=int,default=5)
    ap.add_argument('--seed',type=int,default=20261203);ap.add_argument('--steps',type=int,default=32)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    f,c,dt,h,z,valid,train,val,base,cr,policy=load(args.inputs)
    times,starts,sizes,route_counts=time_routes(f,dt,z,valid,train)
    flat,off,fallback=visit_routes(f,train)
    groups=f.group.to_numpy(int);y=f.event.to_numpy(int)
    new=f[KEY].ne(f[KEY].shift()).any(axis=1).to_numpy()
    ix=np.flatnonzero(train|val);g=groups[ix];tr=train[ix];va=val[ix]
    nt=finite_json(scores(base[g][tr],y[ix][tr],z[ix][tr]));nv=finite_json(scores(base[g][va],y[ix][va],z[ix][va]))
    totals=pd.DataFrame(c[train&valid]).groupby(f.loc[train&valid,KEY].astype(str).agg('|'.join,axis=1).to_numpy()).sum().to_numpy()
    scales=np.array([np.median(totals),np.median(c[train&valid]),np.median(c[train&valid]/dt[train&valid,None])])
    if (scales<=0).any():raise ValueError('Nonpositive training scale')
    audit=dict(rows=len(f),train=int(train.sum()),validation=int(val.sum()),time_route_counts=route_counts,unseen_calibration_groups=fallback,scales=scales.tolist(),baseline_train=nt,baseline_validation=nv,hashes=HASHES,seed=args.seed,steps=args.steps,status='PRELIMINARY_STAGE1_ONLY')
    (args.out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    ledger=args.out/'candidates.jsonl'
    cache={}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row=json.loads(line);cache[(row['model'],tuple(row['theta']),row['steps'])]=row
    def run(model,theta):
        theta=list(map(float,theta));key=(model,tuple(theta),args.steps)
        if key in cache:return cache[key]
        E0,S0,Pc=theta[:3];sh,sr=replay(new,c,dt,valid,h,E0,S0,Pc,args.steps)
        p0=base[g];p=None;reason=None;error=None
        if model=='M-Logistic':
            be,bf=theta[3:];hh=1-sh/S0;hr=1-sr/S0
            a,b=logits(base,hh,hr,be,bf,flat,off)
            e=expit(a[g]+be*hh[ix]);ff=expit(b[g]+bf*hr[ix])
            q=(p0[:,2:]/p0[:,2:].sum(1,keepdims=True))*((1-e)*(1-ff))[:,None]
            p=np.column_stack([e,(1-e)*ff,q])
        else:
            rr=rrows(g,sr[ix],Pc,cr,times,starts,sizes)
            if model=='M-Additional':q=p0[:,2:]*rr
            else:
                mr=means(sr,Pc,cr,times,starts,sizes,flat,off)
                if np.any((base[:,2:]>0)&(mr<=0)):reason='zero mean feasibility for positive Q'
                else:
                    latent=np.divide(base[:,2:],mr,out=np.zeros_like(mr),where=mr>0)
                    slack=1-base[:,0]-latent.sum(1)
                    if (slack<-1e-12).any():reason='negative latent W'
                    else:q=latent[g]*rr
            if reason is None:p=np.column_stack([p0[:,0],1-p0[:,0]-q.sum(1),q])
        if p is not None:
            try:
                ts=finite_json(scores(p[tr],y[ix][tr],z[ix][tr]));vs=finite_json(scores(p[va],y[ix][va],z[ix][va]))
            except ValueError as exc:
                reason=str(exc);ts=vs=None
        else:ts=vs=None
        rec=dict(model=model,theta=theta,steps=args.steps,reason=reason,train=ts,validation=vs)
        with ledger.open('a') as fp:fp.write(json.dumps(rec,allow_nan=False)+'\n');fp.flush()
        cache[key]=rec
        return rec
    summary={}
    for model in ('M-Logistic','M-Additional','M-Calibrated'):
        def unpack(x):return np.r_[scales*np.exp(x[:3]),x[3:]]
        def objective(x):
            rec=run(model,unpack(x));s=rec['train']
            return s['stroke_nll'] if s is not None and s['stroke_nll'] is not None else 1e6
        bounds=[(-4.605170186,4.605170186)]*3+([(0.,20.)]*2 if model=='M-Logistic' else [])
        # Explicit null-effect and large-parameter limiting candidates, before DE.
        for factors in ([1,1,1],[1e6,1,1],[1,1e6,1],[1,1,1e6],[1e6,1e6,1e6]):
            run(model,np.r_[scales*np.asarray(factors),[0.,0.] if model=='M-Logistic' else []])
        result=differential_evolution(objective,bounds,seed=args.seed,maxiter=args.maxiter,popsize=args.popsize,polish=False,workers=1)
        rows=[v for (m,_,st),v in cache.items() if m==model and st==args.steps and v['train'] and v['train']['stroke_nll'] is not None]
        best=min(rows,key=lambda v:v['train']['stroke_nll'])
        summary[model]=dict(best_training_nll=best,optimizer_message=str(result.message),optimizer_success=bool(result.success),candidates=len(rows),status='PRELIMINARY_NOT_FROZEN')
        (args.out/'stage1_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        print(model,summary[model],flush=True)
if __name__=='__main__':main()
