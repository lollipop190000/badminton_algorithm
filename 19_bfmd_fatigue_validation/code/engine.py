"""Research18 dynamics and WLQ links with train-only joint BFMD donors.

State dimension differs from PR33 because landing labels are unavailable.
No real future interval is read by probabilities() or simulate().
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit
from sklearn.linear_model import GammaRegressor
from data import ROOT, ENERGY, N, SHOTS, DENOM, BETA, KAPPA, dump

sys.path.insert(0,str(ROOT/'18_critical_power_capacity'))
from stage1 import scalar
from stage2 import randu

G=N**4
DEFAULT_RUN=ROOT/'19_bfmd_fatigue_validation/results/runs/20261203-bfmd-v1'
_LOOKUP=None


def frozen_lookup(d):
    """Uniform spatial projection of the untouched official M3 lookup.

    BFMD lacks landing states, so the exact spatial lookup is unavailable.
    This projection is explicitly reported, including inherited BFMD fitting.
    """
    global _LOOKUP
    if _LOOKUP is None:
        table=pd.read_parquet(ENERGY/'C_M3_v2.parquet',columns=['r','s','player','C_total_J_per_kg'])
        table=table[table.r==1]
        _LOOKUP=table.groupby(['s','player']).C_total_J_per_kg.mean()
    c=np.empty((len(d),2));h=d.hitter.to_numpy()
    for p in (0,1):
        for role in (0,1):
            player='A' if role==0 else 'B'
            values=_LOOKUP.xs(player,level='player')
            pred=d.shot_type.map(values).fillna(values.mean()).to_numpy()
            use=(h==p) if role==0 else (h!=p)
            c[use,p]=pred[use]
    return c,dict(kind='frozen official M3 uniform spatial projection by current shot and role',exact_spatial_lookup='unavailable: landing history absent',inherited_BFMD_transfer_training=True)


def load(run=DEFAULT_RUN):
    d=pd.read_parquet(run/'events.parquet')
    with np.load(run/'frame_costs.npz') as f:frames=f['cost'];off=f['offset']
    return d,frames,off


def fit_kernel(d,train,alpha=10.,prior=None,prior_strength=0.):
    """Hierarchical shrinkage: global -> current action -> 1/2/3 history."""
    ix=np.flatnonzero(train&d.valid_event.to_numpy())
    g=d.group.to_numpy(int)[ix];a=d.action.to_numpy(int)[ix]
    y=np.where(d.event.to_numpy()[ix]==2,d.next_action.to_numpy()[ix]+2,d.event.to_numpy()[ix])
    keep=(y>=0)&(y<10);g=g[keep];a=a[keep];y=y[keep]
    base0=np.bincount(y,minlength=N+2).astype(float)+np.r_[np.repeat(.5,10),[0,0]]
    base0/=base0.sum()
    allg=np.arange(G);act=allg%N;st=allg//N
    out=np.tile(base0,(G,1))
    for width in (1,N,N*N,N**3):
        key=(g//N%width)*N+a;target=(st%width)*N+act
        counts=np.zeros((width*N,N+2));np.add.at(counts,(key,y),1.)
        out=(counts[target]+alpha*out)/(counts.sum(1)[target,None]+alpha)
    if prior is not None and prior_strength>0:
        cnt=np.bincount(g,minlength=G)
        out=(out*cnt[:,None]+prior_strength*prior)/(cnt[:,None]+prior_strength)
    return out


def transfer(d,train):
    """Same excess-Gamma + correction-Gamma family; refit train-only.

    M3 beta/normalization/swing remain frozen. No test trajectories fit B.
    """
    tr=train&d.observed_pair.to_numpy()&~d.terminal.to_numpy()
    swing=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.to_dict()
    mean_swing=float(np.mean(list(swing.values())))
    sc=d.shot_type.map(swing).fillna(mean_swing).to_numpy()
    X=[];L=[];corr=[];ids=[]
    for p in (0,1):
        delta=d[f'd{p}'].to_numpy();t=d.dt.to_numpy();role=(d.hitter.to_numpy()==p).astype(float)
        xx=np.column_stack([np.log(delta+.1),np.log(t),role]+[(d.action.to_numpy()==a).astype(float) for a in range(1,8)])
        ll=d[f'L{p}'].to_numpy();cost=d[f'cost{p}'].to_numpy()-(sc*role)
        yy=cost/KAPPA-ll
        ok=tr&np.isfinite(xx).all(1)&np.isfinite(ll)&np.isfinite(yy)
        X.append(xx);L.append(ll-delta);corr.append(yy);ids.append(ok)
    x=np.vstack([X[p][ids[p]] for p in (0,1)])
    med=np.median(x,axis=0);low=x.min(0);high=x.max(0)
    yl=np.maximum(np.concatenate([L[p][ids[p]] for p in (0,1)]),1e-6)
    yc=np.maximum(np.concatenate([corr[p][ids[p]] for p in (0,1)]),1e-6)
    models=[GammaRegressor(alpha=.01,max_iter=500,tol=1e-7).fit(x,y) for y in (yl,yc)]
    costs=np.empty((len(d),2));flags=np.zeros((len(d),2),bool)
    for p in (0,1):
        xx=X[p];bad=~np.isfinite(xx);flags[:,p]=bad.any(1)
        xx=np.clip(np.where(bad,med,xx),low,high)
        delta=np.where(np.isfinite(d[f'd{p}']),d[f'd{p}'],np.exp(med[0])-.1)
        costs[:,p]=KAPPA*(delta+models[0].predict(xx)+models[1].predict(xx))+sc*(d.hitter.to_numpy()==p)
    return costs,dict(coef=[m.coef_.tolist() for m in models],intercept=[float(m.intercept_) for m in models],n_train=len(x),covariate_median=med.tolist(),fallback_fraction=float(flags.mean()),kind='excess_gamma_ridge.01_and_correction_gamma_ridge.01; same M3 formula')


def donor_routes(d,train,k=8):
    usable=np.flatnonzero(train&d.observed_pair.to_numpy()&~d.terminal.to_numpy())
    a=d.action.to_numpy(int);z=d.next_action.to_numpy(int);g=d.group.to_numpy(int)
    if not len(usable):raise ValueError('No train-only joint trajectory donors')
    by={}
    for i in usable:
        for width in (1,N,N*N,N**3):
            if g[i]>=0:by.setdefault((width,(g[i]//N)%width,a[i],z[i]),[]).append(i)
        by.setdefault(('a',a[i],z[i]),[]).append(i)
        by.setdefault(('a',a[i]),[]).append(i)
    donors=np.empty((G,N,k),np.int32);level=np.empty((G,N),np.int8)
    for gg in range(G):
        st,aa=divmod(gg,N)
        for zz in range(N):
            pool=None;lev=0
            for w in (N**3,N*N,N,1):
                pp=by.get((w,st%w,aa,zz),[])
                if len(pp)>=3:pool=pp;lev={N**3:4,N*N:3,N:2,1:1}[w];break
            if pool is None:pool=by.get(('a',aa,zz),by.get(('a',aa),usable))
            pool=np.asarray(pool);order=np.lexsort((pool,d.dt.to_numpy()[pool]));pool=pool[order]
            donors[gg,zz]=pool[np.minimum((np.arange(k)+.5)*len(pool)//k,len(pool)-1).astype(int)]
            level[gg,zz]=lev
    return donors,level,usable


def visit_routes(d,train):
    ix=np.flatnonzero(train&d.valid_event.to_numpy());g=d.group.to_numpy(int)
    by={};a=d.action.to_numpy(int)
    for i in ix:
        for w in (1,N,N*N,N**3):by.setdefault((w,g[i]//N%w,a[i]),[]).append(i)
    flat=[];off=[0]
    for gg in range(G):
        st,aa=divmod(gg,N)
        pp=by.get((N**3,st,aa))
        if pp is None:
            pp=next((by[(w,st%w,aa)] for w in (N*N,N,1) if (w,st%w,aa) in by),ix)
            pp=np.asarray(pp)[np.linspace(0,len(pp)-1,min(8,len(pp)),dtype=int)]
        flat.extend(pp);off.append(len(flat))
    return np.array(flat,np.int32),np.array(off,np.int32)


@njit(cache=True)
def update(E,S,c,t,E0,S0,Pc,steps=8):
    return scalar(E,S,c,t,E0,S0,Pc,steps)


@njit(cache=True)
def raw_feasible(E,S,c,t,E0,S0,Pc):
    """Unclipped decreasing-cap high-power minimum; no hidden shortfall."""
    power=c/t
    if power<=Pc:return True
    cap=S0*E/E0;k=power/E0;rate=power-Pc;u=0.
    if k*cap>rate:u=min(t,np.log(k*cap/rate)/k)
    low=min(S-rate*t,cap-rate*t,cap*np.exp(-k*u)-rate*(t-u))
    return low>=-1e-10


@njit(cache=True)
def replay(new,h,terminal,cost,dt,fc,off,theta,kind):
    n=len(h);E0,S0,Pc=theta[:3];E=np.full(2,E0);S=np.full(2,S0)
    ep=np.zeros((n,2));sp=np.zeros((n,2));unmet=np.zeros((n,2),np.int8)
    for i in range(n):
        if new[i]:E[:]=E0;S[:]=S0
        ep[i]=E;sp[i]=S
        if terminal[i]:continue
        for p in range(2):
            if kind==2:
                lo,hi=off[i],off[i+1];step=dt[i]/(hi-lo)
                for j in range(lo,hi):
                    if not raw_feasible(E[p],S[p],fc[j,p],step,E0,S0,Pc):unmet[i,p]=1
                    E[p],S[p]=update(E[p],S[p],fc[j,p],step,E0,S0,Pc,1)
            else:
                if not raw_feasible(E[p],S[p],cost[i,p],dt[i],E0,S0,Pc):unmet[i,p]=1
                E[p],S[p]=update(E[p],S[p],cost[i,p],dt[i],E0,S0,Pc)
    return ep,sp,unmet


@njit(cache=True)
def sigmoid(x):
    if x>=0:return 1/(1+np.exp(-x))
    y=np.exp(x);return y/(1+y)


@njit(cache=True)
def calibration(base,h,sp,theta,flat,off,canonical):
    be,bf=theta[3:];S0=theta[1];la=np.empty(G);lb=np.empty(G)
    for g in range(G):
        if canonical[g]<g:
            la[g]=la[canonical[g]];lb[g]=lb[canonical[g]];continue
        for which in (0,1):
            lo=-100-be-bf;hi=100+be+bf
            target=base[g,which]
            for _ in range(36):
                x=(lo+hi)/2;total=0.
                for j in range(off[g],off[g+1]):
                    i=flat[j];hh=1-sp[i,h[i]]/S0;hr=1-sp[i,1-h[i]]/S0
                    weight=1. if which==0 else 1-sigmoid(la[g]+be*hh)
                    total+=weight*sigmoid(x+(be*hh if which==0 else bf*hr))
                if total/(off[g+1]-off[g])<target:lo=x
                else:hi=x
            if which==0:la[g]=(lo+hi)/2
            else:lb[g]=(lo+hi)/2
    return la,lb


@njit(cache=True)
def okdonor(i,z,k,E,S,theta,kind,donors,cost,dt,h,fc,off,physical=False):
    ix=donors[i,z,k];receiver=1-h[ix];E0,S0,Pc=theta[:3]
    if kind!=2:
        if physical:return raw_feasible(E,S,cost[ix,receiver],dt[ix],E0,S0,Pc)
        return max(cost[ix,receiver]-Pc*dt[ix],0.)<=S+1e-12
    if cost.shape[1]>2 and Pc>=cost[ix,receiver+2]:return True
    lo,hi=off[ix],off[ix+1];step=dt[ix]/(hi-lo)
    for j in range(lo,hi):
        if not raw_feasible(E,S,fc[j,receiver],step,E0,S0,Pc):return False
        E,S=update(E,S,fc[j,receiver],step,E0,S0,Pc,1)
    return True


@njit(cache=True)
def latent_fit(base,ep,sp,h,theta,kind,donors,cost,dt,fc,foff,flat,voff,canonical):
    latent=base[:,2:].copy();valid=True;k=donors.shape[-1]
    for g in range(G):
        if canonical[g]<g:
            latent[g]=latent[canonical[g]];continue
        for z in range(N):
            if base[g,z+2]==0:continue
            total=0.
            for j in range(voff[g],voff[g+1]):
                row=flat[j];r=1-h[row]
                for kk in range(k):total+=okdonor(g,z,kk,ep[row,r],sp[row,r],theta,kind,donors,cost,dt,h,fc,foff)
            mean=total/((voff[g+1]-voff[g])*k)
            if mean<=0:return latent,False
            latent[g,z]=base[g,z+2]/mean
        if latent[g].sum()>1-base[g,0]+1e-12:return latent,False
    return latent,valid


@njit(cache=True)
def prob_one(g,hitter,E,S,theta,model,kind,base,la,lb,latent,donors,cost,dt,h,fc,off,physical=False):
    p=base[g].copy()
    if model==1:
        e=sigmoid(la[g]+theta[3]*(1-S[hitter]/theta[1]));f=sigmoid(lb[g]+theta[4]*(1-S[1-hitter]/theta[1]))
        p[0]=e;p[1]=(1-e)*f
        p[2:]=base[g,2:]/base[g,2:].sum()*(1-e)*(1-f)
    elif model>=2:
        for z in range(N):
            if base[g,z+2]==0:continue
            r=0.
            for k in range(donors.shape[-1]):r+=okdonor(g,z,k,E[1-hitter],S[1-hitter],theta,kind,donors,cost,dt,h,fc,off,physical)
            p[z+2]=(base[g,z+2] if model==2 else latent[g,z])*r/donors.shape[-1]
        p[1]=1-p[0]-p[2:].sum()
    return p


@njit(cache=True)
def predict(rows,groups,h,ep,sp,theta,model,kind,base,la,lb,latent,donors,cost,dt,fc,off,physical=False):
    p=np.empty((len(rows),N+2))
    for j in range(len(rows)):
        i=rows[j];p[j]=prob_one(groups[i],h[i],ep[i],sp[i],theta,model,kind,base,la,lb,latent,donors,cost,dt,h,fc,off,physical)
    return p


@njit(cache=True)
def simulate(rows,groups,h,ep,sp,theta,model,kind,base,la,lb,latent,donors,cost,dt,fc,off,mc,seed,max_steps=256):
    lens=np.zeros((len(rows),mc),np.int16);wins=np.full((len(rows),mc),-1,np.int8)
    for n in range(len(rows)):
        row=rows[n]
        for rep in range(mc):
            g=groups[row];hitter=h[row];E=ep[row].copy();S=sp[row].copy()
            for t in range(max_steps):
                p=prob_one(g,hitter,E,S,theta,model,kind,base,la,lb,latent,donors,cost,dt,h,fc,off)
                if p.min() < -1e-10:break
                u=randu(seed,row,rep,t,1);acc=0.;outcome=len(p)-1
                for z in range(len(p)):
                    acc+=p[z]
                    if u<acc:outcome=z;break
                if outcome<2:
                    lens[n,rep]=t+1;wins[n,rep]=hitter if outcome==1 else 1-hitter;break
                z=outcome-2
                feasible=np.empty(donors.shape[-1],np.int32);nf=0
                for k in range(donors.shape[-1]):
                    if model<2 or okdonor(g,z,k,E[1-hitter],S[1-hitter],theta,kind,donors,cost,dt,h,fc,off):
                        feasible[nf]=k;nf+=1
                if nf==0:break
                k=feasible[int(randu(seed,row,rep,t,2)*nf)];ix=donors[g,z,k]
                if model:
                    for role in (0,1):
                        dst=hitter if role==0 else 1-hitter;src=h[ix] if role==0 else 1-h[ix]
                        if kind==2:
                            lo,hi=off[ix],off[ix+1];step=dt[ix]/(hi-lo)
                            for ff in range(lo,hi):E[dst],S[dst]=update(E[dst],S[dst],fc[ff,src],step,theta[0],theta[1],theta[2],1)
                        else:E[dst],S[dst]=update(E[dst],S[dst],cost[ix,src],dt[ix],theta[0],theta[1],theta[2])
                # g encodes previous three shots followed by the current shot.
                g=(g%(N**3))*N+z;hitter=1-hitter
    return lens,wins


def metrics(p,y,z,lens=None,wins=None,truth_length=None,truth_winner=None):
    if not np.isfinite(p).all() or (p< -1e-12).any() or not np.allclose(p.sum(1),1,atol=1e-9):raise ValueError('Invalid probability')
    ix=np.arange(len(p));agg=np.column_stack([p[:,:2],p[:,2:].sum(1)]);joint=np.where(y==2,z+2,y)
    with np.errstate(divide='ignore'):
        ss=dict(stroke_nll=-np.log(agg[ix,y]),joint_nll=-np.log(p[ix,joint]),stroke_brier=((agg-np.eye(3)[y])**2).sum(1))
    rr={}
    if lens is not None:
        if (wins<0).any():raise ValueError('Unterminated/invalid MC paths')
        m=lens.shape[1];x=np.sort(lens,axis=1);pa=(wins==0).mean(1)
        # Fair scores remove finite ensemble self-pair bias.
        rr=dict(crps=np.abs(x-truth_length[:,None]).mean(1)-(x*(2*np.arange(m)-m+1)).sum(1)/(m*(m-1)),winner_brier=(pa-(truth_winner==0))**2-pa*(1-pa)/(m-1),p_A=pa,pred_mean_length=lens.mean(1))
    summary={k:float(v.mean()) for k,v in {**ss,**rr}.items()}
    return summary,ss,rr


class Context:
    def __init__(self,d,frames,off,train,evalmask,kind=0,k=8,alpha=10.,prior=None,prior_strength=0.,control=None):
        self.d=d;self.train=np.asarray(train,bool);self.evalmask=np.asarray(evalmask,bool);self.kind=kind
        self.h=d.hitter.to_numpy(int);self.groups=d.group.to_numpy(int);self.terminal=d.terminal.to_numpy(bool)
        self.new=d.rally_id.ne(d.rally_id.shift()).to_numpy();self.dt=d.dt.fillna(1).to_numpy()
        self.base=fit_kernel(d,self.train,alpha,prior,prior_strength)
        self.donors,self.level,usable=donor_routes(d,self.train,k)
        self.flat,self.voff=visit_routes(d,self.train)
        self.cost=d[['cost0','cost1']].to_numpy().copy()
        self.frames=frames.copy();self.off=off
        self.imputed=np.zeros(len(d),bool);self.donor_source=np.full(len(d),-1,np.int32)
        # Imputation donors depend on train data, current/next shot, known duration.
        for i in np.flatnonzero(~d.observed_pair.to_numpy()&~self.terminal):
            g=self.groups[i] if self.groups[i]>=0 else max(0,int(d.action.iloc[i]))
            z=max(0,int(d.next_action.iloc[i]));pool=self.donors[g,z]
            source=int(pool[np.argmin(abs(self.dt[pool]-self.dt[i]))]);self.donor_source[i]=source
            src_h=self.h[source];dst_h=self.h[i]
            lo,hi=off[i:i+2];a,b=off[source:source+2]
            for role in (0,1):
                p=dst_h if role==0 else 1-dst_h;q=src_h if role==0 else 1-src_h
                # Keep observed player's cost if it is complete; no missing cost zero.
                if np.isfinite(self.cost[i,p]):continue
                self.cost[i,p]=self.cost[source,q]
                old=frames[a:b,q];cum=np.r_[0,np.cumsum(old)]
                vals=np.diff(np.interp(np.linspace(0,len(old),hi-lo+1),np.arange(len(old)+1),cum))
                self.frames[lo:hi,p]=vals
            self.imputed[i]=True
        if kind==0:self.cost,self.transfer_model=frozen_lookup(d)
        elif kind==3:self.cost,self.transfer_model=transfer(d,self.train)
        else:self.transfer_model=None
        if control is not None:
            good=np.flatnonzero(self.train&~self.terminal);a=d.action.to_numpy()
            original_cost=self.cost.copy()
            for i in np.flatnonzero(~self.terminal):
                if control=='conditional_donor':
                    g=self.groups[i] if self.groups[i]>=0 else max(0,int(a[i]));z=max(0,int(d.next_action.iloc[i]));pool=self.donors[g,z]
                    src=int(pool[np.argmin(abs(self.dt[pool]-self.dt[i]))])
                    for role in (0,1):
                        dst=self.h[i] if role==0 else 1-self.h[i];source=self.h[src] if role==0 else 1-self.h[src]
                        self.cost[i,dst]=original_cost[src,source]
                    continue
                pool=good[a[good]==a[i]] if control=='representative' else good
                if control=='representative' and self.groups[i]>=0:
                    exact=pool[self.groups[pool]==self.groups[i]]
                    if len(exact)>=3:pool=exact
                if len(pool)==0:pool=good
                for role in (0,1):
                    p=self.h[i] if role==0 else 1-self.h[i];q=np.where(self.h[pool]==0,role,1-role)
                    vals=self.cost[pool,q]
                    if control=='constant_power':self.cost[i,p]=np.mean(vals/self.dt[pool])*self.dt[i]
                    else:self.cost[i,p]=np.mean(vals)
        cont=~self.terminal
        if not np.isfinite(self.cost[cont]).all() or not np.isfinite(self.frames[np.repeat(cont,np.diff(off))]).all():raise ValueError('Unresolved history')
        self.rows=np.flatnonzero(self.evalmask & d.valid_event.to_numpy() & (d.action.to_numpy()<8) & ((d.event.to_numpy()!=2)|(d.next_action.to_numpy()<8)))
        starts=[]
        for rid,q in d.groupby('rally_id',sort=False):
            if len(q)<4 or q.winner.iloc[-1]<0 or not self.evalmask[q.index[0]]:continue
            i=q.index[3]
            if i in self.rows:starts.append(i)
        self.starts=np.array(starts,np.int32)
        self.scales=np.array([max(1.,np.median([self.cost[q.index[:-1]].sum()/2 for _,q in d[self.train].groupby('rally_id')])),max(1.,np.median(self.cost[self.train&cont])),max(1.,np.median((self.cost/self.dt[:,None])[self.train&cont]))])
        peaks=np.zeros((len(d),2))
        for i in np.flatnonzero(cont):
            lo,hi=off[i:i+2];peaks[i]=self.frames[lo:hi].max(0)*(hi-lo)/self.dt[i]
        self.cost=np.column_stack([self.cost,peaks])
        future_ids=np.unique(self.donors)
        self.maxpower=float(peaks[future_ids].max() if kind==2 else (self.cost[future_ids,:2]/self.dt[future_ids,None]).max())
        # Exact equivalence classes, not an approximation or visit subsample.
        unique={};canonical=[]
        for g in range(G):
            key=(self.base[g].tobytes(),self.donors[g].tobytes(),self.flat[self.voff[g]:self.voff[g+1]].tobytes())
            canonical.append(unique.setdefault(key,g))
        self.canonical=np.array(canonical,np.int32)

    def fit(self,theta,model):
        theta=np.r_[theta,np.zeros(max(0,5-len(theta)))].astype(float)
        ep,sp,unmet=replay(self.new,self.h,self.terminal,self.cost,self.dt,self.frames,self.off,theta,self.kind)
        la=np.zeros(G);lb=la.copy();latent=self.base[:,2:].copy()
        if model==1:la,lb=calibration(self.base,self.h,sp,theta,self.flat,self.voff,self.canonical)
        if model==3 and theta[2]<self.maxpower:
            latent,valid=latent_fit(self.base,ep,sp,self.h,theta,self.kind,self.donors,self.cost,self.dt,self.frames,self.off,self.flat,self.voff,self.canonical)
            if not valid:raise ValueError('Calibrated invalid latent WLQ')
        return theta,ep,sp,la,lb,latent,unmet

    def evaluate(self,theta,model,mc=0,seed=1901,starts=None,details=False,physical=False):
        theta,ep,sp,la,lb,latent,unmet=self.fit(theta,model)
        active=0 if model>=2 and theta[2]>=self.maxpower else model
        p=predict(self.rows,self.groups,self.h,ep,sp,theta,active,self.kind,self.base,la,lb,latent,self.donors,self.cost,self.dt,self.frames,self.off,physical)
        starts=self.starts if starts is None else starts
        lens=wins=None
        if mc:
            lens,wins=simulate(starts,self.groups,self.h,ep,sp,theta,active,self.kind,self.base,la,lb,latent,self.donors,self.cost,self.dt,self.frames,self.off,mc,seed)
        m,ss,rr=metrics(p,self.d.event.to_numpy(int)[self.rows],self.d.next_action.to_numpy(int)[self.rows],lens,wins,self.d.n_hits.to_numpy(int)[starts]-3,self.d.winner.to_numpy(int)[starts])
        if details:return m,ss,rr,p,lens,wins,(ep,sp,unmet)
        return m
