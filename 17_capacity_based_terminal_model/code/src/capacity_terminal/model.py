"""Capacity replacement, chronological replay and actual-interval timing audit."""
from dataclasses import dataclass,asdict
import numpy as np
from numba import njit
from scipy.special import ndtr
from . import RALLY

@dataclass(frozen=True)
class Parameters:
    E0:float
    S0:float
    tau:float
    floor:float=.25
    variant:str='long_short'

def ceiling(E,p):
    return p.S0*(p.floor+(1-p.floor)*np.clip(np.asarray(E)/p.E0,0,1)) if p.variant=='long_short' else np.zeros_like(np.asarray(E),dtype=float)+p.S0

def advance(E,S,cL,B,dt,p):
    available=np.minimum(S,ceiling(E,p));ok=B<=available
    en=np.maximum(0,E-cL);cap=ceiling(en,p)
    spent=np.minimum(cap,np.maximum(0,available-B))
    sn=np.zeros_like(spent)+p.S0 if p.variant=='static' else spent if p.variant=='no_recovery' else cap-(cap-spent)*np.exp(-dt/p.tau)
    return en,sn,ok

def replacement(L,pjoint,demand,S):
    """Finite joint quadrature; equality succeeds; W0 is absent."""
    feasible=np.asarray(demand)<=S
    q=(1-L)*np.asarray(pjoint)*feasible
    w=(1-L)*np.asarray(pjoint)[~feasible].sum()
    return w,L,q

@njit(cache=True)
def replay_arrays(new,h,cL,B,shot,dt,valid,E0,S0,tau,floor,variant,initial=1.):
    n=len(h);Es=np.empty((n,2));Ss=np.empty((n,2));margin=np.full(n,np.nan)
    E=np.ones(2)*E0;S=np.ones(2)*S0*initial
    for i in range(n):
        if new[i]:E[:]=E0;S[:]=S0*initial
        Es[i]=E;Ss[i]=S
        if valid[i]:
            # Current receiver demand checked before any future recovery.
            r=1-h[i];cap=S0*(floor+(1-floor)*E[r]/E0) if variant==3 else S0
            margin[i]=min(S[r],cap)-B[i,r]
        E=np.maximum(0,E-shot[i])
        if not valid[i]:continue
        for a in range(2):
            E[a]=max(0,E[a]-cL[i,a]);cap=S0*(floor+(1-floor)*E[a]/E0) if variant==3 else S0
            after=min(cap,max(0,S[a]-B[i,a]))
            if variant==0:S[a]=S0
            elif variant==1:S[a]=after
            else:S[a]=cap-(cap-after)*np.exp(-dt[i]/tau)
    return Es,Ss,margin

def arrays(f,method='common',Bscale=1.,shotcost=True):
    h=f.hitter.map({'A':0,'B':1}).to_numpy(int);ha=h==0
    br=f.B_req.to_numpy();bh=f.B_req_H.to_numpy();lr=f.L_req.to_numpy()*19.985;lh=f.cL_req_H.to_numpy();dt=f.dt_req.to_numpy(copy=True)
    if method in ['mean','median','q10','q25','q75','q90','q95']:
        br=f['donor_B_'+('mean' if method=='mean' else 'median' if method=='median' else method)].to_numpy()
    if method=='coordinate':br=f['coordinate_B_reach_0.5'].fillna(f.B_req).to_numpy();lr=f.coordinate_L.fillna(f.L_req).to_numpy()*19.985
    b=np.column_stack([np.where(ha,bh,br),np.where(ha,br,bh)])*Bscale
    l=np.column_stack([np.where(ha,lh,lr),np.where(ha,lr,lh)])
    # Unsupported opening services use existing observation-assisted values, flagged.
    for a,p in enumerate(['A','B']):
        missing=~np.isfinite(b[:,a]);b[missing,a]=f.loc[missing,'B_'+p].to_numpy()*Bscale
        missing=~np.isfinite(l[:,a]);l[missing,a]=f.loc[missing,'cL_'+p].to_numpy()
    missing=~np.isfinite(dt);dt[missing]=f.loc[missing,'dt'].to_numpy()
    if method=='observed_assisted':
        use=f.interval_valid.to_numpy();b[use]=f.loc[use,['B_A','B_B']].to_numpy()*Bscale
        l[use]=f.loc[use,['cL_A','cL_B']].to_numpy();dt[use]=f.loc[use,'dt']
    valid=f.valid.to_numpy()&f['class'].isin(['C','U']).to_numpy()&np.isfinite(b).all(1)&np.isfinite(l).all(1)&np.isfinite(dt)&(dt>0)
    new=f[RALLY].ne(f[RALLY].shift()).any(axis=1).to_numpy()
    sw=f[['cshot_A','cshot_B']].to_numpy() if shotcost else np.zeros_like(b)
    return new,h,np.nan_to_num(l),np.nan_to_num(b),sw,np.nan_to_num(dt),valid

def replay(f,p,method='common',**kwargs):
    initial=kwargs.pop('initial',1.)
    aa=arrays(f,method,**kwargs)
    E,S,m=replay_arrays(*aa,p.E0,p.S0,p.tau,p.floor,['static','no_recovery','recovery','long_short'].index(p.variant),initial)
    return E,S,m,aa

def valid_destinations(f,na=8,alpha=50.):
    """Hierarchy on valid C+U endpoints, independent of current receiver capacity."""
    tr=f[f.split.eq('train')&f.eligible&f.action.ge(0)&f['class'].isin(['C','U'])&f.next_zone.between(1,16)]
    state=tr.state.to_numpy(int);a=tr.action.to_numpy(int);j=tr.next_zone.to_numpy(int)-1
    old=None
    for depth in range(4):
        n=16**depth;c=np.zeros((n,na,16));np.add.at(c,(state%n,a,j),1)
        old=(c+.5)/(c.sum(2,keepdims=True)+8) if depth==0 else (c+alpha*old[np.arange(n)%(n//16)])/(c.sum(2,keepdims=True)+alpha)
    return old

class DemandCDF:
    """Precomputed mixture CDF; survival evaluated directly to preserve tiny W."""
    def __init__(self,loads,sigma,points=1536):
        self.loads=loads;self.sigma=sigma
        self.loggrid=np.linspace(np.log(loads[...,3].min())-12*sigma,np.log(loads[...,3].max())+12*sigma,points)
        mu=np.log(loads[...,3])-.5*sigma*sigma
        self.cdf=np.empty(loads.shape[:3]+(points,));self.sf=np.empty_like(self.cdf)
        for start in range(0,points,64):
            x=(self.loggrid[start:start+64][None,None,None,None,:]-mu[...,None])/sigma
            self.cdf[...,start:start+64]=ndtr(x).mean(3);self.sf[...,start:start+64]=ndtr(-x).mean(3)
    def evaluate(self,z,a,S):
        logS=np.log(np.maximum(S,1e-300));x=(logS-self.loggrid[0])/(self.loggrid[-1]-self.loggrid[0])*(len(self.loggrid)-1)
        k=np.clip(x.astype(int),0,len(self.loggrid)-2);w=np.clip(x-k,0,1)
        j=np.arange(16)[None,:];ix=(z[:,None],a[:,None],j,k[:,None])
        ix1=(z[:,None],a[:,None],j,k[:,None]+1)
        c=self.cdf[ix]*(1-w[:,None])+self.cdf[ix1]*w[:,None]
        s=self.sf[ix]*(1-w[:,None])+self.sf[ix1]*w[:,None]
        zero=S<=0;c[zero]=0;s[zero]=1
        return c,s

def probabilities(f,base,dest,cdf,S,model='replace'):
    h=f.hitter.map({'A':0,'B':1}).to_numpy(int);sr=S[np.arange(len(f)),1-h]
    z=np.clip(f.z3.to_numpy(int)-1,0,15);a=np.maximum(f.action.to_numpy(int),0)
    state=np.clip(f.state.to_numpy(int),0,4095);c,s=cdf.evaluate(z,a,sr)
    L,W,C=base.T
    if model=='replace':q=(1-L[:,None])*dest[state,a]*c;w=(1-L)*np.sum(dest[state,a]*s,axis=1)
    else:q=C[:,None]*dest[state,a]*c;w=W+C*np.sum(dest[state,a]*s,axis=1)
    return np.column_stack([L,w,q.sum(1)]),q

def classification(y,margin):
    from sklearn.metrics import roc_auc_score
    pred=margin<0;tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&~y).sum())
    tpr=tp/(tp+fn) if tp+fn else np.nan;tnr=tn/(tn+fp) if tn+fp else np.nan
    return dict(n=len(y),tp=tp,fp=fp,fn=fn,tn=tn,sensitivity=tpr,specificity=tnr,balanced_accuracy=(tpr+tnr)/2,
      precision=tp/(tp+fp) if tp+fp else 0.,recall=tpr,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
      roc_auc=float(roc_auc_score(y,-margin)) if len(np.unique(y))>1 else np.nan)

def timing_rows(f,margin,valid,model,method):
    rows=[]
    for key,g in f.groupby(RALLY,sort=False):
        ix=g.index.to_numpy();last=g.iloc[-1];bad=ix[valid[ix]&(margin[ix]<0)]
        first=int(f.loc[bad[0],'stroke_no']) if len(bad) else None;T=int(last.stroke_no)
        available=bool(valid[ix[-1]])
        rows.append(dict(model=model,method=method,**dict(zip(RALLY,key)),split=last.split,terminal_class=last['class'],T=T,
          estimated=available,first_deficit=first,error=first-T if first is not None else None,
          exact=available and first==T,early=first is not None and first<T,
          one_early=first==T-1,two_within_early=first is not None and 0<=T-first<=2,
          missed=available and first is None,terminal_deficit=available and margin[ix[-1]]<0,
          shot=last.shot_type_standardized,player=last.receiver))
    return rows
