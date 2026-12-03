"""Research 18 numerical core. Costs are frozen M3 proxies, not physiology."""
import numpy as np
from scipy.special import expit, logit


def advance(E, S, cost, dt, E0, S0, Pc, steps=32):
    """Constant mean power; moving cap; projected exponential midpoint steps.

    Costs include the frozen table's swing contribution, once per interval.
    High-power branch handles intermediate contact with the moving cap exactly.
    Low-power branch converges as steps increases (not claimed exact).
    """
    E, S, c, t = np.broadcast_arrays(*[np.asarray(x, float) for x in (E, S, cost, dt)])
    if not all(np.isfinite(x).all() for x in (E,S,c,t)) or not all(np.isfinite([E0,S0,Pc])):
        raise ValueError('Nonfinite input')
    if E0 <= 0 or S0 <= 0 or Pc < 0 or steps < 1 or int(steps) != steps:
        raise ValueError('Invalid parameters')
    M = S0*(E/E0)
    if np.any((E<0)|(E>E0)|(S<0)|(S>M+1e-12)|(c<0)|(t<=0)):
        raise ValueError('Invalid state or interval')
    P = c/t
    k = P/E0
    end_E = E*np.exp(-c/E0)
    end_M = S0*(end_E/E0)
    d = np.maximum(P-Pc,0)
    # min over u in [0,t] of M*exp(-k*u)-d*(t-u)
    with np.errstate(divide='ignore',invalid='ignore'):
        u = np.clip(np.log(k*M/d)/k,0,t)
    u = np.where((d>0)&(k*M>d),u,0.)
    upper = np.minimum(M-d*t, end_M)
    upper = np.minimum(upper, M*np.exp(-k*u)-d*(t-u))
    high = np.maximum(0,np.minimum(S-d*t,upper))
    # For P=Pc, only the shrinking cap matters.
    high = np.where(d==0,np.minimum(S,end_M),high)
    low = S.copy()
    b = np.maximum(Pc-P,0)
    h = t/steps
    for n in range(steps):
        midpoint = M*np.exp(-k*h*(n+.5))
        cap_end = M*np.exp(-k*h*(n+1))
        with np.errstate(divide='ignore',invalid='ignore'):
            weight = -np.expm1(-np.divide(b*h,midpoint,out=np.zeros_like(midpoint),where=midpoint>0))
        low = np.minimum(cap_end,np.maximum(0,low+(midpoint-low)*weight))
    return end_E, np.where(P>=Pc,high,low)


def demand(cost, dt, Pc):
    c,t=np.broadcast_arrays(np.asarray(cost,float),np.asarray(dt,float))
    if Pc<0 or not np.isfinite(Pc) or np.any(~np.isfinite(c)|~np.isfinite(t)|(c<0)|(t<=0)):
        raise ValueError('Invalid demand input')
    return np.maximum(c-Pc*t,0)


def feasible(cost, times, S, Pc):
    """Last axis is the empirical, equally weighted time donor distribution."""
    return demand(np.asarray(cost)[...,None],times,Pc)<=np.asarray(S)[...,None]


def success_time(times, ok, uniform):
    """Use the same donor distribution conditioned on a successful transition."""
    t=np.asarray(times,float)[np.asarray(ok,bool)]
    if not len(t) or not 0<=uniform<1:
        raise ValueError('No successful donor or invalid random uniform')
    return t[int(uniform*len(t))]


def check(p):
    p=np.asarray(p,float)
    if p.ndim<1 or p.shape[-1]<3 or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(-1),1,rtol=0,atol=1e-10):
        raise ValueError('Invalid WLQ probability vector')
    return p


def additional(base,r):
    """Probability order L,W,Q_1,...; receiver feasibility r per edge."""
    base=check(base); r=np.asarray(r,float)
    if r.shape!=base[...,2:].shape or np.any(~np.isfinite(r)|(r<0)|(r>1)):
        raise ValueError('Invalid feasibility')
    q=base[...,2:]*r
    return check(np.concatenate([base[...,:1],(1-base[...,0]-q.sum(-1))[...,None],q],axis=-1))


def calibrated(base, r, mean_r):
    """Raise on invalid latent probabilities; never clip or renormalize."""
    base=check(base); r=np.asarray(r,float); mean_r=np.asarray(mean_r,float)
    if mean_r.shape!=base[...,2:].shape or r.shape!=mean_r.shape or np.any(~np.isfinite(r)|~np.isfinite(mean_r)|(r<0)|(r>1)|(mean_r<0)|(mean_r>1)):
        raise ValueError('Invalid feasibility')
    q0=base[...,2:]
    if np.any((q0>0)&(mean_r<=0)):
        raise ValueError('Positive edge with zero mean feasibility')
    b=np.divide(q0,mean_r,out=np.zeros_like(q0),where=mean_r>0)
    wother=1-base[...,0]-b.sum(-1)
    if np.any(wother < -1e-12):
        raise ValueError('Latent transition mass exceeds available mass')
    q=b*r
    w=wother+(b*(1-r)).sum(-1)
    return check(np.concatenate([base[...,:1],w[...,None],q],axis=-1))


def intercept(target, offsets, weights=None):
    """Solve mean(weight*sigmoid(intercept+offset))=target by bisection."""
    x=np.asarray(offsets,float); w=np.ones_like(x) if weights is None else np.asarray(weights,float)
    if x.size==0 or w.shape!=x.shape or np.any(~np.isfinite(x)|~np.isfinite(w)|(w<0)) or target<0 or target>w.mean()+1e-12:
        raise ValueError('Unidentifiable calibration')
    if target==0:return -np.inf
    if target>=w.mean():return np.inf
    lo=-max(50.,float(np.max(x))+50.); hi=max(50.,-float(np.min(x))+50.)
    for _ in range(80):
        mid=(lo+hi)/2
        if np.mean(w*expit(mid+x))<target:lo=mid
        else:hi=mid
    return (lo+hi)/2


def fit_logistic_group(base,hH,hR,beta_e,beta_f):
    """Absolute calibrated logits for one state/action; train visits only."""
    base=check(base); hH=np.asarray(hH,float); hR=np.asarray(hR,float)
    if base.ndim!=1 or hH.shape!=hR.shape or min(beta_e,beta_f)<0:
        raise ValueError('Invalid group or sensitivity')
    a=intercept(base[0],beta_e*hH)
    e=expit(a+beta_e*hH)
    b=intercept(base[1],beta_f*hR,1-e)
    return a,b


def logistic(base,hH,hR,beta_e,beta_f,a,b):
    """a,b are absolute logits (baseline logit plus calibrated offset)."""
    base=check(base); e=expit(a+beta_e*np.asarray(hH)); f=expit(b+beta_f*np.asarray(hR))
    L,W=e,(1-e)*f
    q0=base[...,2:]; mass=q0.sum(-1,keepdims=True)
    q=np.divide(q0,mass,out=np.zeros_like(q0),where=mass>0)*((1-e)*(1-f))[...,None]
    return check(np.concatenate([L[...,None],W[...,None],q],axis=-1))


def scores(prob, event, edge):
    """event: L=0 W=1 C=2; edge zero-based for C only. No NLL floor."""
    p=check(prob); y=np.asarray(event,int); j=np.asarray(edge,int)
    if p.ndim!=2 or y.shape!=(len(p),) or j.shape!=y.shape or np.any((y<0)|(y>2)) or np.any((y==2)&((j<0)|(j>=p.shape[1]-2))):
        raise ValueError('Invalid evaluation rows')
    agg=np.column_stack([p[:,:2],p[:,2:].sum(-1)])
    ix=np.arange(len(p)); joint=np.where(y==2,j+2,y)
    with np.errstate(divide='ignore'):
        return dict(stroke_nll=float(-np.log(agg[ix,y]).mean()),joint_nll=float(-np.log(p[ix,joint]).mean()),stroke_brier=float(np.square(agg-np.eye(3)[y]).sum(-1).mean()))


def crps_samples(samples, observed):
    """Empirical CRPS, includes self-pairs; O(M log M), one rally per row."""
    x=np.sort(np.asarray(samples,float),axis=-1); y=np.asarray(observed,float)
    m=x.shape[-1]
    if m<1:raise ValueError('Empty simulations')
    return np.mean(abs(x-y[...,None]),axis=-1)-np.sum(x*(2*np.arange(m)-m+1),axis=-1)/m**2
