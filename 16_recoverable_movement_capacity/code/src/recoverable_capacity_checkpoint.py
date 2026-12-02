"""Core contracts retained from interrupted research16; not the full local pipeline."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Parameters:
    E0: float
    S0: float
    tau: float
    floor: float = .25
    variant: str = "long_short"
    intensity_scale: float = 0.
    def __post_init__(self):
        if min(self.E0,self.S0,self.tau)<=0: raise ValueError("Positive E0/S0/tau required")
        if not 0<=self.floor<=1: raise ValueError("Ceiling floor outside [0,1]")
        if self.variant not in ("static","no_recovery","recovery","long_short"): raise ValueError("Unknown variant")

def ceiling(e,p):
    if p.variant!="long_short": return np.zeros_like(np.asarray(e),dtype=float)+p.S0
    return p.S0*(p.floor+(1-p.floor)*np.clip(np.asarray(e)/p.E0,0,1))

def advance(E,S,cL,cS,dt,p):
    """Check demand before recovery; clipping after infeasibility is diagnostic only."""
    E,S,cL,cS,dt=np.broadcast_arrays(E,S,cL,cS,dt)
    if np.any(cL<0) or np.any(cS<0) or np.any(dt<0): raise ValueError("Negative load/time")
    available=np.minimum(S,ceiling(E,p))
    feasible=cS<=available
    margin=available-cS
    En=np.maximum(0,E-cL)
    if p.variant=="static": return En,np.zeros_like(S)+p.S0,feasible,margin
    cap=ceiling(En,p)
    spent=np.minimum(np.maximum(0,available-cS),cap)
    rho=1. if p.intensity_scale<=0 else 1/(1+(cS/np.maximum(dt,1e-12))/p.intensity_scale)
    Sn=spent if p.variant=="no_recovery" else cap-(cap-spent)*np.exp(-rho*dt/p.tau)
    return En,np.clip(Sn,0,cap),feasible,margin

def kernel(W,L,Q,demand,available,hitter_shift=0.,receiver_shift=0.):
    Q=np.asarray(Q,float)
    feasible=np.asarray(demand)<=available
    if not np.isclose(W+L+Q.sum(),1,atol=1e-10): raise ValueError("Input probability mass")
    if hitter_shift!=0 or receiver_shift!=0:
        T=W+L
        if T>0 and W>0 and L>0:
            z=np.log(W/L)-hitter_shift+receiver_shift
            W=T/(1+np.exp(np.clip(-z,-700,700)))
            L=T-W
    moved=float(Q[~feasible].sum())
    return W+moved,L,Q*feasible,moved

def calibrated_base(Wobs,Lobs,Qobs,rbar):
    """Observationally identical family; not identified causal fatigue."""
    if not 0<rbar<=1: raise ValueError("Invalid average feasibility")
    q=Qobs/rbar
    w=Wobs-Qobs*(1-rbar)/rbar
    if w < -1e-12: raise ValueError("Incompatible feasibility")
    return max(0.,w),Lobs,q

def classify_terminal(terminal,hitter,winner,raw_reason,category):
    if not terminal: return "C"
    raw="" if raw_reason is None else str(raw_reason)
    reason="" if category is None else str(category).lower()
    won=hitter==winner
    if any(s in raw for s in ("誤判","判斷失誤")) or "misjudg" in reason: return "M"
    natural=any(s in reason for s in ("out","net","fault")) or any(s in raw for s in ("出界","掛網","未過網","犯規"))
    landing=any(s in reason for s in ("land","winner")) or "落地" in raw
    if natural and not won: return "L"
    if landing and won: return "U"
    return "X"
