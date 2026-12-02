"""Recoverable movement-capacity proxies. No resource-exhaustion terminal rule.

B is the original kinematic numerator correction, in equivalent metres. It is
never computed as normalized M3 minus M0. These states are not measured ATP/PCr.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Parameters:
    E0: float
    S0: float
    tau: float
    floor: float = .25
    variant: str = 'long_short'
    intensity_scale: float = 0.
    ceiling_power: float = 1.

    def __post_init__(self):
        if self.E0 <= 0 or self.S0 <= 0 or self.tau <= 0:
            raise ValueError('Positive E0, S0 and tau required')
        if not 0 <= self.floor <= 1:
            raise ValueError('Ceiling floor must be in [0,1]')
        if self.variant not in ('static','no_recovery','recovery','long_short'):
            raise ValueError('Unknown capacity variant')
        if self.ceiling_power <= 0 or self.intensity_scale < 0:
            raise ValueError('Positive ceiling power and nonnegative intensity scale required')


def ceiling(e, p):
    if p.variant != 'long_short':
        return np.zeros_like(np.asarray(e), dtype=float) + p.S0
    return p.S0 * (p.floor + (1-p.floor)*np.clip(np.asarray(e)/p.E0,0,1)**p.ceiling_power)


def advance(E, S, cL, cS, dt, p):
    """Check demand NOW; pay completed load; recover over following interval.

    A failed demand is returned as infeasible. The clipped teacher-forced
    continuation is a diagnostic path only, never a successful simulated return.
    Caller handles receiver failure; preparatory hitter movement is not a loss.
    """
    E,S,cL,cS,dt=np.broadcast_arrays(E,S,cL,cS,dt)
    if np.any(cL<0) or np.any(cS<0) or np.any(dt<0):
        raise ValueError('Negative load/time')
    available=np.minimum(S,ceiling(E,p))
    feasible=cS <= available
    margin=available-cS
    En=np.maximum(0,E-cL)
    if p.variant=='static':
        return En, np.zeros_like(S)+p.S0, feasible, margin
    cap=ceiling(En,p)
    spent=np.minimum(np.maximum(0,available-cS),cap)
    rho=1. if p.intensity_scale<=0 else 1/(1+(cS/np.maximum(dt,1e-12))/p.intensity_scale)
    Sn=spent if p.variant=='no_recovery' else cap-(cap-spent)*np.exp(-rho*dt/p.tau)
    return En,np.clip(Sn,0,cap),feasible,margin


def kernel(W,L,Q,demand,available,hitter_shift=0.,receiver_shift=0.):
    """C and fixed-terminal-mass D; Q is already action conditional.

    Shift changes terminal W:L odds. receiver_shift is only for the raw
    double-counting diagnostic, and is zero in D1. Deterministic each draw.
    """
    Q=np.asarray(Q,float); feasible=np.asarray(demand)<=available
    if not np.isclose(W+L+Q.sum(),1,atol=1e-10):
        raise ValueError('Input probability mass')
    if hitter_shift!=0 or receiver_shift!=0:
        T=W+L
        if T>0 and W>0 and L>0:
            z=np.log(W/L)-hitter_shift+receiver_shift
            W=T/(1+np.exp(np.clip(-z,-700,700)));L=T-W
    moved=float(Q[~feasible].sum())
    return W+moved,L,Q*feasible,moved


def calibrated_base(Wobs,Lobs,Qobs,rbar):
    """Algebraic deconvolution; does not identify causal fatigue.

    Same observed probabilities are compatible with every feasible rbar,
    showing baseline/return-capacity confounding rather than fitting it away.
    """
    if not 0<rbar<=1:
        raise ValueError('rbar must be positive and <=1')
    q=Qobs/rbar;w=Wobs-Qobs*(1-rbar)/rbar
    if w < -1e-12:
        raise ValueError('Incompatible average feasibility')
    return max(0.,w),Lobs,q
