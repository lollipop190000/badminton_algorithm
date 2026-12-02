"""Auxiliary constant-intensity continuous-time solution, not main discrete rule."""
import numpy as np


def simultaneous(S,cap,work,dt,tau,rho=1.):
    if min(S,cap,work,dt)<0 or tau<=0 or not 0<=rho<=1:
        raise ValueError('Invalid continuous-time input')
    if dt==0:return max(0.,S-work),work<=S
    if rho==0:end=S-work
    else:
        rate=work/dt;equilibrium=cap-rate*tau/rho
        end=equilibrium+(S-equilibrium)*np.exp(-rho*dt/tau)
    # Constant coefficients imply monotonic S; endpoint and start bound path.
    feasible=min(S,end)>=0
    return float(np.clip(end,0,cap)),bool(feasible)
