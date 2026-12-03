"""Independent moving-obstacle solver. No stage1/core numerical code reused.

For depletion, a scalar constrained minimization enforces every intermediate
upper obstacle. For recovery, DOP853 integrates the interior ODE up to first
contact, then follows the shrinking obstacle. Integration uses normalized time.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

def reference(E,S,c,t,E0,S0,Pc):
    x=E/E0; s=S/S0; a=c/E0; b=(Pc*t-c)/S0
    cap=lambda u:x*np.exp(-a*u)
    if b<=0:
        # Reflection can only remove resource: minimize admissible final budgets.
        bound=lambda u:cap(u)+b*(1-u)
        opt=minimize_scalar(bound,bounds=(0,1),method='bounded',options={'xatol':1e-14})
        raw=min(s+b,bound(0),bound(1),opt.fun)
        return E*np.exp(-a),S0*max(0,raw),raw>=-1e-12
    if a==0:
        sn=x-(x-s)*np.exp(-b/x) if x else 0.
        return E,S0*sn,True
    if x==0 or s>=x-1e-14: return E*np.exp(-a),S0*cap(1),True
    def rhs(u,v):return [b*(1-v[0]/max(cap(u),1e-300))]
    def contact(u,v):return cap(u)-v[0]
    contact.terminal=True;contact.direction=-1
    sol=solve_ivp(rhs,(0,1),[s],method='DOP853',events=contact,rtol=2e-11,atol=2e-13,max_step=.02)
    if not sol.success:raise RuntimeError(sol.message)
    sn=cap(1) if len(sol.t_events[0]) else min(cap(1),sol.y[0,-1])
    return E*np.exp(-a),S0*max(0,sn),True

def path_feasible(E,S,c,t,E0,S0,Pc):return reference(E,S,c,t,E0,S0,Pc)[2]
