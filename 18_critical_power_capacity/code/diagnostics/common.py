"""Read-only adapters to the frozen study; all new artifacts are run-local."""
import sys, json, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

TOP = Path(__file__).resolve().parents[2]
ROOT = TOP.parent
sys.path.insert(0, str(TOP))
from stage1 import scalar, G, KEY, replay, logits, rrows, means
from stage2 import Experiment, MODELS, paired_bootstrap, simulate
from core import scores, crps_samples

SEED = 20261203
def dump(path, obj):
    def convert(v):
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.floating,)): return float(v) if np.isfinite(v) else None
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=convert, allow_nan=False)+'\n')
    tmp.replace(path)

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def resume_token(phase,source,inputs,out):
    value=dict(source=source,inputs=sorted(inputs,key=lambda x:x['path']))
    if phase=='report':
        names=['F_synthetic_recovery.json','G_synthetic_power.csv','F_profiles.csv','B_cost_controls.csv',
               'D_valid_parameter_region.csv','D_probability_changes.csv','C_saturation.csv','A_numerical.json',
               'A_index_and_order.json','E_next_state_action.csv','E_next_shot_clock_control.csv','E_flexible_links.csv',
               'E_alternative_link.csv','H_mc_convergence.csv','H_mc_paired.csv','A_integration_metric_sensitivity.csv']
        value['artifacts']={name:digest(out/name) for name in names}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def frozen(): return json.loads((TOP/'results/stage2-20261203/FROZEN.json').read_text())
def summary(x):
    x=np.asarray(x).ravel();x=x[np.isfinite(x)]
    if not len(x):return {'n':0}
    return dict(n=len(x),mean=x.mean(),sd=x.std(),min=x.min(),max=x.max(),
                **{'p'+str(k):np.percentile(x,k) for k in (1,5,25,50,75,95,99)})
def aggregate(p):return np.column_stack([p[:,:2],p[:,2:].sum(1)])
def nll_rows(p,y):return -np.log(np.maximum(aggregate(p)[np.arange(len(y)),y],1e-300))

@njit(cache=True)
def trajectory(new,c,dt,valid,E0,S0,Pc,steps=32,mode=0):
    """Pre-event state; mode 0 delegates unchanged to the original scalar solver.

    modes 1..5: long only, short only, no long decay, no recovery,
    direct-cost plus independent exponential recovery (no CP threshold).
    """
    E=np.full(2,E0);S=np.full(2,S0)
    es=np.empty((len(c),2));ss=es.copy()
    for i in range(len(c)):
        if new[i]: E[:]=E0;S[:]=S0
        es[i]=E;ss[i]=S
        if valid[i]:
            for p in range(2):
                if mode==1:
                    E[p]*=np.exp(-c[i,p]/E0);S[p]=S0*E[p]/E0
                elif mode in (2,3):
                    _,S[p]=scalar(E0,S[p],c[i,p],dt[i],E0,S0,Pc,steps)
                    E[p]=E0
                elif mode==4:
                    E[p]*=np.exp(-c[i,p]/E0)
                    S[p]=max(0.,min(S0*E[p]/E0,S[p]-max(c[i,p]-Pc*dt[i],0)))
                elif mode==5:
                    E[p]*=np.exp(-c[i,p]/E0);cap=S0*E[p]/E0
                    # Diagnose an explicitly different model: direct cost then recovery.
                    S[p]=min(cap,cap-(cap-max(0.,S[p]-c[i,p]))*np.exp(-Pc*dt[i]/S0))
                else:E[p],S[p]=scalar(E[p],S[p],c[i,p],dt[i],E0,S0,Pc,steps)
    return es,ss

def context(inputs):
    ex=Experiment(Path(inputs),32)
    return ex
