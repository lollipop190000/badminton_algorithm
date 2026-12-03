"""Study 17: capacity-generated return failure and nonuniform Bellman grids."""
from pathlib import Path
import hashlib, json

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'PUBLICATION_MANIFEST.json').exists())
TOPIC = ROOT/'17_capacity_based_terminal_model'
PRIOR = ROOT/'16_recoverable_movement_capacity/results/runs/20261202-capacity-v2'
ENERGY = ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon'
NATURAL = ROOT/'15_fatigue_natural_transition/results/runs/20261201-natural-v3'
KEY = ['match_id','set_id','rally_id','stroke_no']
RALLY = KEY[:3]

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write_json(p,data):
    def clean(x):
        import numpy as np
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,np.ndarray):return clean(x.tolist())
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x):return str(x)
        return x
    p.write_text(json.dumps(clean(data),ensure_ascii=False,indent=2)+'\n')
