"""Supplementary prespecified structural questions; never select fitted parameters.

The primary 192-candidate search remains unchanged. New assumption sweeps are
labeled descriptive, not physiological uncertainty intervals.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'PUBLICATION_MANIFEST.json').exists())
sys.path.insert(0,str(ROOT/'16_recoverable_movement_capacity/code/src'))
from data_audit import TOPIC,write_json
from capacity import Parameters
from policy import reduced_kernel,transitions,solve,starts,start_value


def run(source,out):
    out.mkdir(exist_ok=True,parents=True)
    f=pd.read_parquet(source/'stroke_loads.parquet');scale=json.loads((source/'training_scales.json').read_text());protocol=json.loads((TOPIC/'code/configs/protocol.json').read_text());cfg=protocol['scenario_default']
    p=Parameters(scale['Eunit']*cfg['E0_multiple'],scale['Sunit']*cfg['S0_multiple'],cfg['tau'])
    k=reduced_kernel(f[f.eligible&f.split.eq('train')],1,minimum=protocol['support_minimum']);loads=np.load(source/'donor_kernel.npz')['loads']
    shotcost=pd.read_csv(ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon/shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy()
    ne,ns=protocol['energy_grid_points'],protocol['short_grid_points'];arc=np.load(source/'policy_grid_depth1.npz');base=arc['C_raw_Bellman']
    train=f[f.eligible&f.split.eq('train')&f.interval_valid];intensity=float((train.B_R/train.dt).median())
    specs=[('ceiling_power',v,Parameters(p.E0,p.S0,p.tau,ceiling_power=v),1.,0.,1.) for v in [.5,2.]]
    specs += [('intensity_scale',intensity*factor,Parameters(p.E0,p.S0,p.tau,intensity_scale=intensity*factor),1.,0.,1.) for factor in [.5,1.,2.]]
    specs += [('B_scale_assumption',v,p,v,0.,1.) for v in [.75,1.25]]
    specs += [('D_beta',v,p,1.,v,1.) for v in protocol['d_hitter_beta_grid']]
    rows=[]
    for var,setting,pp,bscale,beta,initial in specs:
        marker=out/f'sensitivity_{var}_{setting:g}.json'
        if marker.exists():rows.append(json.loads(marker.read_text()));continue
        ll=loads.copy();ll[...,2:4]*=bscale
        tr=transitions(k,ll,pp,ne,ns,shotcost);v,g,d=solve(k,tr,pp,beta=beta)
        st=starts(f,pp,1,ne,ns)
        r=dict(variable=var,setting=setting,value=float(start_value(v,st).mean()),policy_changed_fraction=float((g!=base).mean()),residual=d['residual'],status='STRUCTURAL_SENSITIVITY_NOT_FITTED',history_depth=1)
        rows.append(r);write_json(marker,r);print(r,flush=True)
    # Initial S changes the first-three-stroke replay as well as the queried state.
    for frac in protocol['scenario_initial_short_fraction']:
        st=starts(f,p,1,ne,ns,initial_short_fraction=frac)
        rows.append(dict(variable='initial_short_fraction',setting=frac,value=float(start_value(arc['C_raw_value'],st).mean()),policy_changed_fraction=None,residual=None,status='STATE_QUERY_SAME_POLICY; changed opening resource',history_depth=1))
    # Representative start at median E/S across observed eligible test starts; query policy stability.
    base_states=starts(f,p,1,ne,ns);modes=[]
    for frac in protocol['scenario_initial_short_fraction']:
        st=starts(f,p,1,ne,ns,initial_short_fraction=frac)
        for name in ['A_Bellman','C_raw_Bellman','D1_scenario_Bellman']:
            policies=arc[name];counts=np.zeros(len(k['shots']))
            for row in st:
                if row['role']!=0:continue
                for ia,wa in zip(row['ia'],row['wa']):
                    for ib,wb in zip(row['ib'],row['wb']):counts[policies[row['state'],ia,ib]]+=wa*wb
            counts/=counts.sum()
            for shot,prob in zip(k['shots'],counts):modes.append(dict(initial_short_fraction=frac,policy=name,shot=shot,probability=float(prob),scope='weighted grid-node query; not a continuous-policy optimum'))
    pd.DataFrame(rows).to_csv(out/'supplementary_sensitivity.csv',index=False);pd.DataFrame(modes).to_csv(out/'opening_resource_recommendations.csv',index=False)
    write_json(out/'supplementary_scope.json',dict(primary_fit_unchanged=True,ceiling_powers=[.5,2.],intensity_scale_train_median=intensity,B_scale_interpretation='0.75/1.25 hypothetical transfer-error scenarios, NOT measured confidence bounds',component_ablations='BLOCKED: ShuttleSet B_hat has no separately identified acceleration/deceleration/curve outputs',baseline_recalibration='algebraic observational equivalence family retained; unique causal kernel unidentified',priorities='initial resource, nonlinear positive ceiling, intensity recovery, aggregate B error, hitter odds'))


if __name__=='__main__':run(TOPIC/'results/runs/20261202-capacity-v2',TOPIC/'results/runs/20261202-recovery-verification')
