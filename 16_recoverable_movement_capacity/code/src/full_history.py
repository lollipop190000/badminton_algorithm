"""Full 16^3-history C/D calculation on deliberately coarse four-resource grid."""
import json,time
import numpy as np
import pandas as pd
from numba import set_num_threads
from data_audit import ROOT,TOPIC,write_json
from capacity import Parameters
from policy import reduced_kernel,transitions,solve,deterministic_policy,starts,start_value


def run(out,ne=2,ns=3):
    set_num_threads(4)
    f=pd.read_parquet(out/'stroke_loads.parquet');protocol=json.loads((TOPIC/'code/configs/protocol.json').read_text());scale=json.loads((out/'training_scales.json').read_text())
    df=protocol['scenario_default'];p=Parameters(scale['Eunit']*df['E0_multiple'],scale['Sunit']*df['S0_multiple'],df['tau'],protocol['ceiling_floor'])
    d=np.load(out/'donor_kernel.npz');k=reduced_kernel(f[f.eligible&f.split.eq('train')],3,minimum=5)
    sc=pd.read_csv(ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon/shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy()
    tr=transitions(k,d['loads'],p,ne,ns,sc);nf=len(tr[3]);ini=starts(f,p,3,ne,ns)
    policies={};solutions={};diag=[];rows=[]
    envs={'A':(0.,False),'C_raw':(0.,True),'D1_scenario':(.3,True)}
    for name,(beta,restriction) in envs.items():
        v,g,check=solve(k,tr,p,beta,restrict=restriction);print('FULL HISTORY',name,check,flush=True)
        policies[name]=deterministic_policy(g,len(k['shots']));solutions[name]=v;diag.append(dict(environment=name,energy_points=ne,short_points=ns,**check))
        np.savez_compressed(out/f'full_history_{name}_e{ne}_s{ns}.npz',value=v,policy=g,Egrid=tr[3],Sgrid=tr[4])
        pd.DataFrame(diag).to_csv(out/f'full_history_checks_e{ne}_s{ns}.csv',index=False)
    policies['empirical']=np.broadcast_to(k['empirical'][:,None,None,:],(4096,nf,nf,len(k['shots']))).copy()
    immediate=np.argmax(np.where(k['support'],k['event'][:,:,1],-np.inf),axis=1)
    policies['immediate_W']=np.broadcast_to(np.eye(len(k['shots']))[immediate][:,None,None,:],(4096,nf,nf,len(k['shots']))).copy()
    for env,(beta,restriction) in envs.items():
        for name,pol in policies.items():
            if env==name:v=solutions[name];check={'residual':next(x['residual'] for x in diag if x['environment']==env)}
            else:v,_,check=solve(k,tr,p,beta,restrict=restriction,policy=pol,initial_value=solutions[env])
            rows.append(dict(environment=env,policy=name,value=start_value(v,ini).mean(),start_rallies=len(ini),energy_points=ne,short_points=ns,residual=check['residual'],status='SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID'))
            pd.DataFrame(rows).to_csv(out/f'full_history_cross_e{ne}_s{ns}.csv',index=False)
    print('FULL HISTORY COMPLETE',ne,ns,flush=True)


if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--run-id',required=True);a.add_argument('--energy-points',type=int,default=2);a.add_argument('--short-points',type=int,default=3);p=a.parse_args();run(TOPIC/'results/runs'/p.run_id,p.energy_points,p.short_points)
