"""Verify retained policies without refitting or rerunning Bellman.

Initial-state and trajectory randomness use independent SeedSequence streams.
The analytic comparator averages the complete retained start population, so the
unconditional Bernoulli MC standard error includes random initial-state choice.
Original MC CSVs remain unchanged for provenance.
"""
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'PUBLICATION_MANIFEST.json').exists())
sys.path.insert(0,str(ROOT/'16_recoverable_movement_capacity/code/src'))
from data_audit import TOPIC,write_json
from capacity import Parameters
from policy import reduced_kernel,transitions,starts,mc,deterministic_policy


def verify_mc(source,out):
    out.mkdir(parents=True,exist_ok=True)
    f=pd.read_parquet(source/'stroke_loads.parquet');cfg=json.loads((TOPIC/'code/configs/protocol.json').read_text());sc=json.loads((source/'training_scales.json').read_text());df=cfg['scenario_default']
    p=Parameters(sc['Eunit']*df['E0_multiple'],sc['Sunit']*df['S0_multiple'],df['tau'],cfg['ceiling_floor'])
    loads=np.load(source/'donor_kernel.npz')['loads'];shotcost=pd.read_csv(ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon/shot_costs.csv').set_index('s').C_shot_J_per_kg
    rows=[];pairs=[]
    for depth,ne,ns in [(1,3,7),(3,2,3)]:
        marker=out/f'mc_depth{depth}.csv'
        if marker.exists():
            rows.extend(pd.read_csv(marker).to_dict('records'));pairs.extend(pd.read_csv(out/f'paired_mc_depth{depth}.csv').to_dict('records'));continue
        k=reduced_kernel(f[f.eligible&f.split.eq('train')],depth,minimum=cfg['support_minimum']);na=len(k['shots']);nh=len(k['event'])
        trans=transitions(k,loads,p,ne,ns,shotcost.reindex(k['shots']).to_numpy());nf=len(trans[3]);initial=starts(f,p,depth,ne,ns)
        if depth==1:
            arc=np.load(source/'policy_grid_depth1.npz');pols={name:deterministic_policy(arc[name],na) for name in arc.files if name.endswith('_Bellman') or name in ['immediate_W','own_cost_min','opponent_B_max']}
            cross=pd.read_csv(source/'policy_cross_evaluation.csv');cross=cross[cross.depth.eq(1)]
            envs={'A':(0.,0.,False),'B_hitter_scenario':(.3,0.,False),'C_raw':(0.,0.,True),'D1_scenario':(.3,0.,True),'D_raw_overlap':(.3,.3,True)}
        else:
            pols={name:deterministic_policy(np.load(source/f'full_history_{name}_e2_s3.npz')['policy'],na) for name in ['A','C_raw','D1_scenario']}
            greedy=np.argmax(np.where(k['support'],k['event'][:,:,1],-np.inf),axis=1)
            pols['immediate_W']=np.broadcast_to(np.eye(na)[greedy][:,None,None,:],(nh,nf,nf,na))
            cross=pd.read_csv(source/'full_history_cross_e2_s3.csv')
            envs={'A':(0.,0.,False),'C_raw':(0.,0.,True),'D1_scenario':(.3,0.,True)}
        pols['empirical']=np.broadcast_to(k['empirical'][:,None,None,:],(nh,nf,nf,na))
        current=[];paired=[]
        for seed in cfg['mc_seeds']:
            rng=np.random.default_rng(np.random.SeedSequence([seed,depth,1]));n=cfg['mc_samples'];select=rng.integers(len(initial),size=n);init=np.empty((n,4),np.int64)
            for j,t in enumerate(select):
                r=initial[t];init[j]=[r['state'],r['role'],rng.choice(r['ia'],p=r['wa']),rng.choice(r['ib'],p=r['wb'])]
            u=np.random.default_rng(np.random.SeedSequence([seed,depth,2])).random((cfg['mc_max_strokes'],n,6))
            for env,(beta,gamma,restrict) in envs.items():
                archive={}
                for name,pol in pols.items():
                    w,length,kind=mc(k['event'],k['receive'],k['empirical'],pol,*trans[:3],trans[3],p.E0,beta,gamma,restrict,init,u)
                    analytic=float(cross[cross.environment.eq(env)&cross.policy.eq(name)].value.iloc[0]);se=float(w.std(ddof=1)/np.sqrt(n));cens=kind<0
                    # Censored trajectories retain win bounds. No outcome imputation.
                    discrepancy=max(analytic-float((w+cens).mean()),float(w.mean())-analytic,0.)
                    row=dict(depth=depth,environment=env,policy=name,seed=seed,n=n,analytic=analytic,win_lower=float(w.mean()),win_upper=float((w+cens).mean()),se=se,censored=int(cens.sum()),z_error=discrepancy/se if se else 0.,passed=bool(discrepancy<=4*se+1e-5),mean_strokes=float(length.mean()),capacity_win_A=float((kind==2).mean()),capacity_loss_A=float((kind==3).mean()),natural_actor_win=float((kind==1).mean()),natural_actor_loss=float((kind==0).mean()))
                    current.append(row);archive[name]=w;print('MC',depth,env,name,seed,'z',row['z_error'],'pass',row['passed'],flush=True)
                for name,w in archive.items():
                    d=w-archive['empirical'];se=float(d.std(ddof=1)/np.sqrt(n));paired.append(dict(depth=depth,environment=env,policy=name,seed=seed,difference=float(d.mean()),se=se,low95=float(d.mean()-1.96*se),high95=float(d.mean()+1.96*se)))
            del u
        pd.DataFrame(current).to_csv(marker,index=False);pd.DataFrame(paired).to_csv(out/f'paired_mc_depth{depth}.csv',index=False);rows+=current;pairs+=paired
    pd.DataFrame(rows).to_csv(out/'mc_verification.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired_mc_verification.csv',index=False)
    write_json(out/'mc_status.json',dict(completed=True,all_passed=all(r['passed'] for r in rows),comparisons=len(rows),seeds=cfg['mc_seeds'],n_per_comparison=cfg['mc_samples'],start_and_path_streams='SeedSequence([seed,depth,1]) and SeedSequence([seed,depth,2])',analytic_estimand='population mean over all 830 retained eligible test-rally starts',fitting_repeated=False,bellman_repeated=False))
    if not all(r['passed'] for r in rows):raise ArithmeticError('MC discrepancy exceeds prespecified four-SE tolerance; inspect without relaxing tolerance')


if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--source-run',default='20261202-capacity-v2');a.add_argument('--verification-run',default='20261202-recovery-verification');args=a.parse_args()
    verify_mc(TOPIC/'results/runs'/args.source_run,TOPIC/'results/runs'/args.verification_run)
