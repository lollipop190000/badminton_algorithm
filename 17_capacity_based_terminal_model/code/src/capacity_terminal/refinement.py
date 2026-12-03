"""Predefined numerical accuracy targets; additional quadrature/adaptive refinement."""
from dataclasses import asdict
import gc,json,time
import numpy as np
import pandas as pd
from numba import set_num_threads,config as numba_config
from . import TOPIC,ENERGY,write_json
from .fitting import load
from .model import Parameters
from .numerics import gridpoints,transition_cache,solve,save_solution,load_solution,starts,queries,warm_value

def run(out):
    set_num_threads(min(6,numba_config.NUMBA_NUM_THREADS));f,k,d,dest,base=load(out);fr=json.loads((out/'C_selection_frozen.json').read_text());p=Parameters(**fr['choices']['long_short']['parameters'])
    cfg=json.loads((TOPIC/'code/configs/capacity_terminal.json').read_text());sc=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy();initial=starts(f,p)
    write_json(out/'numerical_refinement_protocol.json',dict(reason='4x9 vs3x7 mean absolute start-value difference0.0011389; refine without changing tolerance or capacity selection',
      tol=cfg['bellman_tolerance'],value_tolerance=cfg['grid_value_tolerance'],specs=['adaptive_3x7','combined_5x11','combined_3x5_d1','combined_3x5_d5','combined_3x5_d9'],uses_test_for_parameter_selection=False))
    rows=[]
    for label,ne,ns,kind,nd in [('adaptive_3x7',3,7,'adaptive',3),('combined_5x11',5,11,'combined',3),('combined_3x5_d1',3,5,'combined',1),('combined_3x5_d5',3,5,'combined',5),('combined_3x5_d9',3,5,'combined',9)]:
        if (out/(label+'_completed.json')).exists():v,q,eg,sg=load_solution(out,label);diag=json.loads((out/(label+'_completed.json')).read_text())
        else:
            if kind=='adaptive':
                bv,bq,eg,sg=load_solution(out,'combined_3x5');nf=len(eg)*len(sg)
                values=bv[0].reshape(4096,len(eg),len(sg),len(eg),len(sg))
                # Adapt to actual value variation, retaining all existing nodes.
                variation=np.mean(np.abs(np.diff(values,axis=-1)),axis=(0,1,2,3));top=np.argsort(variation)[-2:]
                sg=np.sort(np.r_[sg,(sg[top]+sg[top+1])/2]);del bv,bq
            else:eg,sg=gridpoints(f,p,d['loads'],ne,ns,kind)
            tr=transition_cache(d['loads'],float(d['sigma']),p,eg,sg,sc,nd)
            warm=warm_value(out,'combined_4x9' if ne>3 else 'combined_3x5',p,eg,sg)
            v,q,diag=solve(k,dest,tr,2,out,label,cfg['bellman_tolerance'],initial=warm);del warm
            save_solution(out,label,v,q,eg,sg,diag,p,nd);del tr;gc.collect()
        vals,acts,qs=queries(v,q,initial,p,eg,sg)
        pd.DataFrame(dict(row=[r['index'] for r in initial],value=vals,action=acts)).to_csv(out/(label+'_start_values.csv'),index=False)
        rows.append(dict(grid=label,kind=kind,ne=len(eg),ns=len(sg),donors=nd,states=2*4096*(len(eg)*len(sg))**2,value=vals.mean(),residual=diag['residual'],seconds=diag['seconds'],iterations=diag['iterations'],peak_RSS_MiB=diag['peak_RSS_MiB']))
        pd.DataFrame(rows).to_csv(out/'numerical_refinement.csv',index=False);del v,q;gc.collect();print('REFINEMENT COMPLETE',rows[-1],flush=True)
    # Same-size errors against the finest common-start values; uniform is not assumed worse.
    ref=pd.read_csv(out/'combined_5x11_start_values.csv');records=[]
    for label in ['uniform_2x3','uniform_3x5','occupancy_3x5','threshold_3x5','combined_3x5','combined_3x7','adaptive_3x7','combined_4x9','combined_5x11','combined_3x5_d1','combined_3x5_d5','combined_3x5_d9']:
        v=pd.read_csv(out/(label+'_start_values.csv'));valid=v.action.ge(0)
        records.append(dict(grid=label,value=v.value.mean(),mean_abs_value_vs_finest=abs(v.value-ref.value).mean(),mean_value_difference=float(v.value.mean()-ref.value.mean()),policy_agreement=float(v.loc[valid,'action'].eq(ref.loc[valid,'action']).mean())))
    pd.DataFrame(records).to_csv(out/'accuracy_vs_finest.csv',index=False)
    write_json(out/'refinement_completed.json',dict(completed=5,highest_states=24780800))

def mc_highest(out):
    """Independent full-history 5x11 versus actual continuous resource rollouts."""
    if (out/'finest_continuous_grid_mc.csv').exists() and (out/'visited_state_convergence.csv').exists():return
    from .analysis import sim,stationary_A
    from .model import DemandCDF,replay
    from .numerics import interpolate
    cfg=json.loads((TOPIC/'code/configs/capacity_terminal.json').read_text());f,k,d,dest,base=load(out)
    p=Parameters(**json.loads((out/'C_selection_frozen.json').read_text())['choices']['long_short']['parameters'])
    v,q,eg,sg=load_solution(out,'combined_5x11');cdf=DemandCDF(d['loads'],float(d['sigma']),cfg['cdf_points'])
    _,aq,_=stationary_A(k);sc=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy();heur=np.zeros((3,4096));heur[2,:8]=sc
    initial=starts(f,p);n=cfg['mc_samples'];pick=np.random.default_rng(cfg['seed']+17).integers(0,len(initial),n)
    ini=np.array([[initial[i]['state'],initial[i]['role'],*initial[i]['E'],*initial[i]['S']] for i in pick],float)
    analytic=np.array([interpolate(v[int(r[1]),int(r[0])],r[2:4],r[4:6],p,eg,sg) for r in ini]).mean();rows=[]
    for seed in cfg['mc_seeds']:
        u=np.random.default_rng(seed+815).random((cfg['mc_max_strokes']+1,n,7))
        w,ll,kind=sim(k['event'],k['receive'],dest,k['support'],k['empirical'],d['loads'],cdf.cdf,cdf.loggrid,q,eg,sg,aq,heur,ini,u,p.E0,p.S0,p.tau,p.floor,3,2,3,True,3)
        wc,lc,kc=sim(k['event'],k['receive'],dest,k['support'],k['empirical'],d['loads'],cdf.cdf,cdf.loggrid,q,eg,sg,aq,heur,ini,u,p.E0,p.S0,p.tau,p.floor,3,2,3,False,3)
        se=w.std(ddof=1)/np.sqrt(n);secont=wc.std(ddof=1)/np.sqrt(n)
        rows.append(dict(grid='combined_5x11',seed=seed,n=n,Bellman=float(analytic),grid_MC=float(w.mean()),continuous_MC=float(wc.mean()),se=float(se),continuous_se=float(secont),censored=int((kind<0).sum()),continuous_censored=int((kc<0).sum()),grid_MC_pass=bool(abs(w.mean()-analytic)<=4*se+1e-5),continuous_minus_Bellman=float(wc.mean()-analytic)))
        pd.DataFrame(rows).to_csv(out/'finest_continuous_grid_mc.csv',index=False)
    # Occupancy-weighted comparison on ALL historical held-out eligible strokes.
    E,S,_,_=replay(f,p)
    cv,cq,ce,cs=load_solution(out,'combined_4x9');records=[]
    for n,r in f[f.eligible&f.split.eq('test')&f.action.ge(0)].iterrows():
        role=int(r.hitter=='B');state=int(r.state)
        a=float(interpolate(v[role,state],E[n],S[n],p,eg,sg));b=float(interpolate(cv[role,state],E[n],S[n],p,ce,cs))
        if role==0:
            qs=interpolate(q[state],E[n],S[n],p,eg,sg);qc=interpolate(cq[state],E[n],S[n],p,ce,cs);act=int(qs.argmax());old=int(qc.argmax());order=np.sort(qs);gap=float(order[-1]-order[-2])
        else:act=old=-1;gap=np.nan
        records.append(dict(row=n,role=role,state=state,value_finest=a,value_4x9=b,absolute_difference=abs(a-b),action_finest=act,action_4x9=old,material_gap=gap))
    pd.DataFrame(records).to_csv(out/'visited_state_convergence.csv',index=False)
    del v,q,cv,cq

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--run-id',default='20261202-replace-v1');a.add_argument('--mc-only',action='store_true');args=a.parse_args();out=TOPIC/'results/runs'/args.run_id
    if not args.mc_only:run(out)
    mc_highest(out)
