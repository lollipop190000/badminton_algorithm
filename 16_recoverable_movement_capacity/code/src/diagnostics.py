"""Identification, uncertainty and structural controls, distinct from empirical success."""
import itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from data_audit import ROOT,OLD,KEY,RALLY,write_json
from fitting import replay_frame
from capacity import Parameters,advance


def postprocess(out,protocol):
    f=pd.read_parquet(out/'stroke_loads.parquet');g=pd.read_csv(out/'capacity_development_grid.csv')
    pred=pd.read_parquet(out/'predictions.parquet');base=pred[pred.model.eq('A')]
    rows=[]
    rng=np.random.default_rng(protocol['seed'])
    for name,part in pred.groupby('model',sort=False):
        joined=part.merge(base,on=KEY+['split','event'],suffixes=('','_A'),validate='one_to_one')
        y=joined.event.to_numpy(int);p=joined[['p_L','p_W','p_C']].to_numpy();pa=joined[['p_L_A','p_W_A','p_C_A']].to_numpy()
        d=-np.log(p[np.arange(len(y)),y])+np.log(pa[np.arange(len(y)),y])
        joined['difference']=d
        for split,q in joined.groupby('split'):
            ag=q.groupby('match_id').difference.agg(['sum','size'])
            draws=rng.integers(len(ag),size=(protocol['bootstrap_matches'],len(ag)))
            samples=ag['sum'].to_numpy()[draws].sum(1)/ag['size'].to_numpy()[draws].sum(1)
            low,high=np.quantile(samples,[.025,.975])
            rows.append(dict(model=name,split=split,difference_vs_A=q.difference.mean(),low95=low,high95=high,
                adopted=bool(q.difference.mean() < -protocol['adoption_log_loss_improvement'] and high<0 and split=='validation')))
    pd.DataFrame(rows).to_csv(out/'paired_match_intervals.csv',index=False)
    profile=[]
    for variant,p in g.groupby('variant'):
        ok=p[p.success_constraint_accepted & np.isfinite(p.validation_log_loss)].copy()
        best=ok.validation_log_loss.min();near=ok[ok.validation_log_loss <= best+protocol['adoption_log_loss_improvement']]
        for par in ['E0','S0','tau']:
            profile.append(dict(variant=variant,parameter=par,grid_min=ok[par].min(),grid_max=ok[par].max(),
                near_optimal_min=near[par].min(),near_optimal_max=near[par].max(),near_optimal_candidates=len(near),
                interpretation='grid compatibility range; not confidence interval or physiological estimate'))
    pd.DataFrame(profile).to_csv(out/'parameter_profile_ranges.csv',index=False)
    # Reproduce frozen incoming M0 contract without reconstructing full cost tables.
    old=pd.read_parquet(OLD/'clock_corrected_pre_shot_load.parquet')
    checks=f[KEY+['valid']].copy()
    for p in ['A','B']:
        checks['incoming_'+p]=f.groupby(RALLY)['cL_'+p].shift().fillna(0)
    checks=checks.merge(old,on=KEY,validate='one_to_one')
    errors={p:float(abs(checks.loc[checks.valid,'incoming_'+p]-checks.loc[checks.valid,'M0_incoming_move_'+p]).max()) for p in ['A','B']}
    if max(errors.values())>1e-8:raise ArithmeticError('Frozen M0 incoming-load reproduction mismatch')
    info=dict(M0_incoming_max_absolute_error=errors,reproduction_scope='previously frozen valid-rally mask; invalid missing-position rallies separately excluded',
        denominator=2.117928286058064,
        negative_normalized_M3_minus_M0_n={p:int((f['M3_'+p]-f['cL_'+p]<0).sum()) for p in ['A','B']},
        raw_B_min={p:float(f['B_'+p].min()) for p in ['A','B']},
        raw_B_missing_terminal_n=int(f.terminal.sum()),
        dt_elasticity_of_frozen_B=.36678316926793203,
        dt_interpretation='At fixed displacement frozen fitted B increases with time. Conditional performed-work regression is NOT a validated faster-is-harder demand law.',
        individual_X_terms_ShuttleSet='UNIDENTIFIED: selected model predicts aggregate B only',
        first_three_intervals='included from first recorded swing; unsupported service shot uses an explicitly unvalidated transfer extrapolation',
        swing_cost='separate frozen mechanical proxy; charged once to hitter long ledger, not to receiver threshold')
    write_json(out/'cost_contract_checks.json',info)
    # Archived BFMD components remain observational pseudo-labels, never terminal positives.
    path=ROOT/'08_bfmd_kinematics/results/bfmd_zago/motion_features.parquet'
    bf=pd.read_parquet(path)
    numeric=[c for c in ['L_m','Xplus_m','Xminus_m','Xcurve_m','Xv_m'] if c in bf]
    bf.groupby('split')[numeric].agg(['count','mean','median']).to_csv(out/'bfmd_component_summary.csv')
    write_json(out/'bfmd_terminal_reconstruction_status.json',dict(retained_interval_rows=len(bf),
        matches=bf.match_name.nunique(),source_period=2025,overlap_with_existing_2018_2021_matches=False,
        existing_release_schema_review='topic10 original shuttle_schema_audit.json and topic15 bfmd_schema_reference.json',
        continuous_frame_tracks_in_repository=False,
        verified_terminal_fatigue_labels=0,
        possibility='source annotations can support 2D terminal tracking if original frames and manual cause/contact/landing review are obtained; 3D minimum demand remains uncertain'))
    synthetic_recovery_check(out,protocol['seed'])
    same_total_order(out)
    return rows


def same_total_order(out):
    # Exactly the same multiset of loads and times, different order; conceptual control.
    p=Parameters(10000,10,30,variant='recovery')
    rows=[]
    sequence=[(4.,.5),(4.,.5),(0.,6.),(0.,6.)]
    for name,order in [('clustered',[0,1,2,3]),('interleaved',[0,2,1,3])]:
        E,S=p.E0,p.S0
        for n,j in enumerate(order):
            load,dt=sequence[j];en,sn,ok,margin=advance(E,S,0,load,dt,p)
            rows.append(dict(sequence=name,step=n+1,S_before=S,demand=load,dt=dt,margin=float(margin),S_after=float(sn),feasible=bool(ok),status='EXPLANATORY_SCENARIO'))
            E,S=float(en),float(sn)
    pd.DataFrame(rows).to_csv(out/'equal_total_different_order.csv',index=False)


def synthetic_recovery_check(out,seed):
    rng=np.random.default_rng(seed);truth=Parameters(20,3,30,.25)
    series=[]
    for episode in range(150):
        E,S=truth.E0,truth.S0;obs=[]
        for step in range(30):
            cL=float(rng.uniform(.1,2));b=float(rng.uniform(.05,1.5));dt=float(rng.uniform(.3,15))
            en,sn,ok,m=advance(E,S,cL,b,dt,truth);obs.append((cL,b,dt,bool(ok)))
            if not ok:break
            E,S=float(en),float(sn)
        series.append(obs)
    rows=[]
    for E0,S0,tau in itertools.product([15,20,25],[2,3,4],[15,30,60]):
        p=Parameters(E0,S0,tau,.25);wrong=0;early=0;exact=0
        for obs in series:
            E,S=p.E0,p.S0;first=None
            for step,(cL,b,dt,success) in enumerate(obs):
                en,sn,ok,m=advance(E,S,cL,b,dt,p)
                wrong+=bool(ok)!=success
                if not ok and first is None:first=step
                E,S=float(en),float(sn)
            if not obs[-1][3]:
                exact+=first==len(obs)-1
                early+=first is not None and first<len(obs)-1
        rows.append(dict(E0=E0,S0=S0,tau=tau,mismatches=wrong,exact_failure_episodes=exact,premature_episodes=early,
            is_truth=(E0,S0,tau)==(20,3,30),status='SYNTHETIC_RECOVERY_DIAGNOSTIC'))
    table=pd.DataFrame(rows);table.to_csv(out/'synthetic_parameter_recovery.csv',index=False)
    if table[table.is_truth].mismatches.iloc[0]!=0:raise ArithmeticError('Known-parameter synthetic mismatch')
