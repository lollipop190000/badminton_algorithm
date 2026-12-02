"""Read-only numerical acceptance checks over retained artifacts, never refits."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from data_audit import ROOT,TOPIC,KEY,write_json


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(out):
    cfg=json.loads((TOPIC/'code/configs/protocol.json').read_text());checks=[]
    def check(name,ok,evidence):
        checks.append(dict(check=name,passed=bool(ok),evidence=evidence))
        if not ok:print('FAIL',name,evidence,flush=True)
    f=pd.read_parquet(out/'stroke_loads.parquet');audit=json.loads((out/'data_audit.json').read_text())
    check('observed_population',len(f)==63410 and f.match_id.nunique()==91 and f.rally_id.nunique()==5888,dict(strokes=len(f),matches=f.match_id.nunique(),rallies=f.rally_id.nunique()))
    check('raw_class_counts',f['class'].value_counts().to_dict()==audit['classes'],audit['classes'])
    check('success_failure_separation',not f[f['class'].isin(['M','X'])].eligible.any(),'M/X excluded; U remains ambiguous and not a fatigue label')
    grid=pd.read_csv(out/'capacity_development_grid.csv')
    check('frozen_192_candidates',len(grid)==192 and set(grid.variant)=={'static','no_recovery','recovery','long_short'},dict(rows=len(grid),variants=sorted(grid.variant.unique())))
    frozen=json.loads((out/'C_selection_frozen.json').read_text())
    for name,r in frozen['choices'].items():
        row=grid[grid.candidate.eq(r['candidate'])].iloc[0];par=r['parameters']
        check('selected_'+name,bool(row.success_constraint_accepted) and row.train_false_infeasible<=cfg['false_infeasible_maximum'] and all(np.isclose(row[k],par[k]) for k in ['E0','S0','tau']),dict(candidate=int(row.candidate),false_infeasible=float(row.train_false_infeasible)))
    # Optional scenario extensions must preserve every frozen default replay.
    from capacity import Parameters
    from fitting import replay_frame
    for label in ['C_static','D1']:
        ledger=pd.read_parquet(out/(label+'_stroke_capacity.parquet'))
        par=frozen['choices']['static']['parameters'];ee,ss,mm=replay_frame(f,Parameters(**par))
        hitter=f.hitter.map({'A':0,'B':1}).to_numpy(int);margin=mm[np.arange(len(f)),1-hitter]
        check('unchanged_replay_'+label,np.allclose(ee,ledger[['E_A','E_B']],atol=1e-10,rtol=0) and np.allclose(ss,ledger[['S_A','S_B']],atol=1e-10,rtol=0) and np.allclose(margin,ledger.receiver_margin,atol=1e-10,rtol=0,equal_nan=True),'Replayed frozen parameters; no refitting')
    # Recompute all metrics from saved row-level predictions, independently of fitting.
    pred=pd.read_parquet(out/'predictions.parquet');published=pd.read_csv(out/'predictive_metrics.csv');base=pred[pred.model.eq('A')]
    for (name,split),g in pred.groupby(['model','split']):
        prob=g[['p_L','p_W','p_C']].to_numpy();y=g.event.to_numpy(int)
        ll=-np.log(prob[np.arange(len(g)),y]).mean();br=np.mean(np.sum((prob-np.eye(3)[y])**2,axis=1));r=published[published.model.eq(name)&published.split.eq(split)].iloc[0]
        check('probability_'+name+'_'+split,np.isfinite(prob).all() and (prob>=0).all() and np.max(abs(prob.sum(1)-1))<1e-12,float(np.max(abs(prob.sum(1)-1))))
        check('recomputed_metrics_'+name+'_'+split,len(g)==r.n and np.isclose(ll,r.log_loss,atol=1e-12,rtol=0) and np.isclose(br,r.brier,atol=1e-12,rtol=0),dict(n=len(g),log_loss=float(ll),brier=float(br)))
        b=base[base.split.eq(split)][KEY]
        check('common_rows_'+name+'_'+split,g[KEY].reset_index(drop=True).equals(b.reset_index(drop=True)),'Same ordered match/stroke identifiers as A')
    timing=pd.read_csv(out/'failure_timing_metrics.csv')
    check('no_invented_timing',timing[['exact_failure_time_match','within_1','within_2']].isna().all().all(),'Physical failure timing unidentified; NA preserved')
    paired=pd.read_csv(out/'paired_match_intervals.csv')
    check('empirical_adoption_not_claimed',not paired.adopted.any(),'Validation log loss and match-bootstrap adoption rule unchanged')
    scales=json.loads((out/'training_scales.json').read_text())
    tr=f[f.split.eq('train')&f.valid&f.interval_valid]
    check('training_scales_positive',scales['Eunit']>0 and scales['Sunit']>0,scales)
    costs=json.loads((TOPIC/'results/checkpoints/20261202-environment-interruption/preserved_original_cost_tables.json').read_text())
    for row in costs:
        path=ROOT/row['file'];actual=dict(sha256=digest(path),bytes=path.stat().st_size,rows=pq.ParquetFile(path).metadata.num_rows)
        check('unchanged_'+path.name,all(actual[k]==row[k] for k in actual),actual)
    contract=json.loads((out/'cost_contract_checks.json').read_text())
    check('frozen_M0_reproduction',max(contract['M0_incoming_max_absolute_error'].values())<1e-8,contract['M0_incoming_max_absolute_error'])
    for name in ['bellman_checks.csv','full_history_checks_e2_s3.csv','policy_cross_evaluation.csv','full_history_cross_e2_s3.csv','policy_sensitivity.csv']:
        q=pd.read_csv(out/name);check('bellman_'+name,q.residual.lt(cfg['bellman_tolerance']).all(),dict(rows=len(q),max_residual=float(q.residual.max())))
    cross=pd.read_csv(out/'policy_cross_evaluation.csv')
    check('both_reduced_histories_finished',cross.groupby('depth').size().to_dict()=={1:45,2:45},cross.groupby('depth').size().to_dict())
    full=pd.read_csv(out/'full_history_cross_e2_s3.csv')
    check('full_history_comparison_complete',len(full)==15 and full.start_rallies.eq(830).all(),dict(rows=len(full),start_rallies=sorted(full.start_rallies.unique().tolist())))
    for name in ['A','C_raw','D1_scenario']:
        z=np.load(out/f'full_history_{name}_e2_s3.npz');v=z['value'];pol=z['policy']
        check('full_grid_'+name,v.shape==(2,4096,6,6) and pol.shape==(4096,6,6) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1,dict(value_shape=list(v.shape),policy_shape=list(pol.shape),value_min=float(v.min()),value_max=float(v.max())))
    # BFMD aggregate reflects every retained audited event, not just U rows.
    bf=pd.read_parquet(out/'bfmd_terminal_event_audit.parquet');summ=json.loads((out/'bfmd_terminal_summary.json').read_text());proxies=pd.read_parquet(out/'bfmd_terminal_demand_proxies.parquet')
    check('bfmd_complete',len(bf)==summ['rallies']==1053 and bf.match_name.nunique()==summ['matches']==12 and bf.terminal_class.value_counts().to_dict()==summ['classes'],summ)
    check('bfmd_bounce_times',int(bf.manual_bounce_frame.notna().sum())==summ['manual_bounce_times']==964,dict(manual_bounces=int(bf.manual_bounce_frame.notna().sum())))
    check('bfmd_proxy_denominator',len(proxies)==3*summ['return_failure_candidates']==81 and set(proxies.reach_assumed_m)=={0.,.5,1.},dict(rows=len(proxies),candidates=summ['return_failure_candidates']))
    expected=2*proxies.demand_distance_proxy_m**2/(9.81*proxies.bounce_dt_s**2)
    check('bfmd_proxy_formula',np.isclose(expected,proxies.B_acceleration_proxy_m,atol=1e-10,rtol=1e-10).all(),float(abs(expected-proxies.B_acceleration_proxy_m).max()))
    check('no_false_cause_identification',summ['verified_fatigue_causes']==0 and bf.fatigue_cause.eq('UNIDENTIFIED').all(),'All BFMD fatigue causes unverified')
    ext=pd.read_parquet(out/'external_predictions.parquet');em=pd.read_csv(out/'external_predictive_metrics.csv')
    check('external_frozen_three_matches',ext.match_id.nunique()==3 and em.n.nunique()==1 and int(em.n.iloc[0])==1249,dict(matches=ext.match_id.nunique(),metric_denominator=em.n.tolist()))
    for name,g in ext.groupby('model'):
        prob=g[['p_L','p_W','p_C']].to_numpy();y=g.event.to_numpy(int);r=em[em.model.eq(name)].iloc[0]
        check('external_metrics_'+name,np.isclose(-np.log(prob[np.arange(len(g)),y]).mean(),r.log_loss,rtol=0,atol=1e-12),int(len(g)))
    recovery=TOPIC/'results/runs/20261202-recovery-verification';mc=pd.read_csv(recovery/'mc_verification.csv')
    check('independent_stream_MC',len(mc)==120 and mc.passed.all() and mc.n.eq(cfg['mc_samples']).all() and mc.censored.eq(0).all(),dict(rows=len(mc),depth_counts=mc.groupby('depth').size().to_dict(),max_z_error=float(mc.z_error.max()),seeds=sorted(mc.seed.unique().tolist())))
    supplementary=pd.read_csv(recovery/'supplementary_sensitivity.csv')
    check('supplementary_scenarios',len(supplementary)==14 and supplementary.residual.dropna().lt(cfg['bellman_tolerance']).all(),dict(rows=len(supplementary),variables=sorted(supplementary.variable.unique())))
    # Original MC is preserved, and independently checked with the unchanged four-SE rule.
    oldmc=pd.read_csv(out/'policy_mc.csv');dis=np.maximum(np.maximum(oldmc.analytic-oldmc.win_upper,oldmc.win_lower-oldmc.analytic),0)
    check('original_MC_four_SE',np.all(dis<=4*oldmc.se+1e-5),dict(rows=len(oldmc),max_z_error=float((dis/oldmc.se).max())))
    figures=pd.read_csv(out/'figure_coverage.csv')
    check('figure_coverage',figures.figure.tolist()==list(range(1,31)) and all((out/str(x)).is_file() for x in [*figures.png,*figures.pdf]),dict(slots=len(figures),formats=['PNG','PDF'],unidentified=figures.loc[figures.scope.eq('UNIDENTIFIED'),'figure'].tolist()))
    synthetic=pd.read_csv(out/'synthetic_parameter_recovery.csv');check('synthetic_truth',synthetic[synthetic.is_truth].mismatches.eq(0).all(),'Known parameter synthetic check only')
    result=dict(status='passed' if all(r['passed'] for r in checks) else 'failed',checks=checks,passed=sum(r['passed'] for r in checks),total=len(checks),fitting_repeated=False,full_history_bellman_repeated=False,limitations='Numerical and provenance acceptance, not physiological identification or causal policy validation')
    write_json(out/'verification.json',result)
    print('Verification',result['status'],result['passed'],'/',result['total'])
    if result['status']!='passed':raise ArithmeticError('Result verification failed; see verification.json')
    return result
