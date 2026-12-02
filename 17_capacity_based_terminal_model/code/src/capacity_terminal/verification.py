"""Audit saved outputs without repeating fitting or Bellman calculations."""
import json,subprocess
import numpy as np
import pandas as pd
from . import ROOT,TOPIC,PRIOR,KEY,digest,write_json
from .artifacts import array_path

def run(out):
    checks=[]
    def check(name,condition,detail=''):
        checks.append(dict(name=name,passed=bool(condition),detail=str(detail)))
    audit=json.loads((out/'stage0_audit.json').read_text())
    for row in audit['source_files']:check('preserved_'+row['path'],digest(ROOT/row['path'])==row['sha256'])
    f=pd.read_parquet(out/'estimated_stroke_demands.parquet');old=pd.read_parquet(PRIOR/'stroke_loads.parquet').sort_values(KEY).reset_index(drop=True)
    for col in old:
        a=f[col];b=old[col];check('observed_column_'+col,a.equals(b) or bool(((a==b)|(a.isna()&b.isna())).all()))
    check('failure_coverage',int((f['class'].eq('U')&f.B_req.notna()).sum())==1768)
    check('failure_not_capacity_adjusted',np.allclose(f.B_req,f.table_B_R.fillna(f.donor_B_mean),equal_nan=True))
    d=pd.read_parquet(out/'joint_demand_donors.parquet');check('donors_train_only',set(d.source_split)=={'train'})
    check('donors_positive_B',d.B_R.gt(0).all());check('joint_positive_time',d.dt.gt(0).all())
    pred=pd.read_parquet(out/'predictions.parquet');a=pred[pred.model.eq('A')].set_index(KEY)
    for model,g in pred.groupby('model'):
        p=g[['p_L','p_W','p_C']].to_numpy();check(model+'_prob_mass',np.max(abs(p.sum(1)-1))<1e-10);check(model+'_prob_range',np.isfinite(p).all() and p.min()>=0 and p.max()<=1)
        check(model+'_L_preserved',np.allclose(g.p_L,a.loc[pd.MultiIndex.from_frame(g[KEY]),'p_L']))
        check(model+'_test_denominator',int(g.split.eq('test').sum())==7143)
    timing=pd.read_parquet(out/'failure_timing_by_rally.parquet');check('no_postterminal_invented',timing.first_deficit.dropna().le(timing.loc[timing.first_deficit.notna(),'T']).all())
    check('exact_only_at_observed_T',timing.loc[timing.exact,'first_deficit'].eq(timing.loc[timing.exact,'T']).all())
    check('missing_prediction_remains_missing',timing.loc[timing.missed,'first_deficit'].isna().all())
    for p in sorted(out.glob('*_completed.json')):
        if '_energy' in p.name:continue
        data=json.loads(p.read_text())
        if 'history' not in data:continue
        label=p.name[:-len('_completed.json')];policy=np.load(out/(label+'_policy.npz'))
        eg=policy['Egrid'];sg=policy['Sgrid'];nf=len(eg)*len(sg)
        check(label+'_full_history',policy['policy'].shape==(4096,nf,nf));check(label+'_residual',data['residual']<=1e-8,data['residual'])
        check(label+'_strict_E_grid',bool(np.all(np.diff(eg)>0) and eg[0]==0 and eg[-1]==1));check(label+'_strict_S_grid',bool(np.all(np.diff(sg)>0) and sg[0]==0 and sg[-1]==1))
        v0=np.load(array_path(out,label+'_value_role0.npz'))['value'];v1=np.load(array_path(out,label+'_value_role1.npz'))['value']
        check(label+'_value_range',v0.min()>=0 and v1.min()>=0 and v0.max()<=1 and v1.max()<=1)
        check(label+'_value_shape',v0.shape==(4096,nf,nf) and v1.shape==v0.shape)
        error=0.;policy_ok=True
        for start in range(0,4096,512):
            q=np.load(array_path(out,label+f'_actions_{start:04d}.npz'))['action_value'];error=max(error,float(np.max(abs(q.max(1)-v0[start:start+512]))));policy_ok &= np.array_equal(q.argmax(1),policy['policy'][start:start+512])
        check(label+'_action_value_consistency',error<2e-8,error);check(label+'_argmax_policy',policy_ok)
    raw=json.loads((out/'raw_field_audit_completed.json').read_text())
    check('public_raw_all_frames_matched',raw['rows_matched']==63410)
    ex=pd.read_parquet(out/'coordinate_terminal_extension.parquet')
    check('coordinate_proxy_all_failure_candidates',len(ex)==1825 and ex.coordinate_B_req.notna().all())
    coverage=pd.read_csv(out/'figure_coverage.csv');check('44_required_panels',set(coverage.required_panel)==set(range(1,45)))
    for number in range(1,12):
        for suffix in ['png','pdf']:check(f'figure_{number:02d}_{suffix}',(out/f'figures/figure_{number:02d}.{suffix}').is_file())
    cross=pd.read_csv(out/'policy_cross_evaluation.csv');check('all_policy_environments',len(cross)==42);check('no_cross_censoring',cross.censored.eq(0).all())
    for filename in ['continuous_grid_mc.csv','finest_continuous_grid_mc.csv']:
        if (out/filename).exists():
            m=pd.read_csv(out/filename);check(filename+'_grid_MC_pass',m.grid_MC_pass.all());check(filename+'_no_censor',m.censored.eq(0).all())
    if (out/'request_completion_audit.json').exists():
        joint=pd.read_parquet(out/'stroke_joint_probabilities.parquet')
        qcols=[f'Q_{j:02d}' for j in range(1,17)]
        check('full_joint_probability_mass',np.allclose(joint.p_L+joint.p_W+joint[qcols].sum(axis=1),1,atol=1e-10))
        check('full_joint_probability_nonnegative',joint[qcols].to_numpy().min()>=0)
        check('joint_Q_sums_to_C',np.allclose(joint[qcols].sum(axis=1),joint.p_C,atol=1e-10))
        joined=joint.merge(pred,on=['model',*KEY],suffixes=('_joint','_saved'),validate='one_to_one')
        check('full_joint_prediction_coverage',len(joined)==len(joint)==len(pred))
        for col in ['p_L','p_W','p_C']:
            check('joint_'+col+'_matches_saved',np.allclose(joined[col+'_joint'],joined[col+'_saved'],atol=1e-10))
        control=pd.read_csv(out/'controlled_policy_ablations.csv')
        check('constant_and_uncoupled_optimal_policy_ablations',set(control.model)=={'constant_capacity_3x5','uncoupled_recovery_3x5'})
        check('controlled_same_3x5_state_count',control.states.eq(1843200).all())
        donor=pd.read_csv(out/'donor_resolution_convergence.csv')
        check('same_grid_donor_comparison',list(donor.donors)==[1,3,5,9])
        check('all_generated_path_alternatives',(out/'all_buildup_action_alternatives.parquet').is_file())
        stage=pd.read_csv(out/'request_stage_coverage.csv')
        check('request_stages_0_to13',set(stage.stage)==set(range(14)) and stage.present.all())
        check('twelve_strategy_questions','전략12질문' in (TOPIC/'STRATEGY_ANALYSIS.md').read_text())
        old=TOPIC/'results/runs/20261202-replace-v1'
        check('416_candidate_search_preserved',digest(out/'capacity_development_grid.csv')==digest(old/'capacity_development_grid.csv'))
        check('frozen_parameters_preserved',json.loads((out/'C_selection_frozen.json').read_text())==json.loads((old/'C_selection_frozen.json').read_text()))
    import hashlib
    for manifest in sorted(out.glob('*.npz.parts.json')):
        spec=json.loads(manifest.read_text());whole=hashlib.sha256()
        for part in spec['parts']:
            source=out/part['path']
            check('binary_part_'+part['path'],digest(source)==part['sha256'])
            with source.open('rb') as stream:
                for block in iter(lambda:stream.read(4*1024*1024),b''):whole.update(block)
        check('binary_reconstruction_'+spec['filename'],whole.hexdigest()==spec['sha256'])
    run=json.loads((out/'RUN.json').read_text())
    for row in run['inputs']:check('input_sha_'+row['path'],digest(ROOT/row['path'])==row['sha256'])
    for row in run['outputs']:check('output_sha_'+row['path'],digest(out/row['path'])==row['sha256'])
    source=json.loads((out/'executed_code_snapshot.json').read_text())
    for row in source:check('executed_source_'+row['path'],digest(ROOT/row['path'])==row['sha256'])
    changed=subprocess.check_output(['git','diff','--name-only','b92d041a0809e6608c83b6a4ba76036d32759604','--','0*','1[0-6]_*'],cwd=ROOT,text=True).strip()
    check('studies01_to16_unchanged',not changed,changed)
    for p in out.rglob('*'):
        if p.is_file():check('under_50MiB_'+str(p.relative_to(out)),p.stat().st_size<=50*1024*1024,p.stat().st_size)
    write_json(out/'verification.json',dict(checks=len(checks),passed=sum(r['passed'] for r in checks),failed=sum(not r['passed'] for r in checks),items=checks))
    print('Study17 saved-result checks',sum(r['passed'] for r in checks),'/',len(checks),flush=True)
    failures=[r for r in checks if not r['passed']]
    if failures:raise AssertionError(failures)
