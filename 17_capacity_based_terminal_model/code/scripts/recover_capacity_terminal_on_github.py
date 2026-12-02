"""Recover only missing study17 outputs on a repository-owned GitHub runner."""
from pathlib import Path
import os,sys,json,subprocess,shutil,resource
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.capacity_terminal import ROOT,TOPIC,PRIOR,KEY,digest,write_json
from src.capacity_terminal.demand import estimate
from src.capacity_terminal.fitting import run as fit,load
from src.capacity_terminal.model import Parameters
from src.capacity_terminal.numerics import run_grids,load_solution,transition_cache,step
from src.capacity_terminal.refinement import run as refine,mc_highest
from src.capacity_terminal.analysis import run as analyze
from src.capacity_terminal.artifacts import package
from src.capacity_terminal.source_fields import run as source_fields
from src.capacity_terminal.supplement import run as supplement,coordinate_extension

OLD=TOPIC/'results/runs/20261202-replace-v1'
OUT=TOPIC/'results/runs/20261202-replace-recovery-v1'
BRANCH='research/17-capacity-based-terminal'

def shell(args,**kwargs):
    return subprocess.run(args,cwd=ROOT,check=True,**kwargs)

def checkpoint(stage):
    package(OUT)
    write_json(OUT/'RECOVERY_PROGRESS.json',dict(stage=stage,complete=False,
      original_checkpoint='fc819a80a2ceaf60dc85e8696598c88fdcee8a6d',
      github_run=os.environ.get('GITHUB_RUN_ID'),original_environment='unavailable',
      last_original_5x11_iteration=106,last_original_5x11_delta=1.2112678970943591e-8))
    shell(['git','add','17_capacity_based_terminal_model'])
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode:
        shell(['git','commit','-m','research(17): recoverable '+stage+' checkpoint'])
        shell(['git','push','origin','HEAD:refs/heads/'+BRANCH])

def freeze_interrupted_run():
    if (OLD/'RUN.json').exists():return
    audit=json.loads((OLD/'stage0_audit.json').read_text())
    write_json(OLD/'RUN.json',dict(schema_version=1,run_id=OLD.name,status='failed',
      code_commit='fc819a80a2ceaf60dc85e8696598c88fdcee8a6d',
      command='Work execution interrupted; original full outputs unavailable; this directory contains only remotely preserved checkpoint files',
      seed=20261202,environment=dict(status='Work executor unavailable',last_5x11_iteration=106,last_delta=1.2112678970943591e-8),
      inputs=audit['source_files'],config=dict(path='17_capacity_based_terminal_model/code/configs/capacity_terminal.json',sha256=digest(TOPIC/'code/configs/capacity_terminal.json')),
      split='original frozen match train/validation/historical-test',metrics=dict(checkpoint_only=True),
      outputs=[dict(path=str(p.relative_to(OLD)),sha256=digest(p)) for p in sorted(OLD.rglob('*')) if p.is_file() and p.name!='RUN.json'],
      limitations=['Not a complete run','Original local files unavailable','Completed summary numbers preserved; missing full files reconstructed only in the new recovery run']))

def seed_completed_grids():
    """Retain both complete 3x5 solutions; one Bellman check instead of re-solving."""
    f,k,d,dest,base=load(OUT)
    fr=json.loads((OUT/'C_selection_frozen.json').read_text())
    p=Parameters(**fr['choices']['long_short']['parameters'])
    table=pd.read_csv(OLD/'grid_convergence.csv')
    for label,mode in [('combined_3x5',2),('additive_combined_3x5',1)]:
        meta=OUT/(label+'_completed.json')
        if meta.exists():continue
        expected=[OUT/(label+f'_value_role{r}.npz') for r in range(2)]
        expected += [OUT/(label+f'_actions_{s:04d}.npz') for s in range(0,4096,512)]
        if not all(x.exists() for x in expected):continue
        v,q,eg,sg=load_solution(OUT,label)
        costs=pd.read_csv(ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon/shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy()
        tr=transition_cache(d['loads'],float(d['sigma']),p,eg,sg,costs,3)
        dest0=dest if mode==2 else k['receive']
        vn,qa=step(v,k['event'],dest0,k['support'],k['empirical'],*tr[:5],mode,np.empty((0,0,0,0)))
        residual=float(np.max(abs(vn-v)))
        if residual>1e-8:raise ArithmeticError('Preserved solution no longer satisfies its operator: '+label)
        source=table[table.grid.eq(label)]
        prior=source.iloc[0] if len(source) else None
        write_json(meta,dict(iterations=None if prior is None else int(prior.iterations),residual=residual,
          seconds=None if prior is None else float(prior.seconds),
          peak_RSS_MiB=None if prior is None else float(prior.peak_RSS_MiB),
          parameters=fr['choices']['long_short']['parameters'],donors=3,energy_grid=eg,short_grid=sg,
          states=2*4096*(len(eg)*len(sg))**2,history=3,restored_from_checkpoint=True,
          verification='one Bellman step, no refitting or value iteration'))
        del v,q,tr,vn,qa

def metadata():
    readme=ROOT/'README.md';text=readme.read_text()
    link='17_capacity_based_terminal_model/REPORT.md'
    if link not in text:readme.write_text(text+'\n\n- [17. 수신 요구량 기반 종료와 비균일 자원 격자]('+link+')\n')
    path=ROOT/'PUBLICATION_MANIFEST.json';data=json.loads(path.read_text())
    code=TOPIC/'code'
    data['modules'][TOPIC.name]=dict(title='수신 요구량 기반 종료와 비균일 자원 격자',
      code=[str(p.relative_to(code)) for p in sorted(code.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and 'tests' not in p.parts],
      tests=[p.name for p in sorted((code/'tests').glob('test*.py'))])
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def restore_artifact():
    folder=os.environ.get('RECOVERY_ARTIFACT')
    if not folder:return
    source=Path(folder)
    for name in [OLD.name,OUT.name]:
        matches=[p for p in source.rglob(name) if p.is_dir() and p.parent.name=='runs']
        if matches:shutil.copytree(matches[0],TOPIC/'results/runs'/name,dirs_exist_ok=True)
    print('Restored preceding failed-job outputs; code stays at current Git HEAD',flush=True)

def main():
    restore_artifact()
    freeze_interrupted_run()
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'recovery_seed.json').exists():
        for p in OLD.iterdir():
            if p.is_file() and p.name!='RUN.json':shutil.copyfile(p,OUT/p.name)
        write_json(OUT/'recovery_seed.json',dict(base='fc819a80a2ceaf60dc85e8696598c88fdcee8a6d',original_run=OLD.name,new_run=OUT.name,
          reason='Work execution transport disconnected; only missing output files are reconstructed; source studies01-16 and full M0/M3 tables never recomputed'))
    oldfreeze=json.loads((OLD/'C_selection_frozen.json').read_text())
    if not (OUT/'estimated_stroke_demands.parquet').exists():estimate(OUT)
    # Restore the exact frozen uncertainty scale, allowing only roundoff in regeneration.
    kernel=OUT/'joint_demand_kernel.npz'
    dd=dict(np.load(kernel));frozen_sigma=float(oldfreeze['demand_sigma'])
    if abs(float(dd['sigma'])-frozen_sigma)>1e-12:raise AssertionError('Frozen demand scale changed')
    dd['sigma']=np.array(frozen_sigma);np.savez_compressed(kernel,**dd)
    if not all((OUT/x).exists() for x in ['resource_trajectories.parquet','predictions.parquet','paired_match_intervals.csv']):
        fit(OUT)  # all 416 copied candidate rows are skipped by the fitter
    newfreeze=json.loads((OUT/'C_selection_frozen.json').read_text())
    if newfreeze!=oldfreeze:raise AssertionError('Frozen selection changed during recovery')
    a=pd.read_csv(OLD/'predictive_metrics.csv');b=pd.read_csv(OUT/'predictive_metrics.csv')
    merged=a.merge(b,on=['model','split'],suffixes=('_preserved','_recovered'))
    merged.to_csv(OUT/'recovered_metrics_comparison.csv',index=False)
    print('RECOVERED_METRIC_COMPARISON\n'+merged.to_string(index=False),flush=True)
    for col in ['n','log_loss','brier','zero_probabilities']:
        if not np.allclose(merged[col+'_preserved'],merged[col+'_recovered'],rtol=1e-10,atol=1e-10,equal_nan=True):raise AssertionError('Recovered metric mismatch: '+col)
    merged.to_csv(OUT/'recovered_metrics_comparison.csv',index=False)
    seed_completed_grids()
    checkpoint('demand-fit-and-preserved-3x5')
    run_grids(OUT)
    checkpoint('full-history-4x9')
    if not (OUT/'refinement_completed.json').exists():refine(OUT)
    mc_highest(OUT)
    checkpoint('full-history-5x11-and-donor-refinement')
    if not (OUT/'paired_mc_trials.parquet').exists():analyze(OUT)
    if not (OUT/'raw_failure_fields.parquet').exists():
        flag=OUT/'raw_field_audit_completed.json'
        if flag.exists():flag.unlink()
        source_fields(OUT)
    supplement(OUT);coordinate_extension(OUT)
    package(OUT)
    env=os.environ.copy();env['OMP_NUM_THREADS']='2';env.pop('NUMBA_NUM_THREADS',None)
    for name,args in [('research_tests',['run.py','test']),('rule_tests',['-m','unittest','discover','-s','tools/tests','-v'])]:
        with (OUT/(name+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            print((OUT/(name+'.log')).read_text()[-12000:],flush=True)
            raise RuntimeError(name+' failed')
    write_json(OUT/'RECOVERY_PROGRESS.json',dict(stage='all_calculations_completed',complete=True,original_checkpoint='fc819a80a2ceaf60dc85e8696598c88fdcee8a6d',github_run=os.environ.get('GITHUB_RUN_ID')))
    from src.capacity_terminal.reporting import run as report
    report(OUT)
    from src.capacity_terminal.verification import run as verify
    verify(OUT)
    # Final RUN must identify the outputs actually hashed after all calculations.
    write_json(OUT/'publication.json',dict(status='results_committed_by_recovery_workflow',
      branch=BRANCH,workflow_run=os.environ.get('GITHUB_RUN_ID'),base_dependency_PR=29,
      primary_scope='proxy hypothesis rejected by historical test; numerical scenario not real-win-rate evidence'))
    metadata()
    shell([sys.executable,'tools/update_manifest.py'])
    shell([sys.executable,'tools/check_repository.py'])
    shell(['git','add','17_capacity_based_terminal_model','README.md','PUBLICATION_MANIFEST.json'])
    shell(['git','commit','-m','research(17): complete recovered capacity-terminal experiments and reports'])
    shell(['git','push','origin','HEAD:refs/heads/'+BRANCH])
    print('RESEARCH17_FINAL_COMMIT='+subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),flush=True)

if __name__=='__main__':main()
