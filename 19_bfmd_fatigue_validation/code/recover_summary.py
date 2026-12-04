"""Resume only missing derived phases, verify and finalize a publication.

All fold fitting/evaluation DONE markers must already exist. This runner never
launches the main, complete-case, auxiliary, control or ablation optimizers.
"""
import argparse,json,os,platform,subprocess,sys
from pathlib import Path
from data import ROOT,digest,dump
from engine import DEFAULT_RUN

CODE=Path(__file__).resolve().parent
TOPIC=ROOT/'19_bfmd_fatigue_validation'

def command(script,*args):
 subprocess.run([sys.executable,str(CODE/script),*map(str,args)],cwd=ROOT,check=True)

def metadata(run,code_commit):
 # Immutable earlier records remain; RUN is the final whole-study index.
 source=TOPIC/'code/protocol.json'
 if not source.exists():
  dump(source,dict(run_id=run.name,source_PR33='0cb3a347258323c761c1c7d97776b01a6f91feaa',recovery_workflow_head='933747e5873c1f5be435916cdedd31a4a5c34283',seed=190312,outer_folds=6,inner_folds=2,DE=dict(maxiter=24,popsize=6,restarts=2),search_mc=64,final_equal_mc=2048,final_seeds=[191213,192213,193213],other_objective_mc=256,donors=4,scope='same physical dynamics, common three-shot-type state, nine models/four objectives; separate full and complete cohorts'))
 inputs=[ROOT/'08_bfmd_kinematics/results/bfmd_zago/motion_features.parquet',ROOT/'08_bfmd_kinematics/results/source_audit/download_audit.json',ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon/C_M3_v2.parquet',ROOT/'18_critical_power_capacity/core.py',ROOT/'18_critical_power_capacity/stage1.py',ROOT/'18_critical_power_capacity/stage2.py']
 output=[]
 for p in sorted(run.rglob('*')):
  if not p.is_file() or p==run/'RUN.json' or '__pycache__' in p.parts or p.suffix in ('.tmp','.lock'):continue
  if p.name in ('publication_validation.txt','publication.json'):continue
  output.append(dict(path=p.relative_to(run).as_posix(),bytes=p.stat().st_size,sha256=digest(p)))
 import numpy,pandas,scipy,numba,pyarrow,sklearn,matplotlib
 environment=dict(python=sys.version,platform=platform.platform(),versions={m.__name__:m.__version__ for m in [numpy,pandas,scipy,numba,pyarrow,sklearn,matplotlib]})
 run_record=dict(schema_version=1,run_id=run.name,status='completed',code_commit=code_commit,command='python run.py bfmd-fatigue',seed=190312,environment=environment,inputs=[dict(path=p.relative_to(ROOT).as_posix(),sha256=digest(p)) for p in inputs],config=dict(path=source.relative_to(ROOT).as_posix(),sha256=digest(source)),split='six outer match folds/two inner folds; independent complete-case six-match LOOCV; no test-based parameter choice',metrics=json.loads((run/'KEY_RESULTS.json').read_text()),outputs=output,limitations=['M3-derived proxies, not measured physiological capacity','Common shot-history state differs from original spatial state','Frozen cost normalization/lookup inherited BFMD exposure','Only 13 complete rallies / six matches','Finite donor, optimizer and MC budgets','Repeated players and exploratory multiple comparisons','Infinite held-out NLL retained without likelihood floor'],source_commits=dict(original_PR33='0cb3a347258323c761c1c7d97776b01a6f91feaa',recovery='933747e5873c1f5be435916cdedd31a4a5c34283',analysis=code_commit),source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(CODE.glob('*.py'))})
 dump(run/'RUN.json',run_record)
 # Retain all original publication metadata while adding this independent topic.
 p=ROOT/'PUBLICATION_MANIFEST.json';m=json.loads(p.read_text());m['modules']['19_bfmd_fatigue_validation']=dict(title='BFMD 실제 운동학·Critical Power 재피팅 및 데이터 한계 검증',code=[],tests=[],standalone_entrypoint='19_bfmd_fatigue_validation/code/recover_summary.py',standalone_tests='python 19_bfmd_fatigue_validation/code/test_research19.py -v',execution_note='Uses preserved PR33 scalar and actual BFMD data; independent complete and imputed cohorts; no Bellman optimization.')
 p.write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 p=ROOT/'README.md';text=p.read_text()
 if '19_bfmd_fatigue_validation/REPORT.md' not in text:text+='\n\n## BFMD 체력 검증\n\n[연구19: 실제 운동학 기반 재피팅·데이터 한계](19_bfmd_fatigue_validation/REPORT.md) — 12경기 nested CV, 독립 완전표본13랠리, 운동학 예측·식별·합성 검증.\n'
 p.write_text(text,encoding='utf-8')
 dump(TOPIC/'RECOVERY_STATUS.json',dict(status='SCIENTIFIC_RESULTS_COMPLETE',completed_objective_selections=432,completed_fold_phase_groups=30,run=run.name,verification='results/runs/'+run.name+'/verification.json',recovery_actions='https://github.com/lollipop190000/badminton_algorithm/actions/runs/47093718038',no_approval_or_merge_performed=True))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--verify-only',action='store_true');ap.add_argument('--code-commit');ap.add_argument('--publish',action='store_true');ap.add_argument('--tests',action='store_true');a=ap.parse_args();run=a.run
 if a.verify_only:command('verify.py','--run',run);return
 for p in [*(run/f'fold{f}/DONE.json' for f in range(6)),*(run/f'complete_case/fold{f}/DONE.json' for f in range(6)),*(run/f'kinematic/aux_fold{f}/DONE.json' for f in range(6)),*(run/f'controls/fold{f}/DONE.json' for f in range(6)),*(run/f'ablation/fold{f}/DONE.json' for f in range(6))]:
  if not p.exists():raise ValueError('Required fitted result missing; refusing implicit refit: '+str(p))
 from validation import aggregate
 if not (run/'oof_summary.csv').exists():aggregate(run)
 if not (run/'complete_case/oof_summary.csv').exists():aggregate(run/'complete_case')
 # The combined parquet can be regenerated losslessly from retained fold files.
 if not (run/'kinematic/oof_predictions.parquet').exists() or not (run/'kinematic/summary.csv').exists():command('validation.py','--stage','kinematic')
 if not (run/'quality/counts.json').exists():command('quality.py')
 for stage,marker in [('states','diagnostics/near_optimal_ranges.csv'),('profile','diagnostics/profile.csv'),('synthetic','synthetic/summary.csv')]:
  if not (run/marker).exists():command('diagnostics.py','--stage',stage)
 if not (run/'kinematic/task_controls/summary.csv').exists():command('task_controls.py')
 for stage,marker in [('mc','mc_precision.csv'),('assumptions','sensitivity/input_assumptions.csv'),('tables','controls/summary.csv')]:
  if not (run/marker).exists():command('final_analysis.py','--stage',stage)
 if not (run/'diagnostics/calibration_preservation.csv').exists():command('calibration_audit.py')
 if not (run/'FIGURES.json').exists() or not (TOPIC/'REPORT.md').exists():command('make_report.py','--run',run)
 command('verify.py','--run',run,'--write')
 if a.tests:
  logs=run/'validation';logs.mkdir(exist_ok=True)
  for label,args in [('retained_tests',[str(ROOT/'run.py'),'test']),('research18_core',['-m','unittest','discover','-s','18_critical_power_capacity','-p','test_core.py','-v']),('repository_rules',['-m','unittest','discover','-s','tools/tests','-v'])]:
   with (logs/(label+'.txt')).open('w') as stream:subprocess.run([sys.executable,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
 commit=a.code_commit or subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
 metadata(run,commit)
 # Create the log before inventory, then validate again after its contents settle.
 log=run/'publication_validation.txt';log.touch(exist_ok=True)
 subprocess.run([sys.executable,'tools/update_manifest.py'],cwd=ROOT,check=True)
 result=subprocess.run([sys.executable,'tools/check_repository.py'],cwd=ROOT,capture_output=True,text=True)
 if result.returncode:raise RuntimeError(result.stdout+result.stderr)
 log.write_text(result.stdout+result.stderr);subprocess.run([sys.executable,'tools/update_manifest.py'],cwd=ROOT,check=True);subprocess.run([sys.executable,'tools/check_repository.py'],cwd=ROOT,check=True)
 if a.publish or os.environ.get('GITHUB_ACTIONS')=='true':
  from publish_results import publish
  publish(['19_bfmd_fatigue_validation','README.md','PUBLICATION_MANIFEST.json','run.py'],True)
 print('Scientific results and repository verification completed',flush=True)
if __name__=='__main__':main()
