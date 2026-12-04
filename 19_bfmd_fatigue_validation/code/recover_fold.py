"""Resume missing fold phases; commit incremental artifacts while computation runs."""
import argparse,os,subprocess,sys,time,traceback,json
from pathlib import Path
from publish_results import ROOT,RUN,publish
CODE=Path(__file__).resolve().parent
def one(script,fold,phase,prefixes):
 log=RUN/(f'recovery_{phase}_fold{fold}.log')
 with log.open('a') as stream:
  proc=subprocess.Popen([sys.executable,str(CODE/script),'--fold',str(fold)]+(['--stage',phase] if script in ('validation.py','diagnostics.py') else []),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
  last=0
  while proc.poll() is None:
   if time.time()-last>=120:
    try:publish(prefixes)
    except Exception:traceback.print_exc()
    last=time.time()
   time.sleep(5)
 if proc.returncode:raise RuntimeError(f'{script} fold{fold} failed; inspect {log}')
 publish(prefixes,True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True);a=ap.parse_args();f=a.fold
 root='19_bfmd_fatigue_validation/results/runs/20261203-bfmd-v1/'
 for script,phase,prefix in [('fit.py','main',f'fold{f}'),('complete_case.py','complete',f'complete_case/fold{f}'),('validation.py','auxiliary',f'kinematic/aux_fold{f}'),('diagnostics.py','controls',f'controls/fold{f}'),('ablation.py','ablation',f'ablation/fold{f}')]:
  one(script,f,phase,[root+prefix])
 print('recovery fold completed',f,flush=True)
if __name__=='__main__':main()
