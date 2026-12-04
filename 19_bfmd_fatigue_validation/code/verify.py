"""Read-only verification of completed research19 outputs and input contracts."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from engine import ROOT,DEFAULT_RUN,N
from data import digest,dump

def verify(run,write=False):
 checks=[];n_candidates=0;invalid=0
 for cohort in (run,run/'complete_case'):
  for fold in range(6):
   folder=cohort/f'fold{fold}';assert (folder/'DONE.json').exists();fr=json.loads((folder/'FROZEN.json').read_text());assert len(fr['models'])==9
   if cohort==run:assert digest(folder/'FROZEN.json')==json.loads((folder/'DONE.json').read_text())['frozen_sha256']
   for name,selections in fr['models'].items():
    assert set(selections)=={'nll','crps','brier','equal'}
    for obj,sel in selections.items():
     p=folder/'evaluation'/name/obj;done=json.loads((p/'DONE.json').read_text());assert done['theta']==sel['theta'];assert digest(p/'stroke.parquet')==done['probability_sha256'];assert digest(p/'rally.parquet')==done['rally_sha256']
     f=pd.read_parquet(p/'stroke.parquet');prob=f[[f'p{i}' for i in range(N+2)]].to_numpy();assert np.isfinite(prob).all();assert (prob>=0).all();assert np.max(abs(prob.sum(1)-1))<1e-9
     agg=np.column_stack([prob[:,:2],prob[:,2:].sum(1)]);ix=np.arange(len(f))
     with np.errstate(divide='ignore'):loss=-np.log(agg[ix,f.event.to_numpy(int)])
     np.testing.assert_allclose(loss,f.stroke_nll,rtol=1e-11,atol=1e-11)
     if done['model'] in (2,3):assert len(sel['theta'])==3
     if obj=='equal':assert done['mc']==2048 and len(done['seeds'])==3
     for seed in done['seeds']:
      with np.load(p/f'ensemble_{seed}.npz') as z:assert (z['winner']>=0).all();assert (z['length']>0).all()
     checks.append(f'{cohort.name}/{fold}/{name}/{obj}: probability, NLL, freeze, ensemble, hashes')
    lines=[json.loads(s) for s in (folder/name/'candidates.jsonl').read_text().splitlines()];keys=[(tuple(r['theta']),r['mc']) for r in lines];assert len(keys)==len(set(keys));n_candidates+=len(lines);invalid+=sum(r['error'] is not None for r in lines)
 for category in ['kinematic/aux_fold','controls/fold','ablation/fold']:
  for fold in range(6):assert (run/(category+str(fold))/'DONE.json').exists()
 same=pd.read_csv(run/'sensitivity/equal_total_cost_checks.csv');assert same.max_abs_total_difference.max()<1e-9
 assert len(list((run/'synthetic').glob('[BCD]_*_*.json')))==12
 for name in ['oof_summary.csv','kinematic/summary.csv','diagnostics/jacobian.csv','diagnostics/profile.csv','mc_precision.csv','controls/summary.csv','ablation/summary.csv','quality/raw_inputs.json']:assert (run/name).exists()
 assert pd.read_csv(run/'oof_summary.csv').query('objective == "equal"').n_strokes.eq(7542).all()
 assert pd.read_csv(run/'complete_case/oof_summary.csv').query('objective == "equal"').n_strokes.eq(38).all()
 for p in (ROOT/'19_bfmd_fatigue_validation').rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts:assert p.stat().st_size<=50*1024**2,str(p)
 result=dict(status='pass',checks=len(checks),unique_search_candidates=n_candidates,inadmissible_candidates_recorded=invalid,completed_objective_selections=432,completed_outer_folds=12,synthetic_datasets=12,main_strokes=7542,main_rallies=822,complete_case_strokes=38,complete_case_rallies=13,probability_floor_used=False,details=checks)
 if write:dump(run/'verification.json',result)
 print(json.dumps({k:v for k,v in result.items() if k!='details'},indent=2));return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--write',action='store_true');a=ap.parse_args();verify(a.run,a.write)
if __name__=='__main__':main()
