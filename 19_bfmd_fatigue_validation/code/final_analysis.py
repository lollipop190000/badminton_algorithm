"""Post-fit statistics and input-assumption sensitivity; never selects on test."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from validation import *

def fair(l,w,length,winner):
 m=l.shape[1];x=np.sort(l,axis=1);p=(w==0).mean(1)
 return {'crps':abs(x-length[:,None]).mean(1)-(x*(2*np.arange(m)-m+1)).sum(1)/(m*(m-1)), 'winner_brier':(p-(winner==0))**2-p*(1-p)/(m-1)}

def mc_audit(run):
 rows=[]
 for fold in range(6):
  root=run/f'fold{fold}/evaluation'
  for path in root.glob('*/equal'):
   if path.parent.name=='Natural':continue
   q=pd.read_parquet(path/'rally.parquet')
   for seed in (SEED+901,SEED+1901,SEED+2901):
    r=q[q.seed==seed]
    with np.load(path/f'ensemble_{seed}.npz') as f:l=f['length'];w=f['winner']
    with np.load(root/f'Natural/equal/ensemble_{seed}.npz') as f:l0=f['length'];w0=f['winner']
    for m in (128,256,512,1024,2048):
     aa=fair(l[:,:m],w[:,:m],r.n_hits.to_numpy()-3,r.winner.to_numpy());bb=fair(l0[:,:m],w0[:,:m],r.n_hits.to_numpy()-3,r.winner.to_numpy())
     for metric in aa:rows.append(dict(fold=fold,model=path.parent.name,seed=seed,mc=m,metric=metric,delta=float(np.mean(aa[metric]-bb[metric])),n=len(r)))
 f=pd.DataFrame(rows);f.to_csv(run/'mc_convergence.csv',index=False);out=[]
 for (model,metric,m),q in f.groupby(['model','metric','mc']):
  vals=np.array([np.average(z.delta,weights=z.n) for _,z in q.groupby('seed')])
  out.append(dict(model=model,metric=metric,mc=m,delta=vals.mean(),seed_min=vals.min(),seed_max=vals.max(),mc_se_estimate=vals.std(ddof=1)/np.sqrt(len(vals)),sign_consistent=bool((vals>=0).all() or (vals<=0).all())))
 pd.DataFrame(out).to_csv(run/'mc_precision.csv',index=False)

def secondary(run):
 controls=[];ab=[];aux=[];ae=[]
 for fold in range(6):
  for p in (run/f'controls/fold{fold}').glob('*/*/metrics.csv'):
   f=pd.read_csv(p);f['control']=p.parent.parent.name;f['fit']=p.parent.name;f['fold']=fold;controls.append(f)
  ab.append(pd.read_parquet(run/f'ablation/fold{fold}/stroke.parquet'))
  aux.append(pd.read_parquet(run/f'kinematic/aux_fold{fold}/predictions.parquet'))
  for p in (run/f'kinematic/aux_fold{fold}/ending_evaluation').glob('*/metrics.csv'):
   f=pd.read_csv(p);f['fit']=p.parent.name;f['fold']=fold;ae.append(f)
 c=pd.concat(controls,ignore_index=True);c.to_csv(run/'controls/fold_metrics.csv',index=False);out=[]
 for (name,fitname),q in c.groupby(['control','fit']):
  r=dict(control=name,fit=fitname)
  for k in ('stroke_nll','joint_nll','stroke_brier','crps','winner_brier'):r[k]=np.average(q[k],weights=q.n_rallies if k in ('crps','winner_brier') else q.n_strokes)
  out.append(r)
 pd.DataFrame(out).to_csv(run/'controls/summary.csv',index=False)
 a=pd.concat(ab,ignore_index=True);a.to_parquet(run/'ablation/oof_stroke.parquet',index=False,compression='zstd');a.groupby(['variant','fit'])[['stroke_nll','joint_nll','stroke_brier']].mean().reset_index().to_csv(run/'ablation/summary.csv',index=False)
 x=pd.concat(aux,ignore_index=True);x['squared_error']=(x.prediction-x.actual)**2;x['absolute_error']=abs(x.prediction-x.actual);x.to_parquet(run/'kinematic/aux_oof_predictions.parquet',index=False,compression='zstd')
 q=x.groupby(['fit','target','fatigue']).agg(n=('actual','size'),mse=('squared_error','mean'),mae=('absolute_error','mean')).reset_index();q['rmse']=np.sqrt(q.mse);q.to_csv(run/'kinematic/aux_summary.csv',index=False);pd.concat(ae,ignore_index=True).to_csv(run/'kinematic/aux_ending.csv',index=False)
 # Preserve all twelve completed synthetic datasets in the merged summary.
 synth=[json.loads(p.read_text()) for p in (run/'synthetic').glob('[BCD]_*_*.json')]
 if len(synth)!=12:raise ValueError('Synthetic recovery incomplete: '+str(len(synth)))
 pd.DataFrame([{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in synth]).to_csv(run/'synthetic/summary.csv',index=False)

def assumptions(run):
 out=run/'sensitivity';out.mkdir(exist_ok=True);d,frames,off=load(run);prior=prior_kernel(run)
 swing=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.to_dict();mean=float(np.mean(list(swing.values())));uniform=frames.copy()
 for i in np.flatnonzero(~d.terminal.to_numpy()):
  lo,hi=off[i:i+2];p=int(d.hitter.iloc[i]);c=swing.get(d.shot_type.iloc[i],mean);n=hi-lo
  uniform[lo:lo+min(n,3),p]-=c/min(n,3);uniform[lo:hi,p]+=c/n
 if np.nanmin(uniform)<-1e-9:raise ValueError('Swing subtraction invalid')
 chunks=[];coff=[0]
 for i in range(len(d)):
  lo,hi=off[i:i+2];q=frames[lo:hi];n=min(8,len(q));a=np.empty((n,2))
  for p in (0,1):
   if n==0:continue
   if not np.isfinite(q[:,p]).all():a[:,p]=np.nan
   else:a[:,p]=np.diff(np.interp(np.linspace(0,len(q),n+1),np.arange(len(q)+1),np.r_[0,np.cumsum(q[:,p])]))
  chunks.append(a);coff.append(coff[-1]+n)
 coarse=np.concatenate(chunks);coff=np.array(coff);allrows=[];allfixed=[];equal=[]
 for fold in range(6):
  target=out/f'fold{fold}.csv';fixedpath=out/f'fixed_fold{fold}.csv'
  if target.exists() and fixedpath.exists():allrows.extend(pd.read_csv(target).to_dict('records'));allfixed.extend(pd.read_csv(fixedpath).to_dict('records'));continue
  fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());ch=fr['baseline'];test=d.match.isin(folds(d)[fold]).to_numpy();tr=~test;rows=[];fixed=[]
  for kind in (0,1,2):
   for k in (8,16):
    ex=Context(d,frames,off,tr,test,kind,k,ch['alpha'],prior,ch['prior_strength'])
    for model in (1,2,3):
     name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model]
     try:rows.append(dict(fold=fold,model=name,assumption='donor_'+str(k),valid=True,**ex.evaluate(fr['models'][name]['equal']['theta'],model,256,SEED+901)))
     except ValueError as e:rows.append(dict(fold=fold,model=name,assumption='donor_'+str(k),valid=False,reason=str(e)))
   ex=Context(d,frames,off,tr,test,kind,4,ch['alpha'],prior,ch['prior_strength'])
   for src in ('B','C','D'):
    for model in (1,2,3):
     name=src+'-'+MODEL_NAMES[model]
     try:fixed.append(dict(fold=fold,input=KIND_NAMES[kind],parameter_source=name,valid=True,**ex.evaluate(fr['models'][name]['equal']['theta'],model,256,SEED+901)))
     except ValueError as e:fixed.append(dict(fold=fold,input=KIND_NAMES[kind],parameter_source=name,valid=False,reason=str(e)))
  for label,wave,offset in [('uniform_swing',uniform,off),('eight_time_bins',coarse,coff)]:
   ex=Context(d,wave,offset,tr,test,2,4,ch['alpha'],prior,ch['prior_strength'])
   for model in (1,2,3):
    name='D-'+MODEL_NAMES[model]
    try:rows.append(dict(fold=fold,model=name,assumption=label,valid=True,**ex.evaluate(fr['models'][name]['equal']['theta'],model,256,SEED+901)))
    except ValueError as e:rows.append(dict(fold=fold,model=name,assumption=label,valid=False,reason=str(e)))
  pd.DataFrame(rows).to_csv(target,index=False);pd.DataFrame(fixed).to_csv(fixedpath,index=False);allrows.extend(rows);allfixed.extend(fixed);print('assumptions fold',fold,flush=True)
 pd.DataFrame(allrows).to_csv(out/'input_assumptions.csv',index=False);pd.DataFrame(allfixed).to_csv(out/'fixed_parameter_inputs.csv',index=False)
 for fold in range(6):
  a=pd.read_parquet(run/f'fold{fold}/cost_C.parquet');b=pd.read_parquet(run/f'fold{fold}/cost_D.parquet');equal.append(dict(fold=fold,max_abs_total_difference=float(np.nanmax(abs(a[['cost0','cost1']].to_numpy()-b[['cost0','cost1']].to_numpy())))))
 pd.DataFrame(equal).to_csv(out/'equal_total_cost_checks.csv',index=False)

def cohorts(run):
 out=run/'sensitivity';out.mkdir(exist_ok=True);d,_,_=load(run);ss=pd.read_parquet(run/'oof_stroke.parquet');r=pd.read_csv(run/'rally_audit.csv');r['coverage']=1-r.missing_transitions/(r.n_hits-1).replace(0,np.nan);ss['quality']=pd.cut(ss.rally_id.map(r.set_index('rally_id').coverage),[-.001,.25,.5,.75,1.001])
 base=ss[(ss.model=='Natural')&(ss.objective=='equal')].set_index(['match','rally_id','stroke_no']);rows=[]
 for (name,quality),q in ss[(ss.objective=='equal')&(ss.model!='Natural')].groupby(['model','quality'],observed=True):
  q=q.set_index(base.index.names);delta=q.stroke_nll-base.reindex(q.index).stroke_nll
  if np.isfinite(delta).all():rows.append(dict(model=name,quality=str(quality),n=len(q),**paired(delta,q.index.get_level_values('match'))))
 pd.DataFrame(rows).to_csv(out/'quality_strata.csv',index=False)
 q=pd.read_parquet(run/'kinematic/oof_predictions.parquet');q=q[(q.model=='C-L')&~q.posthoc].copy();rosters={f:set(d.loc[~d.match.isin(folds(d)[f]),'hitter_name']) for f in range(6)};q['unseen_player']=[p not in rosters[f] for p,f in zip(q.player_name,q.fold)];q.groupby(['target','fatigue','unseen_player']).agg(n=('actual','size'),mse=('squared_error','mean'),mae=('absolute_error','mean')).reset_index().to_csv(out/'player_generalization.csv',index=False)
 e=pd.read_csv(run/'match_effects.csv');rows=[]
 for (model,obj,metric),q in e.groupby(['model','objective','metric']):
  if len(q)<3:continue
  se=q.delta.std(ddof=1)/np.sqrt(len(q));rows.append(dict(model=model,objective=obj,metric=metric,n_matches=len(q),cluster_se=se,approx_MDE_80pct=(t.ppf(.975,len(q)-1)+.841621)*se,scope='post-hoc precision approximation; independent-match assumption'))
 pd.DataFrame(rows).to_csv(out/'precision_limits.csv',index=False)
 source=ROOT/'18_critical_power_capacity/results/stage2-20261203';b=pd.read_csv(source/'M-Natural_stroke.csv');rows=[]
 for name in ('M-Logistic','M-Additional','M-Calibrated'):
  q=pd.read_csv(source/(name+'_stroke.csv'))
  if not q.match_id.equals(b.match_id):raise ValueError('ShuttleSet paired order mismatch')
  a=pd.DataFrame(dict(match=b.match_id,n0=b.stroke_nll,n=q.stroke_nll)).groupby('match').agg(['sum','count']);rng=np.random.default_rng(SEED)
  for rep in range(300):
   z=a.loc[rng.choice(a.index.to_numpy(),12,replace=False)];n0=z[('n0','sum')].sum()/z[('n0','count')].sum();n=z[('n','sum')].sum()/z[('n','count')].sum();rows.append(dict(model=name,rep=rep,nll0=n0,nll=n,relative_improvement=(n0-n)/n0,scope='12 evaluation matches only; no 12-match retraining'))
 pd.DataFrame(rows).to_csv(out/'shuttleset_12match_evaluation.csv',index=False)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--stage',choices=['mc','assumptions','tables','all'],default='all');a=ap.parse_args()
 if a.stage in ('mc','all'):mc_audit(a.run)
 if a.stage in ('assumptions','all'):assumptions(a.run)
 if a.stage in ('tables','all'):secondary(a.run);cohorts(a.run)
if __name__=='__main__':main()
