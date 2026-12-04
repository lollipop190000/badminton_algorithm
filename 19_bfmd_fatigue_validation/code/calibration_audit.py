"""Training WLQ preservation and held-out zero-support audit; no refitting."""
from validation import *

def main():
 run=DEFAULT_RUN;d,fc,off=load(run);prior=prior_kernel(run);rows=[]
 for fold in range(6):
  target=run/f'diagnostics/calibration_fold{fold}.csv'
  if target.exists():rows.extend(pd.read_csv(target).to_dict('records'));continue
  fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());ch=fr['baseline'];test=d.match.isin(folds(d)[fold]).to_numpy();current=[]
  for kind in (0,1,2):
   ex=Context(d,fc,off,~test,test,kind,4,ch['alpha'],prior,ch['prior_strength']);ix=np.flatnonzero(ex.train&d.valid_event.to_numpy());groups=ex.groups[ix]
   for model in (1,2,3):
    name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model];theta=fr['models'][name]['equal']['theta'];theta,ep,sp,la,lb,latent,_=ex.fit(theta,model)
    prob=predict(ix,ex.groups,ex.h,ep,sp,theta,model,kind,ex.base,la,lb,latent,ex.donors,ex.cost,ex.dt,ex.frames,ex.off)
    frame=pd.DataFrame(prob,columns=[f'p{i}' for i in range(N+2)]);frame['g']=groups;avg=frame.groupby('g').mean();reference=ex.base[avg.index.to_numpy(int)];err=avg.to_numpy()-reference
    delta=prob-ex.base[groups]
    current.append(dict(fold=fold,model=name,n_train_visits=len(ix),n_groups=len(avg),max_group_mean_L_error=float(abs(err[:,0]).max()),max_group_mean_W_error=float(abs(err[:,1]).max()),max_group_mean_Q_error=float(abs(err[:,2:]).max()),mean_added_W=float(delta[:,1].mean()),mean_absolute_WLQ_change=float(abs(delta).mean()),max_absolute_WLQ_change=float(abs(delta).max()),probability_min=float(prob.min())))
  pd.DataFrame(current).to_csv(target,index=False);rows.extend(current)
 pd.DataFrame(rows).to_csv(run/'diagnostics/calibration_preservation.csv',index=False)
 out=[]
 for name in ('oof_stroke.parquet','complete_case/oof_stroke.parquet'):
  f=pd.read_parquet(run/name);f['cohort']='full' if '/' not in name else 'complete'
  for (model,obj),q in f.groupby(['model','objective']):out.append(dict(cohort=q.cohort.iloc[0],model=model,objective=obj,n=len(q),infinite_stroke_nll=int(np.isinf(q.stroke_nll).sum()),infinite_joint_nll=int(np.isinf(q.joint_nll).sum())))
 pd.DataFrame(out).to_csv(run/'diagnostics/zero_support.csv',index=False)
if __name__=='__main__':main()
