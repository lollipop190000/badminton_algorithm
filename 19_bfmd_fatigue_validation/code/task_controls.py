"""Separate sensitivity controlling prior motion and post-hoc task direction.
Original observation-link predictions are preserved, never overwritten.
"""
from validation import *

def main():
 run=DEFAULT_RUN;out=run/'kinematic/task_controls';out.mkdir(parents=True,exist_ok=True);d,frames,off=load(run);prior=prior_kernel(run);allrows=[]
 columns=['x0','y0','x1','y1','speed950','speed951','accel950','accel951','brake950','brake951','dt']
 previous=d.groupby('rally_id',sort=False)[columns].shift(1);ending=d.groupby('rally_id',sort=False)[['x0','y0','x1','y1']].shift(-1)
 for fold in range(6):
  path=out/f'fold{fold}.parquet'
  if path.exists():allrows.append(pd.read_parquet(path));continue
  fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());test=d.match.isin(folds(d)[fold]).to_numpy();ch=fr['baseline'];ex=Context(d,frames,off,~test,test,1,4,ch['alpha'],prior,ch['prior_strength']);theta=fr['models']['C-L']['equal']['theta'];tt,ep,sp,*_=ex.fit(theta,1);rows=[]
  for posthoc in (False,True):
   meta,x,fatigue=regression_data(d,ep,sp,tt,~test,posthoc);ix=meta.row.to_numpy(int);p=meta.player.to_numpy(int);extra=[]
   for axis in ('x','y'):
    current=np.where(p==0,d[f'{axis}0'].to_numpy()[ix],d[f'{axis}1'].to_numpy()[ix]);last=np.where(p==0,previous[f'{axis}0'].to_numpy()[ix],previous[f'{axis}1'].to_numpy()[ix]);extra.append((current-last)/previous.dt.to_numpy()[ix])
    if posthoc:
     end=np.where(p==0,ending[f'{axis}0'].to_numpy()[ix],ending[f'{axis}1'].to_numpy()[ix]);extra.extend([end,end-current])
   for name in ('speed95','accel95','brake95'):extra.append(np.where(p==0,previous[name+'0'].to_numpy()[ix],previous[name+'1'].to_numpy()[ix]))
   extra=np.column_stack(extra)
   for target in ('speed95','accel95','brake95','L','time'):
    base=np.column_stack([x[:,:-1] if posthoc and target=='time' else x,extra]);y=meta[target].to_numpy();good=np.isfinite(y);tr=meta.train.to_numpy()&good;va=~meta.train.to_numpy()&good;alpha=choose_ridge(meta,base,y,tr)
    for include in (False,True):
     pred=reg_fit_predict(np.column_stack([base,fatigue]) if include else base,y,tr,va,alpha);r=meta.loc[va,['match','rally_id','stroke_no','player']].copy();r['fold']=fold;r['target']=target;r['posthoc']=posthoc;r['fatigue']=include;r['actual']=y[va];r['prediction']=pred;r['squared_error']=(pred-y[va])**2;r['absolute_error']=abs(pred-y[va]);rows.append(r)
  f=pd.concat(rows,ignore_index=True);f.to_parquet(path,index=False,compression='zstd');allrows.append(f)
 f=pd.concat(allrows,ignore_index=True);f.to_parquet(out/'oof_predictions.parquet',index=False,compression='zstd');summary=[];pairs=[]
 for (target,posthoc),q in f.groupby(['target','posthoc']):
  for fat,z in q.groupby('fatigue'):summary.append(dict(target=target,posthoc=posthoc,fatigue=fat,n=len(z),rmse=np.sqrt(z.squared_error.mean()),mae=z.absolute_error.mean()))
  a=q[q.fatigue].set_index(['match','rally_id','stroke_no','player']);b=q[~q.fatigue].set_index(a.index.names).reindex(a.index);pairs.append(dict(target=target,posthoc=posthoc,**paired(a.squared_error-b.squared_error,a.index.get_level_values('match'))))
 pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
if __name__=='__main__':main()
