"""Match-paired inference and prospective/post-hoc kinematic prediction.

No target transition contributes to its own pre-transition fatigue state.
The kinematic regression is an observation link, not a new terminal model.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fit import *


def paired(d,match,seed=SEED):
    q=pd.DataFrame(dict(delta=np.asarray(d),match=np.asarray(match))).groupby('match').delta.agg(['sum','count','mean'])
    q=q.replace([np.inf,-np.inf],np.nan).dropna()
    rng=np.random.default_rng(seed);ix=rng.integers(len(q),size=(5000,len(q)))
    v=q['sum'].to_numpy()[ix].sum(1)/q['count'].to_numpy()[ix].sum(1)
    values=q['mean'].to_numpy();signs=np.array(list(itertools.product((-1.,1.),repeat=len(q))))
    observed=abs(values.mean());null=abs((signs*values).mean(1))
    return dict(delta=float(np.sum(q['sum'])/np.sum(q['count'])),lo95=float(np.quantile(v,.025)),hi95=float(np.quantile(v,.975)),match_macro_delta=float(values.mean()),permutation_p=float((null>=observed-1e-15).mean()),n_matches=len(q),positive_matches=int((values>0).sum()),negative_matches=int((values<0).sum()))


def aggregate(run):
    strokes=[];rallies=[];metrics_all=[];frozen=[]
    for fold in range(6):
        f=run/f'fold{fold}'
        if not (f/'DONE.json').exists():raise ValueError('Outer fold not complete: '+str(fold))
        fr=json.loads((f/'FROZEN.json').read_text())
        for name,objs in fr['models'].items():
            for obj,sel in objs.items():frozen.append(dict(fold=fold,model=name,objective=obj,**{f'param{j}':v for j,v in enumerate(sel['theta'])},inner_objective=sel['inner_objective']))
        for p in (f/'evaluation').glob('*/*/DONE.json'):
            obj=p.parent.name;name=p.parent.parent.name
            s=pd.read_parquet(p.parent/'stroke.parquet');s['fold']=fold;s['model']=name;s['objective']=obj;strokes.append(s)
            r=pd.read_parquet(p.parent/'rally.parquet');r['fold']=fold;r['model']=name;r['objective']=obj;rallies.append(r)
            m=pd.read_csv(p.parent/'metrics.csv');m['fold']=fold;m['model']=name;metrics_all.append(m)
    ss=pd.concat(strokes,ignore_index=True);rr=pd.concat(rallies,ignore_index=True)
    ss.to_parquet(run/'oof_stroke.parquet',index=False,compression='zstd');rr.to_parquet(run/'oof_rally.parquet',index=False,compression='zstd')
    pd.DataFrame(frozen).to_csv(run/'frozen_parameters.csv',index=False);pd.concat(metrics_all).to_csv(run/'fold_metrics.csv',index=False)
    # Average seeds before match sampling; keep MC spread separately.
    rmean=rr.groupby(['model','objective','fold','match','rally_id'],as_index=False)[['crps','winner_brier','p_A','pred_mean_length','n_hits']].mean()
    base_s=ss[(ss.model=='Natural')&(ss.objective=='equal')].set_index(['match','rally_id','stroke_no'])
    base_r=rmean[(rmean.model=='Natural')&(rmean.objective=='equal')].set_index(['match','rally_id'])
    comparisons=[];permatch=[];summary=[]
    for (model,obj),s in ss.groupby(['model','objective']):
        r=rmean[(rmean.model==model)&(rmean.objective==obj)]
        summary.append(dict(model=model,objective=obj,n_strokes=len(s),n_rallies=len(r),**{k:float(s[k].mean()) for k in ('stroke_nll','joint_nll','stroke_brier')},**{k:float(r[k].mean()) for k in ('crps','winner_brier','pred_mean_length')},actual_mean_length=float((r.n_hits-3).mean())))
        if model=='Natural':continue
        a=s.set_index(['match','rally_id','stroke_no']);b=base_s.reindex(a.index)
        for metric in ('stroke_nll','joint_nll','stroke_brier'):
            diff=a[metric]-b[metric]
            if np.isfinite(diff).all():
                comparisons.append(dict(model=model,objective=obj,metric=metric,**paired(diff,a.index.get_level_values('match'))))
                for match,delta in diff.groupby(level='match').mean().items():permatch.append(dict(model=model,objective=obj,metric=metric,match=match,delta=delta))
            else:comparisons.append(dict(model=model,objective=obj,metric=metric,delta=None,status='infinite held-out loss; no probability clipping'))
        a=r.set_index(['match','rally_id']);b=base_r.reindex(a.index)
        for metric in ('crps','winner_brier'):
            diff=a[metric]-b[metric];comparisons.append(dict(model=model,objective=obj,metric=metric,**paired(diff,a.index.get_level_values('match'))))
            for match,delta in diff.groupby(level='match').mean().items():permatch.append(dict(model=model,objective=obj,metric=metric,match=match,delta=delta))
    pd.DataFrame(summary).to_csv(run/'oof_summary.csv',index=False);pd.DataFrame(comparisons).to_csv(run/'paired_statistics.csv',index=False);pd.DataFrame(permatch).to_csv(run/'match_effects.csv',index=False)
    # Direct paired within-BFMD C-B and D-C contrasts, same folds and samples.
    contrasts=[]
    for suffix in ('L','A','C'):
        for left,right in [('C','B'),('D','C')]:
            a=ss[(ss.model==left+'-'+suffix)&(ss.objective=='equal')].set_index(['match','rally_id','stroke_no'])
            b=ss[(ss.model==right+'-'+suffix)&(ss.objective=='equal')].set_index(a.index.names).reindex(a.index)
            for metric in ('stroke_nll','joint_nll','stroke_brier'):
                diff=a[metric]-b[metric]
                if np.isfinite(diff).all():contrasts.append(dict(contrast=left+'-'+right,link=suffix,metric=metric,**paired(diff,a.index.get_level_values('match'))))
            a=rmean[(rmean.model==left+'-'+suffix)&(rmean.objective=='equal')].set_index(['match','rally_id']);b=rmean[(rmean.model==right+'-'+suffix)&(rmean.objective=='equal')].set_index(a.index.names).reindex(a.index)
            for metric in ('crps','winner_brier'):
                diff=a[metric]-b[metric];contrasts.append(dict(contrast=left+'-'+right,link=suffix,metric=metric,**paired(diff,a.index.get_level_values('match'))))
    pd.DataFrame(contrasts).to_csv(run/'cost_contrasts.csv',index=False)
    # Calibration uses all OOF strokes, with training-selected models untouched.
    cal=[]
    for model,s in ss[ss.objective=='equal'].groupby('model'):
        for event,prob in [(0,s.p0),(1,s.p1),(2,s[[f'p{i}' for i in range(2,N+2)]].sum(1))]:
            bins=pd.cut(prob,np.linspace(0,1,11),include_lowest=True)
            frame=pd.DataFrame(dict(prob=prob,truth=(s.event==event).astype(float),bin=bins))
            for name,q in frame.groupby('bin',observed=True):cal.append(dict(model=model,event=event,bin=str(name),n=len(q),pred=q.prob.mean(),observed=q.truth.mean()))
    pd.DataFrame(cal).to_csv(run/'calibration.csv',index=False)
    return ss,rr


def regression_data(d,ep,sp,theta,train,posthoc=False):
    # Only measured performance targets; neither missing costs nor targets become zero.
    frames=[];matrices=[]
    names=sorted(d.loc[train,'hitter_name'].unique())
    # A/B is a per-match identity: recover both player names through hitter rows.
    player_names=d.groupby(['match','hitter']).hitter_name.first().to_dict()
    for p in (0,1):
        y=d[f'speed95{p}'].to_numpy();ok=(~d.terminal.to_numpy())&np.isfinite(y)
        ix=np.flatnonzero(ok);q=d.iloc[ix]
        identities=np.array([player_names.get((m,p),'unknown') for m in q.match])
        columns=[q[f'x{p}'].to_numpy(),q[f'y{p}'].to_numpy(),q[f'x{1-p}'].to_numpy(),q[f'y{1-p}'].to_numpy(),(q.hitter.to_numpy()==p).astype(float),np.log1p(q.stroke_no.to_numpy()),q.elapsed.to_numpy()]
        columns += [(identities==name).astype(float) for name in names]
        columns += [(q.action.to_numpy()==a).astype(float) for a in range(N)]
        for lag in (1,2,3):
            code=(q.state.to_numpy()//N**(lag-1))%N
            columns += [(code==a).astype(float) for a in range(N)]
        if posthoc:columns += [q[f'd{p}'].to_numpy(),q.dt.to_numpy()]
        base=np.column_stack(columns)
        cap=theta[1]*ep[ix,p]/theta[0]
        extra=np.column_stack([ep[ix,p]/theta[0],sp[ix,p]/theta[1],np.divide(sp[ix,p],cap,out=np.zeros(len(ix)),where=cap>1e-12),(cap<=1e-12).astype(float)])
        meta=q[['match','rally_id','stroke_no','action','elapsed','observed_pair']].copy();meta['row']=ix;meta['player']=p;meta['player_name']=identities;meta['train']=train[ix]
        for target in ('speed95','accel95','brake95','L'):meta[target]=d[f'{target}{p}'].to_numpy()[ix]
        meta['time']=q.dt.to_numpy()
        frames.append(meta);matrices.append((base,extra))
    return pd.concat(frames,ignore_index=True),np.vstack([x[0] for x in matrices]),np.vstack([x[1] for x in matrices])


def reg_fit_predict(x,y,train,test,alpha,return_model=False):
    model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=alpha))
    model.fit(x[train],y[train]);pred=model.predict(x[test])
    return (pred,model) if return_model else pred


def link_parameters(model):
    imp=model.named_steps['simpleimputer'];scale=model.named_steps['standardscaler'];ridge=model.named_steps['ridge']
    return json_safe(dict(imputer_statistics=imp.statistics_,missing_indicators=imp.indicator_.features_ if imp.indicator_ is not None else [],mean=scale.mean_,scale=scale.scale_,coef=ridge.coef_,intercept=float(ridge.intercept_)))


def choose_ridge(meta,x,y,train):
    names=sorted(meta.loc[train,'match'].unique());validnames=set(names[::2]);va=meta.match.isin(validnames).to_numpy()&train;tr=train&~va
    choices=[]
    for alpha in (.1,1.,10.,100.):
        pred=reg_fit_predict(x,y,tr,va,alpha);choices.append((np.mean((pred-y[va])**2),alpha))
    return min(choices)[1]


def kinematic_validation(run):
    folder=run/'kinematic';folder.mkdir(exist_ok=True)
    d,fc,off=load(run);outer=folds(d);prior=prior_kernel(run);predictions=[];aux=[]
    for fold in range(6):
        output=folder/f'fold{fold}_predictions.parquet'
        if output.exists():predictions.append(pd.read_parquet(output));continue
        fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());test=d.match.isin(outer[fold]).to_numpy();tr=~test;choice=fr['baseline'];allrows=[];links=[]
        for kind in (0,1,2):
            ex=Context(d,fc,off,tr,test,kind,4,choice['alpha'],prior,choice['prior_strength'])
            for model in (1,2,3):
                name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model];theta=fr['models'][name]['equal']['theta'];theta,ep,sp,*_=ex.fit(theta,model)
                for posthoc in (False,True):
                    meta,x,extra=regression_data(d,ep,sp,theta,tr,posthoc)
                    for target in ('speed95','accel95','brake95','L','time'):
                        # Do not predict time from time itself in post-hoc controls.
                        xx=x[:,:-1] if posthoc and target=='time' else x
                        y=meta[target].to_numpy();good=np.isfinite(y);train=meta.train.to_numpy()&good;testmask=~meta.train.to_numpy()&good
                        alpha=choose_ridge(meta,xx,y,train)
                        for fatigue in (False,True):
                            cov=np.column_stack([xx,extra]) if fatigue else xx
                            pred,reg=reg_fit_predict(cov,y,train,testmask,alpha,True)
                            links.append(dict(model=name,target=target,posthoc=posthoc,fatigue=fatigue,alpha=alpha,player_vocabulary=sorted(d.loc[tr,'hitter_name'].unique()),parameters=link_parameters(reg)))
                            rr=meta.loc[testmask,['match','rally_id','stroke_no','row','player','player_name','observed_pair']].copy()
                            rr['fold']=fold;rr['model']=name;rr['target']=target;rr['posthoc']=posthoc;rr['fatigue']=fatigue;rr['alpha']=alpha;rr['actual']=y[testmask];rr['prediction']=pred;rr['squared_error']=(pred-y[testmask])**2;rr['absolute_error']=abs(pred-y[testmask]);allrows.append(rr)
        result=pd.concat(allrows,ignore_index=True);result.to_parquet(output,index=False,compression='zstd');dump(folder/f'fold{fold}_links.json',links);predictions.append(result);print('kinematic prediction fold',fold,flush=True)
    full=pd.concat(predictions,ignore_index=True);full.to_parquet(folder/'oof_predictions.parquet',index=False,compression='zstd')
    summaries=[];comparisons=[]
    keys=['model','target','posthoc']
    for key,q in full.groupby(keys):
        for fatigue,part in q.groupby('fatigue'):
            summaries.append(dict(zip(keys,key),fatigue=fatigue,n=len(part),rmse=float(np.sqrt(part.squared_error.mean())),mae=float(part.absolute_error.mean()),oof_r2=float(1-part.squared_error.sum()/((part.actual-part.actual.mean())**2).sum())))
        a=q[q.fatigue].set_index(['match','rally_id','stroke_no','player']);b=q[~q.fatigue].set_index(a.index.names).reindex(a.index)
        comparisons.append(dict(zip(keys,key),**paired(a.squared_error-b.squared_error,a.index.get_level_values('match'))))
    pd.DataFrame(summaries).to_csv(folder/'summary.csv',index=False);pd.DataFrame(comparisons).to_csv(folder/'paired.csv',index=False)
    return full


def auxiliary_fit(run,fold):
    """Re-fit three physical parameters using train-only performance errors.

    A common Ridge observation link adds four fatigue covariates. Terminal
    Logistic sensitivities are the separately frozen training-only values.
    """
    folder=run/'kinematic'/f'aux_fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'DONE.json').exists():return
    d,fc,off=load(run);test=d.match.isin(folds(d)[fold]).to_numpy();train=~test;prior=prior_kernel(run)
    frozen=json.loads((run/f'fold{fold}/FROZEN.json').read_text());choice=frozen['baseline'];theta_end=np.array(frozen['models']['C-L']['equal']['theta'])
    names=sorted(d.loc[train,'match'].unique());parts=[names[::2],names[1::2]]
    contexts=[];designs=[]
    for names in parts:
        va=d.match.isin(names).to_numpy();ex=Context(d,fc,off,train&~va,va,1,4,choice['alpha'],prior,choice['prior_strength']);contexts.append(ex)
        theta,ep,sp,*_=ex.fit(theta_end,1);meta,x,_=regression_data(d,ep,sp,theta,ex.train)
        targets=[]
        for target in ('speed95','accel95'):
            y=meta[target].to_numpy();good=np.isfinite(y);tr=meta.train.to_numpy()&good;v=meta.match.isin(names).to_numpy()&good
            alpha=choose_ridge(meta,x,y,tr);base=reg_fit_predict(x,y,tr,v,alpha);den=float(np.mean((base-y[v])**2));targets.append((y,tr,v,alpha,den))
        designs.append((meta,x,targets))
    ledger=folder/'candidates.jsonl';cache={}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            r=json.loads(line);cache[tuple(r['theta'])]=r
    scales=np.exp(np.mean([np.log(ex.scales) for ex in contexts],axis=0))
    baseline_nll=[ex.evaluate(theta_end,0)['stroke_nll'] for ex in contexts]
    def evaluate(physical):
        theta=np.r_[physical,theta_end[3:]];key=tuple(theta)
        if key in cache:return cache[key]
        kin=[];nll=[]
        for ex,(meta,x,targets),den in zip(contexts,designs,baseline_nll):
            tt,ep,sp,*_=ex.fit(theta,1);ix=meta.row.to_numpy(int);pl=meta.player.to_numpy(int);cap=tt[1]*ep[ix,pl]/tt[0]
            extra=np.column_stack([ep[ix,pl]/tt[0],sp[ix,pl]/tt[1],np.divide(sp[ix,pl],cap,out=np.zeros(len(ix)),where=cap>1e-12),(cap<=1e-12).astype(float)])
            xx=np.column_stack([x,extra])
            for y,tr,va,alpha,base in targets:
                pred=reg_fit_predict(xx,y,tr,va,alpha);kin.append(float(np.mean((pred-y[va])**2)/base))
            nll.append(ex.evaluate(theta,1)['stroke_nll']/den)
        rec=dict(theta=theta.tolist(),kinematic_objective=float(np.mean(kin)),ending_objective=float(np.mean(nll)))
        with ledger.open('a') as f:f.write(json.dumps(rec)+'\n');f.flush()
        cache[key]=rec;return rec
    selected={};optim=[]
    for name in ('kinematic','joint'):
        def fun(x):
            r=evaluate(scales*np.exp(x));return r['kinematic_objective'] if name=='kinematic' else (r['kinematic_objective']+r['ending_objective'])/2
        evaluate(theta_end[:3]);evaluate(scales*1e6)
        for restart in range(2):
            res=differential_evolution(fun,[(-6.9,9.21)]*3,seed=SEED+fold*10+restart,maxiter=20,popsize=6,polish=False,tol=2e-4)
            optim.append(dict(objective=name,restart=restart,message=str(res.message),success=bool(res.success),nfev=int(res.nfev)))
        best=min(cache.values(),key=lambda r:r['kinematic_objective'] if name=='kinematic' else (r['kinematic_objective']+r['ending_objective'])/2);selected[name]=best
    profiles=[]
    for name,center_rec in selected.items():
        center=np.log(np.array(center_rec['theta'][:3])/scales)
        for axis in range(3):
            free=[j for j in range(3) if j!=axis]
            for shift in (-3.,-1.5,0.,1.5,3.):
                fixed=center[axis]+shift
                def prof_fun(v):
                    x=center.copy();x[axis]=fixed;x[free]=v;r=evaluate(scales*np.exp(x))
                    return r['kinematic_objective'] if name=='kinematic' else (r['kinematic_objective']+r['ending_objective'])/2
                opt=minimize(prof_fun,center[free],method='Powell',bounds=[(-9,12)]*2,options={'maxfev':60,'xtol':1e-3,'ftol':1e-6})
                profiles.append(dict(fit=name,axis=axis,fixed=float(scales[axis]*np.exp(fixed)),log_shift=shift,objective=float(opt.fun),success=bool(opt.success),nfev=int(opt.nfev)))
                pd.DataFrame(profiles).to_csv(folder/'profile.csv',index=False)
    # Profile search remains entirely inside training matches.
    for name in selected:
        selected[name]=min(cache.values(),key=lambda r:r['kinematic_objective'] if name=='kinematic' else (r['kinematic_objective']+r['ending_objective'])/2)
    dump(folder/'FROZEN.json',dict(selected=selected,optimizers=optim,link='Ridge on prospective task + four pre-transition fatigue covariates',free_physical_parameters=3,terminal_beta='fixed from the end-event inner-selected Logistic model',kinematic_targets=['speed95','accel95']))
    ex=Context(d,fc,off,train,test,1,4,choice['alpha'],prior,choice['prior_strength']);results=[]
    jac=[];links=[]
    for name,rec in dict(ending=dict(theta=theta_end.tolist()),**selected).items():
        theta=rec['theta'];tt,ep,sp,*_=ex.fit(theta,1);meta,x,extra=regression_data(d,ep,sp,tt,train)
        for target in ('speed95','accel95'):
            y=meta[target].to_numpy();good=np.isfinite(y);tr=meta.train.to_numpy()&good;va=~meta.train.to_numpy()&good;alpha=choose_ridge(meta,x,y,tr)
            for fatigue in (False,True):
                pred,reg=reg_fit_predict(np.column_stack([x,extra]) if fatigue else x,y,tr,va,alpha,True)
                links.append(dict(fit=name,target=target,fatigue=fatigue,alpha=alpha,parameters=link_parameters(reg)))
                r=meta.loc[va,['match','rally_id','stroke_no','player']].copy();r['fit']=name;r['target']=target;r['fatigue']=fatigue;r['actual']=y[va];r['prediction']=pred;r['fold']=fold;results.append(r)
            derivatives=[]
            for axis in range(3):
                pp=[]
                for shift in (-.005,.005):
                    pert=np.array(theta);pert[axis]*=np.exp(shift)
                    ee,ss,_=replay(ex.new,ex.h,ex.terminal,ex.cost,ex.dt,ex.frames,ex.off,pert,1)
                    ix=meta.row.to_numpy(int);pl=meta.player.to_numpy(int);cap=pert[1]*ee[ix,pl]/pert[0]
                    fx=np.column_stack([ee[ix,pl]/pert[0],ss[ix,pl]/pert[1],np.divide(ss[ix,pl],cap,out=np.zeros(len(ix)),where=cap>1e-12),(cap<=1e-12).astype(float)])
                    pp.append(reg_fit_predict(np.column_stack([x,fx]),y,tr,va,alpha))
                derivatives.append((pp[1]-pp[0])/.01)
            values=np.linalg.svd(np.column_stack(derivatives),compute_uv=False)
            for j,s in enumerate(values):jac.append(dict(fit=name,target=target,index=j,singular_value=float(s),condition=float(values[0]/values[-1]) if values[-1]>0 else None,rank=int((values>values[0]*1e-8).sum())))
        save_evaluation(ex,theta,1,folder/'ending_evaluation'/name,512,[SEED+901],'auxiliary_'+name)
    pd.concat(results,ignore_index=True).to_parquet(folder/'predictions.parquet',index=False,compression='zstd')
    pd.DataFrame(jac).to_csv(folder/'jacobian.csv',index=False);dump(folder/'link_parameters.json',links)
    dump(folder/'DONE.json',dict(fold=fold,candidates=len(cache),FROZEN_sha256=digest(folder/'FROZEN.json')))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--stage',choices=['aggregate','kinematic','auxiliary','all'],default='all');ap.add_argument('--fold',type=int);a=ap.parse_args()
    if a.stage in ('aggregate','all'):aggregate(a.run)
    if a.stage in ('kinematic','all'):kinematic_validation(a.run)
    if a.stage in ('auxiliary','all'):
        for fold in (range(6) if a.fold is None else [a.fold]):auxiliary_fit(a.run,fold)


if __name__=='__main__':main()
