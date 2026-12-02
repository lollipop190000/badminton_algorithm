"""Training S0 fits, validation hyperparameters, frozen historical-test evaluation."""
from dataclasses import asdict
import itertools,json,time
import numpy as np
import pandas as pd
from . import TOPIC,NATURAL,PRIOR,KEY,RALLY,write_json
from .model import Parameters,replay,replay_arrays,arrays,probabilities,valid_destinations,DemandCDF,classification,timing_rows,ceiling

def score(y,p):
    actual=p[np.arange(len(y)),y];zeros=int((actual<=0).sum())
    loss=float(-np.log(actual).mean()) if not zeros else np.inf
    return dict(n=len(y),log_loss=loss,brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),zero_probabilities=zeros)

def load(out):
    f=pd.read_parquet(out/'estimated_stroke_demands.parquet')
    k=dict(np.load(NATURAL/'natural_kernel.npz'));d=dict(np.load(out/'joint_demand_kernel.npz'))
    dest=valid_destinations(f)
    st=f.state.clip(0,4095).to_numpy(int);a=f.action.clip(lower=0).to_numpy(int)
    base=k['event'][st,a]
    return f,k,d,dest,base

def run(out):
    config=json.loads((TOPIC/'code/configs/capacity_terminal.json').read_text());f,k,d,dest,base=load(out)
    cdf=DemandCDF(d['loads'],float(d['sigma']),config['cdf_points'])
    np.savez_compressed(out/'terminal_probability_kernel.npz',destination=dest,**k)
    aa=arrays(f);h=aa[1];idx=np.arange(len(f));y=f.event.to_numpy(int)
    eligible=f.eligible.to_numpy()&f.action.ge(0).to_numpy();train=f.split.eq('train').to_numpy();dev=f.split.eq('validation').to_numpy()
    scales=json.loads((PRIOR/'training_scales.json').read_text());Eunit=scales['Eunit']
    path=out/'capacity_development_grid.csv';rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={int(r['candidate']) for r in rows};number=0;t0=time.time()
    for variant in config['variants']:
        egrid=[5] if variant!='long_short' else config['E0_train_Q95_multiples']
        tgrid=[1.] if variant in ['static','no_recovery'] else config['tau_s']
        for em,tau in itertools.product(egrid,tgrid):
            for s0 in config['S0_equivalent_m']:
                number+=1
                if number in done:continue
                p=Parameters(Eunit*em,s0,tau,config['floor'],variant)
                E,S,m=replay_arrays(*aa,p.E0,p.S0,p.tau,p.floor,config['variants'].index(variant))
                pr,q=probabilities(f,base,dest,cdf,S)
                rec=dict(candidate=number,variant=variant,E0=p.E0,S0=p.S0,tau=p.tau,floor=p.floor,em=em)
                for name,mask in [('train',train),('validation',dev)]:
                    use=mask&eligible
                    rec.update({name+'_'+key:val for key,val in score(y[use],pr[use]).items()})
                    use=mask&aa[-1]&f['class'].isin(['C','U']).to_numpy()
                    cm=classification(f['class'].eq('U').to_numpy()[use],m[use])
                    for key in ['balanced_accuracy','sensitivity','specificity']:rec[name+'_'+key]=cm[key]
                rows.append(rec)
            pd.DataFrame(rows).to_csv(path,index=False)
            print('fit checkpoint',variant,em,tau,'candidates',len(rows),'seconds',round(time.time()-t0,1),flush=True)
    grid=pd.DataFrame(rows);train_opt=grid.loc[grid.groupby(['variant','E0','tau']).train_log_loss.idxmin()]
    choices={};selected=[]
    for variant,g in train_opt.groupby('variant'):
        win=g.sort_values(['validation_log_loss','train_log_loss','candidate']).iloc[0]
        p=Parameters(float(win.E0),float(win.S0),float(win.tau),float(win.floor),variant)
        choices[variant]=dict(parameters=asdict(p),candidate=int(win.candidate),train_log_loss=float(win.train_log_loss),validation_log_loss=float(win.validation_log_loss));selected.append(win)
    best=min(choices,key=lambda s:(choices[s]['validation_log_loss'],choices[s]['train_log_loss'],choices[s]['candidate']))
    freeze=dict(selected_variant=best,choices=choices,selection=config['selection'],frozen_before_test=True,
      physiological_identification=False,demand_sigma=float(d['sigma']),policy_dynamic_variant='long_short',
      policy_scope='best dynamic long_short proxy; if not selected empirically, strategy is explicitly structural conditional scenario')
    write_json(out/'C_selection_frozen.json',freeze)
    pd.DataFrame(selected).to_csv(out/'selected_candidates.csv',index=False)
    print('FROZEN',freeze,flush=True)
    metrics=[];class_metrics=[];timing=[];trajectories=[];predictions=[];calibration=[];timing_summary=[];matchloss=[];sens=[]
    models={'A':base}
    for variant,ch in choices.items():
        name='C_replace_'+variant;p=Parameters(**ch['parameters'])
        E,S,m,ar=replay(f,p);pr,q=probabilities(f,base,dest,cdf,S);models[name]=pr
        # Q for actual next reception destination, evaluated as a joint probability.
        for split in ['train','validation','test']:
            use=f.split.eq(split).to_numpy()&eligible&f['class'].eq('C').to_numpy()&f.next_zone.between(1,16).to_numpy()
            qa=q[use,f.loc[use,'next_zone'].to_numpy(int)-1]
            sens.append(dict(model=name,analysis='joint_next_zone',setting=split,n=int(use.sum()),value=float(-np.log(qa).mean()) if np.all(qa>0) else np.inf,zero_probabilities=int((qa<=0).sum())))
        for method in ['common','observed_assisted']:
            ee,ss,mm,ar=replay(f,p,method)
            ledger=f[KEY+['split','hitter','class','event','eligible','actor','receiver','shot_type_standardized','state']].copy()
            ledger['model']=name;ledger['method']=method;ledger[['E_A','E_B']]=ee;ledger[['S_A','S_B']]=ss
            ledger[['B_A_req','B_B_req']]=ar[3];ledger[['cL_A_req','cL_B_req']]=ar[2];ledger['dt_req']=ar[5]
            ledger['receiver_margin']=mm;ledger['load_available']=ar[-1]
            ledger['e_A']=ee[:,0]/p.E0;ledger['e_B']=ee[:,1]/p.E0
            ledger['s_A']=np.divide(ss[:,0],ceiling(ee[:,0],p),out=np.zeros(len(f)),where=ceiling(ee[:,0],p)>0)
            ledger['s_B']=np.divide(ss[:,1],ceiling(ee[:,1],p),out=np.zeros(len(f)),where=ceiling(ee[:,1],p)>0)
            trajectories.append(ledger)
            trs=timing_rows(f,mm,ar[-1],name,method);timing.extend(trs)
            tr=pd.DataFrame(trs)
            for split in ['train','validation','test']:
                use=f.split.eq(split).to_numpy()&ar[-1]&f['class'].isin(['C','U']).to_numpy()
                cm=classification(f['class'].eq('U').to_numpy()[use],mm[use]);class_metrics.append(dict(model=name,method=method,split=split,**cm))
                for cls in ['U','L','M','X']:
                    g=tr[tr.split.eq(split)&tr.terminal_class.eq(cls)];a=g[g.estimated]
                    timing_summary.append(dict(model=name,method=method,split=split,terminal_class=cls,n=len(g),estimated=len(a),
                      exact=float(a.exact.mean()) if len(a) else np.nan,early=float(g.early.mean()) if len(g) else np.nan,
                      one_early=float(a.one_early.mean()) if len(a) else np.nan,two_within_early=float(a.two_within_early.mean()) if len(a) else np.nan,
                      missed=float(a.missed.mean()) if len(a) else np.nan,terminal_missed=float((~a.terminal_deficit).mean()) if len(a) else np.nan,
                      mean_observed_error=float(a.loc[a.first_deficit.notna(),'error'].mean()) if a.first_deficit.notna().any() else np.nan))
        # Main method sensitivity, frozen parameters; never reselect on test.
        for method in ['mean','median','q10','q25','q75','q90','q95','coordinate']:
            ee,ss,mm,ar=replay(f,p,method);use=f.split.eq('test').to_numpy()&ar[-1]&f['class'].isin(['C','U']).to_numpy()
            cm=classification(f['class'].eq('U').to_numpy()[use],mm[use]);sens.append(dict(model=name,analysis='demand_estimation',setting=method,**cm))
    dynamic=Parameters(**choices['long_short']['parameters']);E,S,m,_=replay(f,dynamic)
    additive,_=probabilities(f,base,k['receive'],cdf,S,'additive');models['C_additive']=additive
    # Legacy donor, success-only and coordinate-distribution ablations at frozen parameters.
    masks=f.split.eq('test').to_numpy()&eligible
    for label,loads,sigma in [('success_only',np.load(out/'observed_success_donor_kernel.npz')['loads'],float(d['sigma'])),('coordinate_joint',d['coordinate_loads'],float(d['sigma'])),('upper_tail_1.25',d['loads']*np.array([1,1,1,1.25,1]),float(d['sigma']))]:
        cc=DemandCDF(loads,sigma,config['cdf_points']);pr,_=probabilities(f,base,dest,cc,S)
        sens.append(dict(model='C_replace_long_short',analysis='joint_distribution',setting=label,**score(y[masks],pr[masks])))
    # Finite donor hypothesis: exact zero probabilities are displayed, not clipped.
    zz=np.maximum(f.z3.to_numpy(int)-1,0);aaidx=np.maximum(f.action.to_numpy(int),0);sr=S[idx,1-h]
    feasible=d['loads'][zz,aaidx,:,:,3]<=sr[:,None,None]
    rr=feasible.mean(2);pp=np.column_stack([base[:,0],(1-base[:,0])*np.sum(dest[np.clip(f.state,0,4095).to_numpy(int),aaidx]*(1-rr),axis=1),(1-base[:,0])*np.sum(dest[np.clip(f.state,0,4095).to_numpy(int),aaidx]*rr,axis=1)])
    sens.append(dict(model='C_replace_long_short',analysis='joint_distribution',setting='unsmoothed_11_joint_rows',**score(y[masks],pp[masks])))
    for name,pr in models.items():
        if np.max(abs(pr.sum(1)-1))>1e-10 or np.any(pr<0):raise ArithmeticError('Probability mass')
        for split in ['train','validation','test']:
            use=f.split.eq(split).to_numpy()&eligible
            metrics.append(dict(model=name,split=split,**score(y[use],pr[use])))
            qf=f.loc[use,KEY+['split','event','state','action']].copy();qf['model']=name;qf[['p_L','p_W','p_C']]=pr[use]
            qf['A_p_W']=base[use,1];qf['A_p_C']=base[use,2];predictions.append(qf)
            actual=pr[use,y[use]];qf['loss']=np.where(actual>0,-np.log(np.maximum(actual,1e-300)),np.inf)
            matchloss.append(qf.groupby(['model','split','match_id']).loss.agg(['sum','size']).reset_index())
            for cls in range(3):
                bins=np.minimum((pr[use,cls]*10).astype(int),9)
                for b in range(10):
                    take=bins==b
                    if take.any():calibration.append(dict(model=name,split=split,event=['L','W','C'][cls],bin=b,n=int(take.sum()),predicted=float(pr[use,cls][take].mean()),observed=float((y[use][take]==cls).mean())))
    pd.DataFrame(metrics).to_csv(out/'predictive_metrics.csv',index=False)
    pd.DataFrame(class_metrics).to_csv(out/'classification_metrics.csv',index=False)
    pd.DataFrame(timing).to_parquet(out/'failure_timing_by_rally.parquet',index=False,compression='zstd')
    pd.DataFrame(timing_summary).to_csv(out/'failure_timing_metrics.csv',index=False)
    traces=pd.concat(trajectories,ignore_index=True);traces.to_parquet(out/'resource_trajectories.parquet',index=False,compression='zstd')
    pd.concat(predictions,ignore_index=True).to_parquet(out/'predictions.parquet',index=False,compression='zstd')
    pd.DataFrame(calibration).to_csv(out/'calibration.csv',index=False)
    losses=pd.concat(matchloss,ignore_index=True);losses.to_csv(out/'match_losses.csv',index=False)
    pd.DataFrame(sens).to_csv(out/'sensitivity.csv',index=False)
    intervals=[];rng=np.random.default_rng(config['seed'])
    for split in ['validation','test']:
        a=losses[losses.split.eq(split)&losses.model.eq('A')].set_index('match_id')
        for name,g in losses[losses.split.eq(split)].groupby('model'):
            g=g.set_index('match_id').reindex(a.index);delta=g['sum'].to_numpy()-a['sum'].to_numpy();size=a['size'].to_numpy()
            ix=rng.integers(0,len(a),size=(config['bootstrap_matches'],len(a)));boot=delta[ix].sum(1)/size[ix].sum(1)
            intervals.append(dict(model=name,split=split,difference=float(delta.sum()/size.sum()),low95=float(np.quantile(boot,.025)),high95=float(np.quantile(boot,.975))))
    pd.DataFrame(intervals).to_csv(out/'paired_match_intervals.csv',index=False)
    occupancy=[]
    for name,g in traces[traces.method.eq('common')].groupby('model'):
        for split,gg in g.groupby('split'):
            for resource in ['e','s']:
                v=gg[[resource+'_A',resource+'_B']].to_numpy().ravel()
                occupancy.append(dict(model=name,split=split,resource=resource,n=len(v),zero_fraction=float((v==0).mean()),**{'q'+str(int(q*100)):float(np.quantile(v,q)) for q in [.01,.05,.1,.25,.5,.75,.9,.95,.99]}))
    pd.DataFrame(occupancy).to_csv(out/'resource_occupancy.csv',index=False)
    # Quantify W0 and Q0 average compatibility on the same held-out states.
    comp=[]
    for name,pr in models.items():
        for split in ['validation','test']:
            use=f.split.eq(split).to_numpy()&eligible
            comp.append(dict(model=name,split=split,mean_W=float(pr[use,1].mean()),mean_Q=float(pr[use,2].mean()),mean_W0=float(base[use,1].mean()),mean_Q0=float(base[use,2].mean()),W_MAE_vs_A=float(abs(pr[use,1]-base[use,1]).mean()),Q_MAE_vs_A=float(abs(pr[use,2]-base[use,2]).mean())))
    pd.DataFrame(comp).to_csv(out/'baseline_compatibility.csv',index=False)
    write_json(out/'fit_completed.json',dict(candidates=len(rows),selected_variant=best,seconds=time.time()-t0,test_is_historical=True,termination_replay='observed-pattern teacher-forced diagnostic; after first model deficit not a successful simulated return'))
