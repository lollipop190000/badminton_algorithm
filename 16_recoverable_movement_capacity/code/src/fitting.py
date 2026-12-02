"""Success constraints and ambiguous-terminal integrated likelihood; no fatigue labels invented."""
import json,itertools,sys
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit
from sklearn.metrics import average_precision_score
from data_audit import ROOT,OLD,KEY,RALLY,write_json
from capacity import Parameters


@njit(cache=True)
def replay(new_rally,hitter,cL,B,shot,dt,valid,E0,S0,tau,floor,variant,intensity_scale=0.,ceiling_power=1.,initial_short_fraction=1.):
    n=len(hitter);Es=np.empty((n,2));Ss=np.empty((n,2));m=np.full((n,2),np.nan)
    E=np.ones(2)*E0;S=np.ones(2)*S0
    for i in range(n):
        if new_rally[i]:E[:]=E0;S[:]=S0*initial_short_fraction
        Es[i]=E;Ss[i]=S
        # Completed current stroke swing occurs once, on current hitter.
        E=np.maximum(0,E-shot[i])
        if not valid[i]:continue
        for p in range(2):
            cap=S0*(floor+(1-floor)*(E[p]/E0)**ceiling_power) if variant==3 else S0
            available=min(S[p],cap)
            m[i,p]=available-B[i,p]
            E[p]=max(0,E[p]-cL[i,p])
            cap=S0*(floor+(1-floor)*(E[p]/E0)**ceiling_power) if variant==3 else S0
            if variant==0:S[p]=S0
            else:
                after=min(cap,max(0,available-B[i,p]))
                rho=1. if intensity_scale<=0 else 1/(1+(B[i,p]/max(dt[i],1e-12))/intensity_scale)
                S[p]=after if variant==1 else cap-(cap-after)*np.exp(-rho*dt[i]/tau)
    return Es,Ss,m


def input_arrays(f):
    new=f[RALLY].ne(f[RALLY].shift()).any(axis=1).to_numpy()
    return (new,f.hitter.map({'A':0,'B':1}).to_numpy(int),f[['cL_A','cL_B']].fillna(0).to_numpy(),
        f[['B_A','B_B']].fillna(0).to_numpy(),f[['cshot_A','cshot_B']].to_numpy(),
        f.dt.fillna(0).clip(lower=0).to_numpy(),f.interval_valid.to_numpy())


def replay_frame(f,p,initial_short_fraction=1.):
    return replay(*input_arrays(f),p.E0,p.S0,p.tau,p.floor,['static','no_recovery','recovery','long_short'].index(p.variant),p.intensity_scale,p.ceiling_power,initial_short_fraction)


def load_baseline(f):
    k=np.load(OLD/'natural_kernel.npz')
    actions={s:i for i,s in enumerate(k['shots'])}
    f=f.copy();f['action']=f.shot_type_standardized.map(actions).fillna(-1).astype(int)
    f['eligible'] &= f.action.ge(0)&f.state.between(0,4095)
    st=f.state.clip(0,4095).to_numpy(int);a=f.action.clip(lower=0).to_numpy(int)
    return f,k['event'][st,a],k['receive'][st,a],k


def integrated_probs(f,base,K,loads,S,E,p,beta=0.,receiver_beta=0.):
    n=len(f);h=f.hitter.map({'A':0,'B':1}).to_numpy(int);ix=np.arange(n)
    sr=S[ix,1-h];eh=E[ix,h];er=E[ix,1-h]
    z=f.z3.clip(1,16).to_numpy(int)-1;a=f.action.clip(lower=0).to_numpy(int)
    b=loads[z,a,:,:,3]
    r=(b<=sr[:,None,None]).mean(axis=2)
    ravg=(K*r).sum(axis=1)
    L,W,C=base.T
    T=L+W
    wh=T*expit(np.log(W/L)-beta*(1-eh/p.E0)+receiver_beta*(1-er/p.E0))
    lh=T-wh
    probs=np.column_stack([lh,wh+C*(1-ravg),C*ravg])
    qobs=base[:,2]*K[ix,f.next_zone.clip(1,16).fillna(1).to_numpy(int)-1]*r[ix,f.next_zone.clip(1,16).fillna(1).to_numpy(int)-1]
    return probs,qobs,ravg


def score(y,p):
    actual=p[np.arange(len(y)),y]
    nzero=int((actual<=0).sum())
    loss=float(-np.log(actual).mean()) if not nzero else float('inf')
    brier=float(((p-np.eye(3)[y])**2).sum(axis=1).mean())
    return loss,brier,nzero


def fitting(f,shots,loads,protocol,out):
    f,base,K,k=load_baseline(f)
    if list(k['shots'])!=shots:raise ValueError('Action vocabulary mismatch')
    train=f.split.eq('train').to_numpy();dev=f.split.eq('validation').to_numpy()
    eligible=f.eligible.to_numpy();success=f.interval_valid.to_numpy()
    h=f.hitter.map({'A':0,'B':1}).to_numpy(int);idx=np.arange(len(f));y=f.event.to_numpy(int)
    totals=f[train&success].groupby(RALLY)[['cL_A','cL_B','B_A','B_B']].sum()
    Eunit=float(np.quantile(totals[['cL_A','cL_B']].to_numpy().ravel(),.95))
    Sunit=float(np.quantile(totals[['B_A','B_B']].to_numpy().ravel(),.95))
    scales=dict(Eunit=Eunit,Sunit=Sunit,method='training per-player rally cumulative transferred load 95th percentile; not physiological maximum')
    write_json(out/'training_scales.json',scales)
    rows=[];best={};number=0
    arrays=input_arrays(f)
    for variant in protocol['capacity_variants']:
        for em,sm,tau in itertools.product(protocol['E0_grid_train_rally_quantile_multiples'],protocol['S0_grid_train_player_rally_quantile_multiples'],protocol['tau_seconds']):
            p=Parameters(Eunit*em,Sunit*sm,tau,protocol['ceiling_floor'],variant)
            E,S,m=replay(*arrays,p.E0,p.S0,p.tau,p.floor,protocol['capacity_variants'].index(variant))
            probs,qobs,rr=integrated_probs(f,base,K,loads,S,E,p)
            mr=m[idx,1-h];false=float((mr[train&success]<0).mean())
            rec=dict(candidate=number,variant=variant,E0=p.E0,S0=p.S0,tau=tau,em=em,sm=sm,train_false_infeasible=false)
            for name,mask in [('train',train),('validation',dev)]:
                use=mask&eligible;loss,br,nz=score(y[use],probs[use])
                rec[name+'_log_loss']=loss;rec[name+'_brier']=br;rec[name+'_zero_probabilities']=nz
            rec['success_constraint_accepted']=false<=protocol['false_infeasible_maximum']
            rows.append(rec)
            # Development validation only. Test labels are never inspected for selection.
            if rec['success_constraint_accepted'] and np.isfinite(rec['validation_log_loss']):
                old=best.get(variant)
                key=(rec['validation_log_loss'],rec['train_log_loss'],number)
                if old is None or key<old[0]:best[variant]=(key,p,number)
            number+=1
        pd.DataFrame(rows).to_csv(out/'capacity_development_grid.csv',index=False)
        print('capacity grid',variant,len(rows),'best',best.get(variant),flush=True)
    if len(best)!=4:raise RuntimeError('No admissible finite candidate for some capacity variant')
    chosen=min(best,key=lambda name:best[name][0])
    freeze=dict(selected_variant=chosen,choices={name:dict(parameters=p.__dict__,candidate=n) for name,(_,p,n) in best.items()},
        scales=scales,rule='observed train-success constraint; minimum validation likelihood; lexicographic deterministic ties',
        causal_parameters_identified=False,high_confidence_capacity_failure_labels=0,
        prior_scope='tau is literature-informed sensitivity; E0/S0 are proxy scales, not measured physiology')
    write_json(out/'C_selection_frozen.json',freeze)
    # C is now frozen before direct hitter coefficients are developed.
    p=best[chosen][1];E,S,m=replay_frame(f,p)
    dgrid=[]
    for beta in protocol['d_hitter_beta_grid']:
        pred,_,_=integrated_probs(f,base,K,loads,S,E,p,beta)
        dl,br,nz=score(y[dev&eligible],pred[dev&eligible])
        dgrid.append(dict(beta=beta,validation_log_loss=dl,brier=br,zeros=nz))
    dbest=min(dgrid,key=lambda x:(x['validation_log_loss'],x['beta']))['beta']
    pd.DataFrame(dgrid).to_csv(out/'D_development_grid.csv',index=False)
    write_json(out/'D_selection_frozen.json',dict(beta=dbest,C_parameters=p.__dict__,receiver_beta=0.,method='D1: hitter-only terminal odds shift; validation selection after C freeze'))
    metrics=[];cal=[];predictions=[];matchloss=[];timing=[];uncertainty=[]
    models=[('A',base,None,None,None),('B_existing_F1_M0',None,None,None,None)]
    oldpred=pd.read_parquet(OLD/'predictions.parquet')
    # Old result schema is validated below; existing B predictions stay frozen.
    write_json(out/'existing_prediction_schema.json',dict(columns=list(oldpred),rows=len(oldpred)))
    for variant,(_,pp,num) in best.items():
        ee,ss,mm=replay_frame(f,pp)
        pr,qobs,r=integrated_probs(f,base,K,loads,ss,ee,pp)
        models.append(('C_'+variant,pr,ee,ss,mm))
    dpr,_,_=integrated_probs(f,base,K,loads,S,E,p,dbest)
    models.append(('D1',dpr,E,S,m))
    # Existing B evaluates frozen topic15 F1_M0 on the shared KEY denominator.
    if 'model' in oldpred and {'p_L','p_W','p_C'}.issubset(oldpred):
        b=oldpred[oldpred.model.eq('F1_M0')][KEY+['p_L','p_W','p_C']]
        b=f[KEY].merge(b,on=KEY,how='left',validate='one_to_one')
        models[1]=('B_existing_F1_M0',b[['p_L','p_W','p_C']].to_numpy(),None,None,None)
    for name,pr,ee,ss,mm in models:
        if pr is None:continue
        for split in ['train','validation','test']:
            mask=f.split.eq(split).to_numpy()&eligible&np.isfinite(pr).all(axis=1)
            loss,br,nz=score(y[mask],pr[mask])
            metrics.append(dict(model=name,split=split,n=int(mask.sum()),log_loss=loss,brier=br,zero_probabilities=nz,
                status='observational_baseline' if name=='A' else 'proxy_fit_not_physiological_identification'))
            for cls in range(3):
                bins=np.minimum((pr[mask,cls]*10).astype(int),9)
                for bb in range(10):
                    take=bins==bb
                    if take.any():cal.append(dict(model=name,split=split,event=['L','W','C'][cls],bin=bb,n=int(take.sum()),predicted=pr[mask,cls][take].mean(),observed=(y[mask][take]==cls).mean()))
            ix=np.flatnonzero(mask)
            act=pr[ix,y[ix]]
            q=f.loc[mask,KEY+['split']].copy();q['model']=name
            q['loss']=np.where(act>0,-np.log(np.maximum(act,1e-300)),np.inf)
            matchloss.append(q.groupby(['model','split','match_id']).loss.agg(['sum','size']).reset_index())
            pred=f.loc[mask,KEY+['split','event']].copy();pred['model']=name
            pred[['p_L','p_W','p_C']]=pr[mask];predictions.append(pred)
        if mm is not None:
            margin=mm[idx,1-h];bad=margin<0
            ledger=f[KEY+['split','hitter','class','event','interval_valid','eligible']].copy()
            ledger['model']=name;ledger[['E_A','E_B']]=ee;ledger[['S_A','S_B']]=ss
            ledger['receiver_margin']=margin
            if name in ['C_'+chosen,'D1']:
                ledger.to_parquet(out/(name+'_stroke_capacity.parquet'),index=False,compression='zstd')
            for split in ['train','validation','test']:
                mask=f.split.eq(split).to_numpy()
                succ=mask&success
                timing.append(dict(model=name,split=split,n_success=int(succ.sum()),
                    false_infeasible=float(bad[succ].mean()),
                    n_terminal_U=int((mask&f['class'].eq('U').to_numpy()).sum()),
                    exact_failure_time_match=None,within_1=None,within_2=None,
                    reason='terminal required demand/time not observed; no verified capacity-cause failures'))
            for key,part in ledger.groupby(RALLY,sort=False):
                previous=part[part.interval_valid&part.receiver_margin.lt(0)]
                if len(previous):
                    uncertainty.append(dict(model=name,**dict(zip(RALLY,key)),first_false_infeasible_stroke=int(previous.stroke_no.iloc[0]),observed_final_stroke=int(part.stroke_no.max())))
    pd.DataFrame(metrics).to_csv(out/'predictive_metrics.csv',index=False)
    pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(out/'predictions.parquet',index=False,compression='zstd')
    pd.concat(matchloss,ignore_index=True).to_csv(out/'match_losses.csv',index=False)
    pd.DataFrame(timing).to_csv(out/'failure_timing_metrics.csv',index=False)
    pd.DataFrame(uncertainty,columns=['model']+RALLY+['first_false_infeasible_stroke','observed_final_stroke']).to_csv(out/'premature_failure_rallies.csv',index=False)
    # A family of algebraically identical observational kernels proves nonidentification.
    examples=[]
    for observed in [(0.15,0.1,0.75),(.05,.05,.9)]:
        w,l,q=observed
        for r in np.linspace(q/(q+w),1,8):
            bq=q/r;bw=w-q*(1-r)/r
            examples.append(dict(Wobserved=w,Lobserved=l,Qobserved=q,average_feasibility=r,Wbase=bw,Qbase=bq,reconstructed_W=bw+bq*(1-r),reconstructed_Q=bq*r))
    pd.DataFrame(examples).to_csv(out/'baseline_capacity_nonidentification.csv',index=False)
    return f,scales,freeze
