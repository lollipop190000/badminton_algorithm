"""F/G: bounded profile, valid-region screening and synthetic parameter recovery."""
import copy
from scipy.optimize import minimize,differential_evolution
from scipy.special import expit
from numba import njit
from common import *
from stage1 import visit_routes,frac
from stage2 import categorical,randu,lower

def objective(ex,model,theta,mask=None,labels=None):
    if mask is None:mask=ex.train
    try:
        p=ex.probabilities(model,ex.fit(model,theta),mask)
        y=ex.y[mask] if labels is None else labels
        return float(nll_rows(p,y).mean()),p
    except ValueError:return 1e3,None

def profile(ex,out):
    theta=np.asarray(frozen()['models']['M-Logistic']);scale=np.array([277.0738114579193,39.19986412069602,42.52639996211296])
    center=np.r_[np.log(theta[:3]/scale),theta[3:]];bounds=[(-9.21,13.82)]*3+[(0,30)]*2
    rows=pd.read_csv(out/'F_profiles.csv').to_dict('records') if (out/'F_profiles.csv').exists() else []
    probs=[];rng=np.random.default_rng(SEED)
    # Local multistart and finite-budget PROFILE, not one-coordinate sensitivity.
    for j,name in enumerate(['E0','S0','Pc','beta_e','beta_f']):
        vals=center[j]+np.array([-2.,0,2.]) if j<3 else np.array([0.,theta[j],min(30.,theta[j]*2+2)])
        rest=np.array([i for i in range(5) if i!=j])
        for fixed in vals:
            physical=scale[j]*np.exp(fixed) if j<3 else fixed
            if any(r['parameter']==name and np.isclose(r['fixed'],physical,rtol=1e-12) for r in rows):continue
            best=None
            for start in (center[rest],center[rest]+rng.normal(0,.6,4)):
                def fun(v):
                    x=center.copy();x[j]=fixed;x[rest]=v;t=np.r_[scale*np.exp(x[:3]),x[3:]]
                    return objective(ex,1,t)[0]*1e4
                result=minimize(fun,start,method='Powell',bounds=[bounds[i] for i in rest],options={'maxfev':35,'xtol':.05,'ftol':1e-8})
                if best is None or result.fun<best.fun:best=result
            x=center.copy();x[j]=fixed;x[rest]=best.x;t=np.r_[scale*np.exp(x[:3]),x[3:]]
            loss,p=objective(ex,1,t);lossval,_=objective(ex,1,t,ex.val)
            rows.append(dict(parameter=name,fixed=float(t[j]),train_nll=loss,validation_nll=lossval,theta=json.dumps(t.tolist()),optimizer_success=bool(best.success),nfev=int(best.nfev)))
            if p is not None:probs.append((t,p,loss))
            pd.DataFrame(rows).to_csv(out/'F_profiles.csv',index=False)
    comparisons=[]
    _,p0=objective(ex,1,theta)
    e0,s0=trajectory(ex.new,ex.c,ex.dt,ex.valid,*theta[:3])
    for t,p,loss in probs:
        e,s=trajectory(ex.new,ex.c,ex.dt,ex.valid,*t[:3])
        comparisons.append(dict(theta=json.dumps(t.tolist()),log_parameter_distance=float(np.linalg.norm(np.log(np.maximum(t,1e-8)/np.maximum(theta,1e-8)))),
            state_MAE=float(abs(s[ex.train]/t[1]-s0[ex.train]/theta[1]).mean()),probability_MAE=float(abs(p-p0).mean()),
            JS=float((.5*(p*np.log(np.maximum(p,1e-300)/np.maximum((p+p0)/2,1e-300))+p0*np.log(np.maximum(p0,1e-300)/np.maximum((p+p0)/2,1e-300)))).sum(1).mean()),train_nll=loss))
    pd.DataFrame(comparisons).to_csv(out/'F_parameter_compensation.csv',index=False)
    # Jacobian in log physical scales/beta coordinates: finite difference prediction
    # map, not a Hessian of a discontinuous empirical physical objective.
    jj=[]
    for j in range(5):
        t=theta.copy()
        if j<3:t[j]*=np.exp(.01)
        else:t[j]+=.01
        _,p=objective(ex,1,t);jj.append(((p-p0)/.01).ravel())
    singular=np.linalg.svd(np.array(jj)@np.array(jj).T,compute_uv=False)**.5
    dump(out/'F_jacobian.json',dict(prediction_singular_values=singular,condition=float(singular.max()/max(singular.min(),1e-300)),
        interpretation='local predictive identifiability, not physiological identifiability'))

def validity(ex,out):
    theta=np.asarray(frozen()['models']['M-Calibrated']);rows=[]
    count=np.bincount(ex.groups[ex.train],minlength=G)
    for Efac in [.1,1,10]:
        for Sfac in [.01,.1,1,10]:
            for Pfac in [.1,1,10]:
                t=theta*np.array([Efac,Sfac,Pfac]);E,S=trajectory(ex.new,ex.c,ex.dt,ex.valid,*t)
                mr=means(S[np.arange(len(S)),1-ex.h],t[2],ex.cr,ex.times,ex.starts,ex.sizes,ex.flat,ex.off)
                latent=np.divide(ex.base[:,2:],mr,out=np.full_like(mr,np.inf),where=mr>0)
                slack=1-ex.base[:,0]-latent.sum(1);bad=slack<-1e-12
                rows.append(dict(E0=t[0],S0=t[1],Pc=t[2],valid=not bad.any(),bad_groups=int(bad.sum()),bad_observed=int((bad&(count>0)).sum()),
                    bad_unseen=int((bad&(count==0)).sum()),min_slack=float(slack.min()),mean_r=float(mr.mean()),min_w=float(ex.base[bad,1].min()) if bad.any() else None))
                pd.DataFrame(rows).to_csv(out/'D_valid_parameter_region.csv',index=False)

@njit(cache=True)
def generate(starts,states,hitters,prefix_c,prefix_t,ts,m,base,policy,ch,cr,times,offset,sizes,latent,la,lb,seed):
    # 512 is the original horizon; never silently mark a censored path complete.
    data=np.zeros((len(starts)*515,9));n=0;censored=0
    for i in range(len(starts)):
        row=starts[i];E=np.full(2,ts[0]);S=np.full(2,ts[1]);st=states[i];h=hitters[i]
        for j in range(row-3,row):
            data[n]=np.array([i,j-row+4,-1,-1,h if (j-row)%2==0 else 1-h,2, prefix_c[j,0],prefix_c[j,1],prefix_t[j]])
            for p in range(2):E[p],S[p]=scalar(E[p],S[p],prefix_c[j,p],prefix_t[j],ts[0],ts[1],ts[2],32)
            n+=1
        for step in range(512):
            a=categorical(policy[st],randu(seed,row,0,step,0));g=st*8+a
            L=base[g,0];q=base[g,2:].copy()
            if m==1:
                L=1/(1+np.exp(-(la[g]+ts[3]*(1-S[h]/ts[1]))));F=1/(1+np.exp(-(lb[g]+ts[4]*(1-S[1-h]/ts[1]))))
                q=q/q.sum()*(1-L)*(1-F)
            elif m in (2,3):
                for z in range(16):q[z]=(base[g,z+2] if m==2 else latent[g,z])*frac(cr[g,z],S[1-h],ts[2],times,offset[g,z],sizes[g,z])
            W=1-L-q.sum();u=randu(seed,row,0,step,1)
            if u<L or u<L+W:
                event=0 if u<L else 1
                data[n]=np.array([i,step+4,st,a,h,event,0,0,0]);n+=1;break
            z=categorical(q,u-L-W);begin=offset[g,z];size=sizes[g,z];lo=0
            if m in (2,3):lo=lower(cr[g,z],S[1-h],ts[2],times,begin,size)
            dt=times[begin+lo+int(randu(seed,row,0,step,2)*(size-lo))]
            c=np.zeros(2);c[h]=ch[g,z];c[1-h]=cr[g,z]
            data[n]=np.array([i,step+4,st,a,h,2,c[0],c[1],dt]);n+=1
            for p in range(2):E[p],S[p]=scalar(E[p],S[p],c[p],dt,ts[0],ts[1],ts[2],32)
            st=(st%256)*16+z;h=1-h
            if step==511:censored+=1
    return data[:n],censored

class SyntheticExperiment(Experiment):
    def fit(self,model,theta):
        ts,la,lb,latent,_,_=self.reference_ex.fit(model,theta)
        sh,sr=replay(self.new,self.c,self.dt,self.valid,self.h,*ts[:3],self.steps)
        return ts,la,lb,latent,sh,sr

def synthetic_ex(ex,model,theta,seed):
    # Complete freely generated rallies, using original train/validation contexts.
    starts=ex.cohort[ex.cohort.split.isin(['train','validation'])].sort_values('row')
    fit=ex.fit(model,theta);ts,la,lb,latent,_,_=fit
    a,cens=generate(starts.row.to_numpy(int),starts.state.to_numpy(int),starts.hitter.to_numpy(int),ex.c,ex.dt,ts,model,ex.base,ex.policy,ex.ch,ex.cr,ex.times,ex.starts,ex.sizes,latent,la,lb,seed)
    if cens:raise ValueError('Synthetic censoring')
    new=copy.copy(ex);new.__class__=SyntheticExperiment;new.reference_ex=ex
    ids=a[:,0].astype(int);stroke=a[:,1].astype(int)
    new.c=a[:,6:8];new.dt=np.where(a[:,8]>0,a[:,8],np.nan);new.valid=(a[:,5]==2)
    new.h=a[:,4].astype(int);new.new=np.r_[True,ids[1:]!=ids[:-1]];new.y=a[:,5].astype(int)
    new.groups=a[:,2].astype(int)*8+a[:,3].astype(int)
    new.z=np.zeros(len(a),int)
    # True zone on continued rows follows the next generated state.
    pos=np.flatnonzero(new.valid&(stroke>=4));new.z[pos]=a[pos+1,2].astype(int)%16
    new.f=pd.DataFrame(dict(match_id=starts.match_id.to_numpy()[ids],set_id=0,rally_id=ids,stroke_no=stroke,
        state=a[:,2].astype(int),action=a[:,3].astype(int),group=new.groups,split=starts.split.to_numpy()[ids]))
    good=stroke>=4;new.train=good&new.f.split.eq('train').to_numpy();new.val=good&new.f.split.eq('validation').to_numpy();new.test=np.zeros(len(a),bool)
    # Hold the original generative calibration map fixed in recovery. Recalibrating
    # intercepts on newly selected path visits changes the DGP; quantify separately.
    new.flat,new.off,_=visit_routes(new.f,new.train)
    cohort=[]
    for rid,r in new.f.groupby('rally_id',sort=False):
        pos=r.index.to_numpy();start=pos[3];last=pos[-1]
        cohort.append(dict(row=start,state=int(new.f.state.iloc[start]),hitter=int(new.h[start]),length=len(pos)-3,
            winner=int(new.h[last] if new.y[last]==1 else 1-new.h[last]),split=r.split.iloc[0],match_id=r.match_id.iloc[0]))
    new.cohort=pd.DataFrame(cohort)
    return new

def recovery(ex,out,models=(1,2,3)):
    if tuple(models)==(1,2,3):
        recovery(ex,out,models=(1,));recovery(ex,out,models=(2,3));return
    rng=np.random.default_rng(SEED);rows=[];power=[];grid={}
    # Real paths, valid parameter region, and train-only effect calibration.
    theta0=frozen()['models'];fullmask=ex.train|ex.val
    for m in models:
        name=MODELS[m]
        if m==1:
            candidates=[[277.,100.,42.,b,b] for b in [0.,.5,2.,6.]]
        elif m==2:
            candidates=[[277.,s,pc] for s,pc in [(1e8,1e8),(500,180),(200,80),(100,42)]]
        else:
            # Calibrated effects cannot be prescribed arbitrarily: only valid
            # existing candidates are admitted, then sorted by actual displacement.
            prior=[json.loads(x) for x in (TOP/'results/stage1-20261203/candidates.jsonl').read_text().splitlines()]
            pool=[x['theta'] for x in prior if x['model']==name and x.get('train')]
            scored=[]
            for t in pool:
                l,p=objective(ex,m,t)
                if p is not None:scored.append((float(abs(p-ex.base[ex.groups[ex.train]]).mean()),t))
            scored.sort(key=lambda x:x[0]);candidates=[[277e6,39e6,42e6]]+[scored[int(q*(len(scored)-1))][1] for q in [.33,.66,1]]
        for level,theta in zip(['none','weak','medium','strong'],candidates):
            checkpoint=out/(f'F_synthetic_{m}_{level}.json')
            if checkpoint.exists():
                old=json.loads(checkpoint.read_text());rows.extend(old['rows']);power.extend(old['power'])
                if 'rng_state_after' in old:rng.bit_generator.state=old['rng_state_after']
                continue
            rng_before=rng.bit_generator.state
            rr=[];ppower=[]
            # Fixed-path events and complete terminated free paths are distinct.
            for regime in ['fixed_path','free_terminated']:
                sx=ex if regime=='fixed_path' else synthetic_ex(ex,m,theta,SEED+m*100+len(level))
                loss,truth=objective(sx,m,theta,sx.train|sx.val)
                if truth is None:raise ValueError('Invalid synthetic generator')
                y=sx.y.copy();mask=sx.train|sx.val
                if regime=='fixed_path':
                    u=rng.random(mask.sum());labels=(u[:,None]>np.cumsum(truth,axis=1)).sum(1).clip(0,17)
                    y[mask]=np.where(labels<2,labels,2)
                sx=copy.copy(sx);sx.y=y
                # Original DE method in bounded log-scaled parameter space. Physical
                # donor maps remain frozen; calibration uses synthetic train visits.
                scale=np.array([277.0738114579193,39.19986412069602,42.52639996211296])
                bounds=[(-4.6,9.21)]*3+([(0,20)]*2 if m==1 else [])
                def unpack(x):return np.r_[scale*np.exp(x[:3]),x[3:]]
                def fun(x):return objective(sx,m,unpack(x))[0]
                fit=differential_evolution(fun,bounds,seed=SEED+m,maxiter=5,popsize=4,polish=False,tol=1e-9)
                # Truth is a diagnostic oracle, excluded from optimizer starting population.
                estimate=unpack(fit.x);_,pfit=objective(sx,m,estimate,sx.val)
                _,pt=objective(sx,m,theta,sx.val);pbase=sx.base[sx.groups[sx.val]]
                yy=sx.y[sx.val];dd=nll_rows(pfit,yy)-nll_rows(pbase,yy)
                delta,lo,hi=paired_bootstrap(dd,sx.f.loc[sx.val,'match_id'])
                E,S=trajectory(sx.new,sx.c,sx.dt,sx.valid,*theta[:3]);Ee,Se=trajectory(sx.new,sx.c,sx.dt,sx.valid,*estimate[:3])
                rr.append(dict(model=name,level_requested=level,regime=regime,true_theta=list(theta),estimated_theta=estimate.tolist(),
                    actual_probability_effect=float(abs(pt-pbase).mean()),parameter_log_RMSE=float(np.sqrt(np.mean(np.log(np.maximum(estimate,1e-8)/np.maximum(theta,1e-8))**2))),
                    state_MAE=float(abs(S[sx.val]/theta[1]-Se[sx.val]/estimate[1]).mean()),probability_MAE=float(abs(pfit-pt).mean()),
                    delta_nll=delta,lo95=lo,hi95=hi,truth_train_nll=objective(sx,m,theta)[0],fit_train_nll=fit.fun,
                    nfev=fit.nfev,optimizer_success=bool(fit.success),validation_matches=int(sx.f.loc[sx.val,'match_id'].nunique())))
                # Detection power: oracle probabilities on synthetic events with
                # match block bootstrap. No independence assumption for strokes.
                groups=sx.f.loc[sx.val,'match_id'].to_numpy();uniq=np.unique(groups);det=0;deltas=[]
                prob=aggregate(pt);baseprob=aggregate(pbase)
                for rep in range(30):
                    u=rng.random(len(prob));ys=(u[:,None]>np.cumsum(prob,axis=1)).sum(1).clip(0,2)
                    d=-np.log(np.maximum(prob[np.arange(len(ys)),ys],1e-300))+np.log(np.maximum(baseprob[np.arange(len(ys)),ys],1e-300))
                    sampled=rng.choice(uniq,len(uniq),replace=True);counts={g:int((sampled==g).sum()) for g in uniq}
                    weighted=np.concatenate([np.repeat(d[groups==g],counts[g]) for g in uniq if counts[g]])
                    delta0,l,h=paired_bootstrap(d,groups,seed=SEED+rep,n=300)
                    det+=h<0;deltas.append(delta0)
                ppower.append(dict(model=name,requested_level=level,regime=regime,actual_effect=float(abs(pt-pbase).mean()),replicates=30,
                    detection_rate=det/30,mean_delta_nll=float(np.mean(deltas)),oracle=True))
            dump(checkpoint,dict(rows=rr,power=ppower,rng_state_before=rng_before,rng_state_after=rng.bit_generator.state));rows.extend(rr);power.extend(ppower)
            dump(out/'F_synthetic_recovery.json',rows);pd.DataFrame(power).to_csv(out/'G_synthetic_power.csv',index=False)
            print('synthetic',name,level,flush=True)

def run(ex,out):
    if not (out/'F_profiles.csv').exists() or len(pd.read_csv(out/'F_profiles.csv'))<15:profile(ex,out)
    if not (out/'D_valid_parameter_region.csv').exists():validity(ex,out)
    recovery(ex,out)
    consolidate_synthetic(out)

def consolidate_synthetic(out):
    rows=[];power=[]
    for m in [1,2,3]:
        for level in ['none','weak','medium','strong']:
            d=json.loads((out/f'F_synthetic_{m}_{level}.json').read_text());rows.extend(d['rows']);power.extend(d['power'])
    dump(out/'F_synthetic_recovery.json',rows);pd.DataFrame(power).to_csv(out/'G_synthetic_power.csv',index=False)

def attach_rng_provenance(ex,out):
    """Record original shard streams without refitting or changing measurements.

    Pre-event labels and oracle power are the only consumers of NumPy's RNG.
    Free paths use the separate stateless common RNG in stage2.
    """
    for shard in [(1,),(2,3)]:
        rng=np.random.default_rng(SEED)
        for m in shard:
            for level in ['none','weak','medium','strong']:
                p=out/f'F_synthetic_{m}_{level}.json';data=json.loads(p.read_text());before=rng.bit_generator.state
                rec=next(x for x in data['rows'] if x['regime']=='free_terminated')
                rng.random(int((ex.train|ex.val).sum()))
                for rep in range(30):rng.random(int(ex.val.sum()));rng.choice(np.unique(ex.f.loc[ex.val,'match_id']),14,replace=True)
                sx=synthetic_ex(ex,m,rec['true_theta'],SEED+m*100+len(level))
                uniq=np.unique(sx.f.loc[sx.val,'match_id'])
                for rep in range(30):rng.random(int(sx.val.sum()));rng.choice(uniq,len(uniq),replace=True)
                data.update(rng_state_before=before,rng_state_after=rng.bit_generator.state,original_shard=list(shard))
                dump(p,data)

def synthetic_metrics(ex,out):
    """Length/winner minimum detectable effects at the observed match scale."""
    from numba import set_num_threads
    set_num_threads(4);target=out/'G_synthetic_metric_power.csv'
    rows=pd.read_csv(target).to_dict('records') if target.exists() else []
    rng=np.random.default_rng(SEED);data=[]
    for p in sorted(out.glob('F_synthetic_[123]_*.json')):data.extend(json.loads(p.read_text())['rows'])
    for rec in data:
        if rec['regime']!='free_terminated':continue
        m=MODELS.index(rec['model']);level=rec['level_requested'];theta=rec['true_theta']
        if any(x['model']==rec['model'] and x['level']==level for x in rows):continue
        rng=np.random.default_rng(SEED+100*m+['none','weak','medium','strong'].index(level))
        sx=synthetic_ex(ex,m,theta,SEED+m*100+len(level));cohort=sx.cohort[sx.cohort.split.eq('validation')].sort_values('row')
        _,r0,_,_,_=sx.evaluate(0,frozen()['natural'],sx.val,cohort,512,SEED+80,True)
        _,rt,_,_,_=sx.evaluate(m,theta,sx.val,cohort,512,SEED+80,True)
        for metric in ['crps','winner_brier']:
            diff=rt[metric].to_numpy()-r0[metric].to_numpy();delta,lo,hi=paired_bootstrap(diff,cohort.match_id)
            group=pd.DataFrame(dict(d=diff,match=cohort.match_id.to_numpy())).groupby('match').d.mean().to_numpy()
            # 80% power, two-sided normal approximation on match means. This is
            # explicitly a planning approximation conditional on the synthetic DGP.
            se=group.std(ddof=1)/np.sqrt(len(group));mde=(1.96+.841621)*se if se>1e-15 else np.nan
            det=0
            for rep in range(100):
                v=rng.choice(group,len(group),replace=True);det+=v.mean()+1.96*v.std(ddof=1)/np.sqrt(len(v))<0
            rows.append(dict(model=rec['model'],level=level,metric=metric,delta=delta,lo95=lo,hi95=hi,
                minimum_detectable_improvement_80pct=mde,power_bootstrap=det/100,match_clusters=len(group),oracle=True,
                interpretation='synthetic conditional planning; not biological effect size'))
        pd.DataFrame(rows).to_csv(out/'G_synthetic_metric_power.csv',index=False)
