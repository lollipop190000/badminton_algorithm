"""H/G/A2: paired MC prefixes, finite-sample corrections and integration impact."""
from numba import set_num_threads
from common import *

def metrics(lens,wins,cohort):
    m=lens.shape[1];p=(wins==0).mean(1);y=cohort.winner.eq(0).to_numpy()
    cr=crps_samples(lens,cohort.length.to_numpy());bias=p*(1-p)/(m-1)
    # E|X-X'|: replace denominator m^2 by m(m-1) in half pair sum.
    term=np.mean(abs(lens-cohort.length.to_numpy()[:,None]),axis=1)
    fair=term-(term-cr)*m/(m-1)
    return cr,(p-y)**2,fair,(p-y)**2-bias

def run(ex,out):
    set_num_threads(4)
    fr=frozen();test=ex.cohort[ex.cohort.split.eq('test')].sort_values('row')
    rows=[];pairs=[];sub=[];visits=[]
    starts=test.row.to_numpy(int);state=test.state.to_numpy(int);hitter=test.hitter.to_numpy(int)
    grids=[48,128,256,512,1024,2048]
    for seed in [SEED+21,SEED+22,SEED+23]:
        baseline={}
        for m,name in enumerate(MODELS):
            checkpoint=out/(f'MC_{seed}_{m}.npz')
            if checkpoint.exists():
                with np.load(checkpoint) as a:lens=a['lens'];wins=a['wins']
            else:
                theta=fr['natural'] if m==0 else fr['models'][name]
                fit=ex.fit(m,theta);ts,la,lb,latent,_,_=fit
                lens,wins=simulate(starts,state,hitter,ex.c,ex.dt,ts,m,ex.base,ex.policy,ex.ch,ex.cr,ex.times,ex.starts,ex.sizes,latent,la,lb,2048,seed,512,32)
                if (wins<0).any():raise ValueError('Unfinished MC paths')
                np.savez_compressed(checkpoint,lens=lens,wins=wins)
            for n in grids:
                cr,bs,fc,fb=metrics(lens[:,:n],wins[:,:n],test)
                rows.append(dict(seed=seed,model=name,mc=n,crps=cr.mean(),winner_brier=bs.mean(),fair_crps=fc.mean(),fair_brier=fb.mean()))
                if m==0:baseline[n]=(cr,bs,fc,fb)
                else:
                    for k,x,base in zip(['crps','winner_brier','fair_crps','fair_brier'],[cr,bs,fc,fb],baseline[n]):
                        d,lo,hi=paired_bootstrap(x-base,test.match_id)
                        pairs.append(dict(seed=seed,model=name,mc=n,metric=k,delta=d,lo95=lo,hi95=hi))
            if seed==SEED+21:
                cr,bs,fc,fb=metrics(lens,wins,test)
                for k,x in [('crps',cr),('winner_brier',bs)]:
                    for label,cond in [('short',test.length<6),('medium',test.length.between(6,12)),('long',test.length.between(13,24)),('very_long',test.length>=25)]:
                        if cond.sum():sub.append(dict(model=name,metric=k,posthoc_length_group=label,n=int(cond.sum()),score=x[cond].mean()))
            pd.DataFrame(rows).to_csv(out/'H_mc_convergence.csv',index=False)
            pd.DataFrame(pairs).to_csv(out/'H_mc_paired.csv',index=False)
            print('MC',seed,name,flush=True)
    pd.DataFrame(sub).to_csv(out/'G_length_subgroups.csv',index=False)
    # Actual pre-event subgroup NLL; thresholds learned from training only.
    features=pd.read_parquet(out/'actual_features.parquet');ix=features.row.to_numpy(int)
    for m,name in enumerate(MODELS):
        theta=fr['natural'] if m==0 else fr['models'][name]
        p=ex.probabilities(m,ex.fit(m,theta),ex.train|ex.val|ex.test);loss=nll_rows(p,features.event.to_numpy())
        features['loss']=loss
        for variable in ['stroke_no','cum_H','cum_R','cum_difference','max_power_H']:
            cuts=np.unique(np.quantile(features.loc[features.split.eq('train'),variable],[0,.5,.9,.99,1]))
            bins=np.digitize(features[variable],cuts[1:-1])
            for b in np.unique(bins):
                take=features.split.eq('test')&(bins==b)
                if take.any():visits.append(dict(model=name,variable=variable,bin=int(b),n=int(take.sum()),nll=loss[take].mean()))
        for player,r in features[features.split.eq('test')].groupby('actor'):
            visits.append(dict(model=name,variable='player',bin=player,n=len(r),nll=r.loss.mean()))
    pd.DataFrame(visits).to_csv(out/'G_prospective_subgroups_players.csv',index=False)
    # Same validation cohort, MC and CRN; steps are the only changed input.
    val=ex.cohort[ex.cohort.split.eq('validation')].sort_values('row');res=[]
    for steps in [8,16,32,64,128,256]:
        ex.steps=steps
        for m,name in enumerate(MODELS):
            theta=fr['natural'] if m==0 else fr['models'][name]
            met=ex.evaluate(m,theta,ex.val,val,256,SEED+30)
            res.append(dict(steps=steps,model=name,**met))
        pd.DataFrame(res).to_csv(out/'A_integration_metric_sensitivity.csv',index=False)
    ex.steps=32
    # Exact state trace from independent solver on selected real whole rallies.
    from reference import reference
    r=ex.f[KEY].drop_duplicates().sample(12,random_state=SEED)
    ids=pd.MultiIndex.from_frame(ex.f[KEY]).isin(pd.MultiIndex.from_frame(r));rr=[]
    for name,theta in fr['models'].items():
        E0,S0,Pc=theta[:3];E,S=trajectory(ex.new,ex.c,ex.dt,ex.valid,E0,S0,Pc)
        er=np.full(2,E0);sr=np.full(2,S0)
        for i in np.flatnonzero(ids):
            if ex.new[i]:er[:]=E0;sr[:]=S0
            rr.append(dict(model=name,row=i,max_E_error=float(abs(er-E[i]).max()/E0),max_S_error=float(abs(sr-S[i]).max()/S0)))
            if ex.valid[i]:
                for p in [0,1]:er[p],sr[p],_=reference(er[p],min(sr[p],S0*er[p]/E0),ex.c[i,p],ex.dt[i],E0,S0,Pc)
    pd.DataFrame(rr).to_csv(out/'A_actual_reference_trace.csv',index=False)
