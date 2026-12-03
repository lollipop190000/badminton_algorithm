"""Calibration residuals, time-law sensitivity and measured-state information."""
from scipy.special import expit
from common import *

def run(ex,out):
    rows=[];fr=frozen();gflat=np.repeat(np.arange(G),np.diff(ex.off));ids=ex.flat
    for m,name in enumerate(MODELS[1:],1):
        fit=ex.fit(m,fr['models'][name]);theta,la,lb,latent,sh,sr=fit;E0,S0,Pc,be,bf=theta
        if m==1:
            L=expit(la[gflat]+be*(1-sh[ids]/S0));F=expit(lb[gflat]+bf*(1-sr[ids]/S0))
            Q=ex.base[gflat,2:]/ex.base[gflat,2:].sum(1,keepdims=True)*((1-L)*(1-F))[:,None]
        else:
            rr=rrows(gflat,sr[ids],Pc,ex.cr,ex.times,ex.starts,ex.sizes)
            Q=(ex.base[gflat,2:] if m==2 else latent[gflat])*rr
            L=ex.base[gflat,0]
        W=1-L-Q.sum(1);pred=np.column_stack([L,W,Q]);avg=np.add.reduceat(pred,ex.off[:-1],axis=0)/np.diff(ex.off)[:,None]
        rows.append(dict(model=name,mean_preservation_max_error=float(abs(avg-ex.base).max()),
            probability_sum_max_error=float(abs(pred.sum(1)-1).max()),min_probability=float(pred.min()),
            preservation_required=(m!=2)))
    pd.DataFrame(rows).to_csv(out/'D_mean_preservation.csv',index=False)
    # Time-route donor distributions vs per-edge means and 16 conditional quantiles.
    times0,starts0,sizes0=ex.times,ex.starts,ex.sizes;timesrows=[]
    for scheme in ['empirical','mean','quantile16']:
        if scheme=='mean':
            ex.times=np.array([times0[a:a+b].mean() for a,b in zip(starts0.ravel(),sizes0.ravel())])
            ex.starts=np.arange(G*16,dtype=np.int64).reshape(G,16);ex.sizes=np.ones((G,16),np.int64)
        elif scheme=='quantile16':
            # Conditional donor approximation; all sources are training visits.
            unique=np.unique(np.column_stack([starts0.ravel(),sizes0.ravel()]),axis=0)
            data=[];mapping={}
            for a,b in unique:
                mapping[(a,b)]=len(data);sample=times0[a:a+b]
                data.extend(sample[np.linspace(0,b-1,min(16,b),dtype=int)])
            ex.times=np.array(data);ex.starts=np.array([mapping[(a,b)] for a,b in zip(starts0.ravel(),sizes0.ravel())],dtype=np.int64).reshape(G,16)
            ex.sizes=np.minimum(sizes0,16)
        else:ex.times,ex.starts,ex.sizes=times0,starts0,sizes0
        for m,name in enumerate(MODELS):
            t=fr['natural'] if m==0 else fr['models'][name]
            try:
                p=ex.probabilities(m,ex.fit(m,t),ex.val)
                timesrows.append(dict(scheme=scheme,model=name,valid=True,**scores(p,ex.y[ex.val],ex.z[ex.val])))
            except ValueError as err:timesrows.append(dict(scheme=scheme,model=name,valid=False,error=str(err)))
        pd.DataFrame(timesrows).to_csv(out/'D_time_sensitivity.csv',index=False)
    ex.times,ex.starts,ex.sizes=times0,starts0,sizes0
    # Archived movement-derived covariates exist, but no measured velocity or
    # acceleration is manufactured. Their correlation with frozen table costs
    # quantifies information removed by using a state lookup instead of trajectories.
    mask=ex.valid&ex.train;f=ex.f.loc[mask];n=len(f)
    h=ex.h[mask];c=ex.c[mask];pairs=[]
    for role,p in [('H',h),('R',1-h)]:
        actual=np.column_stack([f.M3_A+f.cshot_A,f.M3_B+f.cshot_B])[np.arange(n),p]
        lookup=c[np.arange(n),p]
        pairs.append(dict(role=role,archived_vs_lookup_spearman=float(pd.Series(actual).corr(pd.Series(lookup),method='spearman')),
            mean_abs_difference=float(abs(actual-lookup).mean()),archived_sd=float(actual.std()),lookup_sd=float(lookup.std()),
            physical_caveat='both are model-derived proxies, not measured metabolic energy'))
    pd.DataFrame(pairs).to_csv(out/'B_observed_proxy_vs_lookup.csv',index=False)
