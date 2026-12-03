"""B/C/E: held-match predictive controls; strictly pre-event features."""
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import OneHotEncoder,StandardScaler,SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from common import *

def pair_fit(ex,hh,hr,beta):
    be,bf=beta
    la,lb=logits(ex.base,hh,hr,be,bf,ex.flat,ex.off)
    g=ex.groups;good=(g>=0)&(g<G);p=np.zeros((len(g),3));gg=g[good]
    L=expit(la[gg]+be*hh[good]);F=expit(lb[gg]+bf*hr[good])
    p[good]=np.column_stack([L,(1-L)*F,(1-L)*(1-F)])
    return p

def fit_beta(ex,hh,hr):
    y=ex.y
    def loss(b):
        p=pair_fit(ex,hh,hr,b)
        # Frozen dynamics have very small fatigue variation: rescale loss so
        # L-BFGS-B's absolute gradient threshold does not return the start point.
        return float(-np.log(np.maximum(p[ex.train,y[ex.train]],1e-300)).mean())*1e4
    candidates=[]
    for start in ([0.,0.],[2.,2.]):
        r=minimize(loss,start,method='L-BFGS-B',bounds=[(0,30)]*2,options={'maxiter':25,'maxfun':60,'gtol':1e-7,'ftol':1e-12})
        candidates.append((r.fun,r.x))
    _,b=min(candidates,key=lambda v:v[0]);return b,pair_fit(ex,hh,hr,b)

def evaluate_prob(ex,p,name,out,rows):
    r=dict(experiment=name)
    for label,m in [('train',ex.train),('validation',ex.val),('historical_test',ex.test)]:
        r[label+'_nll']=float(-np.log(np.maximum(p[m,ex.y[m]],1e-300)).mean())
    pn=aggregate(ex.base[ex.groups[ex.test]])
    delta=-np.log(np.maximum(p[ex.test,ex.y[ex.test]],1e-300))+np.log(pn[np.arange(ex.test.sum()),ex.y[ex.test]])
    d,lo,hi=paired_bootstrap(delta,ex.f.loc[ex.test,'match_id'])
    r.update(delta_vs_natural=d,lo95=lo,hi95=hi);rows.append(r)
    pd.DataFrame(rows).to_csv(out/'E_alternative_link.csv',index=False)

def cost_controls(ex,out):
    f=ex.f;c=ex.c;valid=ex.valid;train=ex.train&valid;h=ex.h
    # Role/last-zone/action representative estimated only from successful train.
    k=(f.state.clip(lower=0).to_numpy(int)%16)*8+f.action.clip(lower=0).to_numpy(int)
    med=np.nanmedian(c[train],axis=0);mean_power=np.median(c[train]/ex.dt[train,None],axis=0)
    role=np.column_stack([c[np.arange(len(c)),h],c[np.arange(len(c)),1-h]])
    tab=pd.DataFrame(dict(k=k[train],H=role[train,0],R=role[train,1])).groupby('k')[['H','R']].median()
    reps=tab.reindex(k).fillna(pd.Series(dict(H=np.median(role[train,0]),R=np.median(role[train,1])))).to_numpy()
    representative=np.empty_like(c);representative[np.arange(len(c)),h]=reps[:,0];representative[np.arange(len(c)),1-h]=reps[:,1]
    controls={'actual_M3':c,'context_representative':representative,'constant_cost':np.tile(med,(len(c),1)),
        'constant_power':np.where(valid[:,None],ex.dt[:,None]*mean_power,np.nan)}
    rng=np.random.default_rng(SEED);shuffled=np.empty_like(role)
    # Stratified train-only donor assignment, joint H/R preserved; no future test draw.
    # Match dt bins computed on train only to retain broad time/cost structure.
    cuts=np.quantile(ex.dt[train],[.25,.5,.75]);bins=np.digitize(np.nan_to_num(ex.dt,nan=0),cuts)
    for key in np.unique(k):
        for b in range(4):
            dest=np.flatnonzero((k==key)&(bins==b));pool=np.flatnonzero(train&(k==key)&(bins==b))
            if not len(pool):pool=np.flatnonzero(train&(f.action.to_numpy()==key%8)&(bins==b))
            if not len(pool):pool=np.flatnonzero(train)
            if len(dest):shuffled[dest]=role[rng.choice(pool,len(dest),replace=True)]
    shc=np.empty_like(c);shc[np.arange(len(c)),h]=shuffled[:,0];shc[np.arange(len(c)),1-h]=shuffled[:,1]
    controls['stratified_train_donor']=shc
    theta=frozen()['models']['M-Logistic'];E0,S0,Pc=theta[:3];rows=[];link=[]
    # Independent beta refit for every control, common frozen physical scales.
    # This isolates input information without repeating the full five-dimensional search.
    for name,cc in controls.items():
        E,S=trajectory(ex.new,cc,ex.dt,valid,E0,S0,Pc)
        hh=1-S[np.arange(len(c)),h]/S0;hr=1-S[np.arange(len(c)),1-h]/S0
        b,p=fit_beta(ex,hh,hr);evaluate_prob(ex,p,'cost_'+name,out,link)
        rows.append(dict(control=name,beta_e=b[0],beta_f=b[1],physical_scales='frozen; beta independently refitted',**link[-1]))
        pd.DataFrame(rows).to_csv(out/'B_cost_controls.csv',index=False)
    # Alternative fatigue variables; transform scales from train only.
    frame=pd.read_parquet(out/'actual_features.parquet');ix=frame.row.to_numpy(int)
    variables={'h_short':(1-frame.S_H,1-frame.S_R),'h_long':(1-frame.E_H,1-frame.E_R),
       'h_relative_cap':(1-frame.S_cap_H,1-frame.S_cap_R),
       'cumulative_cost':(frame.cum_H,frame.cum_R),'recent_cost':(frame.recent_H,frame.recent_R),
       'recent_5_seconds':(frame.last5_H,frame.last5_R),
       'recent_power':(frame.recent_H/np.maximum(frame.recent_dt,1e-3),frame.recent_R/np.maximum(frame.recent_dt,1e-3)),
       'stroke_count':(frame.stroke_no-1,frame.stroke_no-1),'elapsed_time':(frame.elapsed,frame.elapsed)}
    for name,(aa,bb) in variables.items():
        hh=np.zeros(len(c));hr=hh.copy();tr=frame.split.eq('train').to_numpy()
        a=np.asarray(aa);b=np.asarray(bb);scale=max(np.quantile(np.r_[a[tr],b[tr]],.95),1e-8)
        hh[ix]=np.clip(a/scale,0,5);hr[ix]=np.clip(b/scale,0,5)
        # Populate noneligible past records through the same pre-event arrays only
        # where needed by fallback visit routes (all route sources are eligible).
        beta,p=fit_beta(ex,hh,hr);evaluate_prob(ex,p,'fatigue_'+name,out,link)
    # Fixed vs beta-refitted dynamic ablations, long and short effects separately.
    ab=[]
    for mode,name in enumerate(['both','long_only','short_only','no_long_decay','no_recovery','no_CP_direct_recovery']):
        E,S=trajectory(ex.new,c,ex.dt,valid,E0,S0,Pc,mode=mode)
        hh=1-S[np.arange(len(c)),h]/S0;hr=1-S[np.arange(len(c)),1-h]/S0
        for fitkind in ['fixed','refit_beta']:
            beta=theta[3:5] if fitkind=='fixed' else fit_beta(ex,hh,hr)[0]
            p=pair_fit(ex,hh,hr,beta);r={'mode':name,'fit':fitkind,'beta_e':beta[0],'beta_f':beta[1]}
            for label,m in [('train',ex.train),('validation',ex.val),('historical_test',ex.test)]:r[label+'_nll']=float(-np.log(np.maximum(p[m,ex.y[m]],1e-300)).mean())
            ab.append(r)
        pd.DataFrame(ab).to_csv(out/'C_ablations.csv',index=False)

def flexible(ex,out):
    frame=pd.read_parquet(out/'actual_features.parquet');f=ex.f.loc[frame.row]
    context=frame[['state','action','actor','receiver']].astype(str)
    enc=OneHotEncoder(handle_unknown='ignore',dtype=float)
    tr=frame.split.eq('train').to_numpy();va=frame.split.eq('validation').to_numpy();te=frame.split.eq('test').to_numpy()
    X=enc.fit_transform(context[tr]);XX=enc.transform(context)
    fn=['E_H','E_R','S_H','S_R','S_cap_H','S_cap_R','expected_D','expected_margin']
    F=frame[fn].to_numpy();sc=StandardScaler().fit(F[tr]);Z=sc.transform(F)
    densecontext=np.column_stack([f.z1,f.z2,f.z3,f.action]).astype(float)
    y=frame.event.to_numpy();results=[];preds={}
    for kind in ['logistic','spline_GAM','boosting']:
        for add in [False,True]:
            best=None
            if kind=='spline_GAM':
                sp=SplineTransformer(n_knots=4,degree=2,extrapolation='constant').fit(F[tr]);ZZ=sp.transform(F)
            else:ZZ=Z
            A=sparse.hstack([XX,sparse.csr_matrix(ZZ)],format='csr') if add else XX
            dense=np.column_stack([densecontext,Z]) if add else densecontext
            grid=[.1,1,10] if kind!='boosting' else [(2,.1),(2,1.),(3,10.)]
            for option in grid:
                if kind=='boosting':
                    clf=HistGradientBoostingClassifier(max_iter=100,max_depth=option[0],l2_regularization=option[1],learning_rate=.06,early_stopping=False,random_state=SEED)
                    clf.fit(dense[tr],y[tr]);pp=clf.predict_proba(dense)
                else:
                    clf=LogisticRegression(C=option,max_iter=250,solver='lbfgs',tol=1e-5)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore');clf.fit(A[tr],y[tr])
                    pp=clf.predict_proba(A)
                loss=log_loss(y[va],pp[va],labels=[0,1,2])
                if best is None or loss<best[0]:best=(loss,pp,str(option))
            v,pp,option=best;key=kind+('_fatigue' if add else '_context');preds[key]=pp
            r=dict(model=kind,fatigue_added=add,selected=option,validation_nll=v,test_nll=log_loss(y[te],pp[te],labels=[0,1,2]))
            if add:
                p0=preds[kind+'_context'];d=-np.log(pp[te,y[te]])+np.log(p0[te,y[te]])
                delta,lo,hi=paired_bootstrap(d,frame.loc[te,'match_id']);r.update(delta=delta,lo95=lo,hi95=hi)
            results.append(r);pd.DataFrame(results).to_csv(out/'E_flexible_links.csv',index=False)
    # Conditional next-zone and next-shot prediction; only continuation rows.
    # Next state j has known suffix given i; its remaining uncertain component is zone.
    row=frame.row.to_numpy(int);nxt=ex.f.groupby(KEY,sort=False).shift(-1)
    targets={'next_zone':ex.z[row], 'next_shot':nxt.action.to_numpy()[row]}
    next_results=[]
    for target,yy in targets.items():
        good=(y==2)&np.isfinite(yy)&(yy>=0);yy=np.nan_to_num(yy,nan=-1).astype(int)
        labs=np.arange(16 if target=='next_zone' else 8)
        basepp=None
        for add in [False,True]:
            A=sparse.hstack([XX,sparse.csr_matrix(Z)],format='csr') if add else XX
            best=None
            for C in [.1,1.,10.]:
                clf=LogisticRegression(C=C,max_iter=180,solver='lbfgs')
                with warnings.catch_warnings():warnings.simplefilter('ignore');clf.fit(A[tr&good],yy[tr&good])
                pp=clf.predict_proba(A);v=log_loss(yy[va&good],pp[va&good],labels=labs)
                if best is None or v<best[0]:best=(v,pp,C)
            v,pp,C=best;m=te&good;r=dict(target=target,fatigue_added=add,C=C,validation_nll=v,test_nll=log_loss(yy[m],pp[m],labels=labs),n=int(m.sum()))
            if add:
                d=-np.log(pp[m,yy[m]])+np.log(basepp[m,yy[m]])
                delta,lo,hi=paired_bootstrap(d,frame.loc[m,'match_id']);r.update(delta=delta,lo95=lo,hi95=hi)
            else:basepp=pp
            next_results.append(r);pd.DataFrame(next_results).to_csv(out/'E_next_state_action.csv',index=False)

def run(ex,out):
    cost_controls(ex,out);flexible(ex,out)

def clock_control(ex,out):
    """Exploratory follow-up, triggered by next-shot result; not preregistered."""
    frame=pd.read_parquet(out/'actual_features.parquet');row=frame.row.to_numpy(int)
    tr=frame.split.eq('train').to_numpy();va=frame.split.eq('validation').to_numpy();te=frame.split.eq('test').to_numpy()
    yy=ex.f.groupby(KEY,sort=False).shift(-1).action.to_numpy()[row]
    good=frame.event.eq(2).to_numpy()&np.isfinite(yy)&(yy>=0);yy=np.nan_to_num(yy,nan=-1).astype(int)
    enc=OneHotEncoder(handle_unknown='ignore');context=frame[['state','action','actor','receiver']].astype(str)
    enc.fit(context[tr]);X=enc.transform(context)
    clock=np.log1p(frame[['stroke_no','elapsed']].to_numpy());sp=SplineTransformer(n_knots=4,degree=2).fit(clock[tr]);Z=sp.transform(clock)
    fat=frame[['E_H','E_R','S_H','S_R','S_cap_H','S_cap_R','expected_D','expected_margin']].to_numpy()
    sc=StandardScaler().fit(fat[tr]);F=sc.transform(fat);base=None;results=[]
    for add in [False,True]:
        A=sparse.hstack([X,sparse.csr_matrix(Z),sparse.csr_matrix(F if add else np.empty((len(F),0)))],format='csr')
        best=None
        for C in [.1,1.,10.]:
            clf=LogisticRegression(C=C,max_iter=200,solver='lbfgs')
            with warnings.catch_warnings():warnings.simplefilter('ignore');clf.fit(A[tr&good],yy[tr&good])
            pp=clf.predict_proba(A);v=log_loss(yy[va&good],pp[va&good],labels=np.arange(8))
            if best is None or v<best[0]:best=(v,pp,C)
        v,pp,C=best;m=te&good;r=dict(target='next_shot',clock_control=True,fatigue_added=add,C=C,validation_nll=v,test_nll=log_loss(yy[m],pp[m],labels=np.arange(8)),n=int(m.sum()),exploratory=True)
        if add:
            d=-np.log(pp[m,yy[m]])+np.log(base[m,yy[m]])
            delta,lo,hi=paired_bootstrap(d,frame.loc[m,'match_id']);r.update(delta=delta,lo95=lo,hi95=hi)
        else:base=pp
        results.append(r);pd.DataFrame(results).to_csv(out/'E_next_shot_clock_control.csv',index=False)
