"""A-D: numerical, causal-order and frozen-candidate audit on actual data."""
import json
import numpy as np
import pandas as pd
from scipy.special import logit
from common import *
from reference import reference
from core import advance, additional, calibrated, fit_logistic_group, logistic

def numerical(out):
    rng=np.random.default_rng(SEED);cases=[]
    for E0,S0,Pc in [(100.,10.,5.),(.01,.001,1.),(1e8,1e8,1e8)]:
        for ratio in (0,.4,1,2):
            for frac in (0,.2,1):
                for t in (1e-6,1.,100.):
                    cases.append((E0,S0*frac,ratio*Pc*t,t,E0,S0,Pc))
    # Moving obstacle can touch and later release before depletion.
    cases += [(10,100,10,1,10,100,2),(1,.1,1000,1,1,.1,0)]
    for _ in range(120):
        E0,S0=np.exp(rng.uniform(-4,8,2));Pc=np.exp(rng.uniform(-3,7));E=E0*rng.uniform(.01,1)
        cases.append((E,S0*E/E0*rng.uniform(),E0*rng.uniform(0,10),np.exp(rng.uniform(-5,3)),E0,S0,Pc))
    rows=[]
    for i,case in enumerate(cases):
        E,S,c,t,E0,S0,Pc=case
        er,sref,ok=reference(*case)
        for n in (8,16,32,64,128,256):
            en,sn=advance(*case,steps=n)
            es,ss=scalar(*case,n)
            rows.append(dict(case=i,E=E,S=S,c=c,t=t,E0=E0,S0=S0,Pc=Pc,steps=n,
                reference_E=er,reference_S=sref,E_error=abs(en-er)/E0,S_error=abs(sn-sref)/S0,
                scalar_error=abs(ss-sn)/S0,invariant=bool(0<=en<=E+E0*1e-12 and 0<=sn<=S0*(en/E0)+S0*1e-12),
                cap_roundoff=(sn-S0*(en/E0))/S0,
                demand_pass=bool(max(c-Pc*t,0)<=S),path_pass=ok))
    d=pd.DataFrame(rows);d.to_csv(out/'A_reference_cases.csv',index=False)
    b=np.array([.1,.2,.3,.4]);hh=np.linspace(0,1,50)
    aa,bb=fit_logistic_group(b,hh,hh[::-1],0,0)
    ps=[additional(b,np.ones(2)),calibrated(b,np.ones(2),np.ones(2)),
        logistic(np.tile(b,(50,1)),hh,hh[::-1],0,0,aa,bb)]
    dump(out/'A_numerical.json',dict(cases=len(cases),invariant_failures=int((~d.invariant).sum()),
         max_E_error=d.E_error.max(),max_scalar_error=d.scalar_error.max(),
         max_S_error_32=d[d.steps==32].S_error.max(),
         null_max_error=max(float(abs(p-b).max()) for p in ps),
         demand_disagreements=int(d[d.steps==32].eval('demand_pass != path_pass').sum())))

def actual(ex,out):
    f=ex.f;mask=ex.train|ex.val|ex.test;ix=np.flatnonzero(mask);n=len(f);hh=ex.h
    groups=ex.groups;cost=ex.c;valid=ex.valid
    # Independent ledger identity and shifted-state checks, within rally only.
    nxt=f.groupby(KEY,sort=False).shift(-1);cont=f.event.eq(2).to_numpy()&f.valid.to_numpy()
    st=f.state.to_numpy();z=ex.z
    rawusable=cont&(st>=0)&(z>=0)&nxt.state.notna().to_numpy()
    usable=rawusable&f.eligible.to_numpy()
    idxerrors=int(np.sum(nxt.state.to_numpy()[usable]!=(st[usable]%256)*16+z[usable]))
    roleerrors=int(np.sum(nxt.hitter.to_numpy()[cont]==f.hitter.to_numpy()[cont]))
    pre=f.stroke_no.lt(4).to_numpy()&valid
    prefix_expected=f[['M3_A','M3_B']].to_numpy()+f[['cshot_A','cshot_B']].to_numpy()
    # Prediction invariance to CURRENT/future cost and duration: replay pre-state.
    theta=frozen()['models']['M-Logistic'];E0,S0,Pc=theta[:3]
    E,S=trajectory(ex.new,cost,ex.dt,valid,E0,S0,Pc)
    target=ix[len(ix)//2];perturb=cost.copy();perturb[target:]*=1.7
    dt=ex.dt.copy();dt[target:]=np.where(np.isfinite(dt[target:]),dt[target:]*.7,dt[target:])
    Ep,Sp=trajectory(ex.new,perturb,dt,valid,E0,S0,Pc)
    dump(out/'A_index_and_order.json',dict(rows=n,eligible=int(mask.sum()),state_shift_errors=idxerrors,
        excluded_incomplete_history_shift_aliases=int(np.sum(nxt.state.to_numpy()[rawusable]!=(st[rawusable]%256)*16+z[rawusable])),
        scalar_cap_roundoff_max=float(np.max(S-S0*(E/E0))),
        repeated_hitter_errors=roleerrors,prefix_rows=int(pre.sum()),prefix_cost_error=float(abs(cost[pre]-prefix_expected[pre]).max()),
        current_future_perturb_prestate_error=float(abs(S[target]-Sp[target]).max()),
        description='pre-event S is stored before current cost/time or event; every interval updates A and B once',
        prefix_limit='Archived first-three cost proxy retained; fixed A/B coordinates verified in upstream merge_datasets.py lines 134-166.',
        prefix_source_sha256=digest(ROOT/'01_data_16zone/code/src/merge_datasets.py')))
    samples=f[KEY].drop_duplicates().sample(5,random_state=SEED)
    longest=f.groupby(KEY).size().nlargest(3).reset_index()[KEY]
    keys=pd.concat([samples,longest]).drop_duplicates()
    trace=f.merge(keys,on=KEY,how='inner').index # merge loses original index; use MultiIndex membership
    take=pd.MultiIndex.from_frame(f[KEY]).isin(pd.MultiIndex.from_frame(keys))
    trace=f.loc[take,KEY+['stroke_no','hitter','actor','receiver','state','action','event','split']].copy()
    trace['cost_A']=cost[take,0];trace['cost_B']=cost[take,1];trace['dt']=ex.dt[take]
    trace['interval_used']=valid[take];trace['prefix_proxy']=f.loc[take,'stroke_no'].lt(4).to_numpy()
    trace['E_A_pre']=E[take,0];trace['E_B_pre']=E[take,1];trace['S_A_pre']=S[take,0];trace['S_B_pre']=S[take,1]
    trace['Smax_A_pre']=S0*E[take,0]/E0;trace['Smax_B_pre']=S0*E[take,1]/E0
    trace.to_csv(out/'A_rally_trace.csv',index=False)
    counts=np.bincount(groups[ex.train],minlength=G)
    sparse=[]
    for name,m in [('train',ex.train),('validation',ex.val),('historical_test',ex.test)]:
        for label,condition in [('unseen',counts==0),('1_to_4',(counts>0)&(counts<5)),('5_plus',counts>=5)]:
            sparse.append(dict(split=name,category=label,space_count=int(condition.sum()),visits=int(condition[groups[m]].sum()),total_visits=int(m.sum())))
    pd.DataFrame(sparse).to_csv(out/'G_state_support.csv',index=False)
    # Cost rows are post-hoc; history features below are strictly shifted.
    cc=np.where(valid[:,None],cost,0);tt=np.where(valid,ex.dt,0)
    history=pd.DataFrame(cc,columns=['A','B']).groupby([f[k] for k in KEY],sort=False).cumsum().to_numpy()-cc
    elapsed=pd.Series(tt).groupby([f[k] for k in KEY],sort=False).cumsum().to_numpy()-tt
    frame=f.loc[mask,KEY+['stroke_no','actor','receiver','hitter','event','state','action','split']].copy()
    frame['row']=ix;frame['cum_H']=history[ix,hh[ix]];frame['cum_R']=history[ix,1-hh[ix]]
    frame['elapsed']=elapsed[ix];frame['cum_difference']=frame.cum_H-frame.cum_R
    for p in (0,1):
        recent=pd.Series(cc[:,p]).groupby([f[k] for k in KEY],sort=False).transform(lambda s:s.shift(1).rolling(3,min_periods=1).sum()).fillna(0).to_numpy()
        frame['recent_'+str(p)]=recent[ix]
    frame['recent_H']=np.where(frame.hitter.eq('A'),frame.recent_0,frame.recent_1)
    frame['recent_R']=np.where(frame.hitter.eq('A'),frame.recent_1,frame.recent_0)
    recent_dt=pd.Series(tt).groupby([f[k] for k in KEY],sort=False).transform(lambda s:s.shift(1).rolling(3,min_periods=1).sum()).fillna(0).to_numpy()
    frame['recent_dt']=recent_dt[ix]
    last5=np.zeros((n,2));maxp=np.zeros((n,2))
    for _,r in f.groupby(KEY,sort=False):
        ids=r.index.to_numpy();lo=0;psum=np.zeros(2);pmax=np.zeros(2)
        for j,i in enumerate(ids):
            while lo<j and elapsed[i]-elapsed[ids[lo]]>5:psum-=cc[ids[lo]];lo+=1
            last5[i]=psum;maxp[i]=pmax
            psum+=cc[i]
            if valid[i]:pmax=np.maximum(pmax,cc[i]/ex.dt[i])
    frame['last5_H']=last5[ix,hh[ix]];frame['last5_R']=last5[ix,1-hh[ix]]
    frame['max_power_H']=maxp[ix,hh[ix]];frame['max_power_R']=maxp[ix,1-hh[ix]]
    frame['cost_H_posthoc']=cost[ix,hh[ix]];frame['cost_R_posthoc']=cost[ix,1-hh[ix]]
    frame['dt_posthoc']=ex.dt[ix];frame['length_posthoc']=f.groupby(KEY).stroke_no.transform('max').to_numpy()[ix]
    frame['E_H']=E[ix,hh[ix]]/E0;frame['E_R']=E[ix,1-hh[ix]]/E0
    frame['S_H']=S[ix,hh[ix]]/S0;frame['S_R']=S[ix,1-hh[ix]]/S0
    frame['S_cap_H']=np.divide(S[ix,hh[ix]],S0*E[ix,hh[ix]]/E0,out=np.zeros(len(ix)),where=E[ix,hh[ix]]>0)
    frame['S_cap_R']=np.divide(S[ix,1-hh[ix]],S0*E[ix,1-hh[ix]]/E0,out=np.zeros(len(ix)),where=E[ix,1-hh[ix]]>0)
    # Prospective demand proxies integrate the train donor law, never actual current dt.
    g=groups[ix];donor_mean=np.array([ex.times[a:a+b].mean() for a,b in zip(ex.starts.ravel(),ex.sizes.ravel())]).reshape(G,16)
    avg_cost=(ex.cr[g]*ex.base[g,2:]).sum(1)/ex.base[g,2:].sum(1)
    avg_time=(donor_mean[g]*ex.base[g,2:]).sum(1)/ex.base[g,2:].sum(1)
    frame['expected_D']=np.maximum(avg_cost-Pc*avg_time,0)/S0
    frame['expected_margin']=frame.S_R-frame.expected_D
    frame.to_parquet(out/'actual_features.parquet',index=False,compression='zstd')
    dist=[]
    for name,x in [('all_cost',cost[valid]),('hitter_cost',cost[valid,hh[valid]]),('receiver_cost',cost[valid,1-hh[valid]]),('power',cost[valid]/ex.dt[valid,None]),('cumulative',history[mask]),('elapsed',elapsed[mask])]:
        dist.append(dict(variable=name,**summary(x)))
    pd.DataFrame(dist).to_csv(out/'B_cost_distribution.csv',index=False)
    costframe=f.loc[valid,['state','action','shot_type_standardized','stroke_no','hitter','actor']].copy()
    costframe['c_H']=cost[valid,hh[valid]];costframe['c_R']=cost[valid,1-hh[valid]];costframe['dt']=ex.dt[valid]
    for key in ['state','shot_type_standardized','stroke_no','hitter','actor']:
        costframe.groupby(key)[['c_H','c_R','dt']].agg(['count','mean','std','min','max']).to_csv(out/('B_by_'+key+'.csv'))
    # Full table is deterministic conditional on state/action/zone/role.
    correlations=costframe[['c_H','c_R','dt']].corr(method='spearman').reset_index()
    correlations.to_csv(out/'B_cost_time_correlations.csv',index=False)
    # Train-only timing hierarchy coverage, not theoretical state-space coverage.
    donor_exact=np.bincount((groups[ex.train&valid]*16+z[ex.train&valid]),minlength=G*16).reshape(G,16)
    dump(out/'D_time_donor.json',dict(exact_edges_at_least5=int((donor_exact>=5).sum()),total_edges=G*16,
        exact_train_visit_share=float((donor_exact[groups[ex.train&valid],z[ex.train&valid]]>=5).mean()),
        exact_evaluation_visit_share=float((donor_exact[g,z[ix].clip(0,15)]>=5).mean()),
        terminal_duration_observed=int(np.isfinite(ex.dt[f.terminal.eq(1)]).sum()),
        failure_requirement_identifiable=False,selection_bias='donors contain successful intervals only'))
    chosen=[];fr=frozen()
    for m in (1,2,3):
        name=MODELS[m];chosen.append((name,'frozen',fr['models'][name]))
        a=json.loads((TOP/'results/stage1-20261203/stage1_summary.json').read_text())[name]
        chosen.append((name,'stage1_nll',a['best_training_nll']['theta']))
    val=json.loads((TOP/'results/stage2-20261203/validation.json').read_text())
    for name,d in val['selected'].items():
        for obj,row in d.items():chosen.append((name,'stage2_'+obj,row['theta']))
    # Deliberate boundary and active candidates, separately labeled.
    chosen.extend([(MODELS[1],'active_control',[277.,39.,42.,5.,5.]),(MODELS[2],'active_control',[277.,39.,42.])])
    stats=[];sat=[];prob=[];phys=[];validity=[];saved=set()
    for name,origin,theta in chosen:
        key=(name,tuple(theta))
        if key in saved:continue
        saved.add(key);E0,S0,Pc=theta[:3];m=MODELS.index(name)
        E,S=trajectory(ex.new,cost,ex.dt,valid,E0,S0,Pc)
        x=E[ix]/E0;s=S[ix]/S0;cap=np.divide(s,x,out=np.zeros_like(s),where=x>0)
        active=valid&mask;aa=np.flatnonzero(active)
        power=cost[aa]/ex.dt[aa,None];d=np.maximum(cost[aa]-Pc*ex.dt[aa,None],0)
        for v,xx in [('E/E0',x),('S/S0',s),('S/Smax',cap),('P/Pc',power/Pc),('D',d),('S-D',S[aa]-d)]:
            stats.append(dict(model=name,origin=origin,theta=json.dumps(theta),variable=v,**summary(xx)))
        for eps in (1e-2,1e-4,1e-6):
            sat.append(dict(model=name,origin=origin,epsilon=eps,E_near1=float((x>1-eps).mean()),E_near0=float((x<eps).mean()),
                S_near1=float((s>1-eps).mean()),S_near0=float((s<eps).mean()),cap_near1=float((cap>1-eps).mean()),
                S_zero=float((s==0).mean()),power_above=float((power>Pc).mean()),D_zero=float((d==0).mean()),
                observed_success_infeasible_both_players=float((d>S[aa]).mean()),
                observed_success_infeasible_receiver=float((d[np.arange(len(aa)),1-hh[aa]]>S[aa,1-hh[aa]]).mean())))
        # All full-time depletion checks (no optimization of frozen parameters).
        c0=cost[aa,1-hh[aa]];s0=S[aa,1-hh[aa]];e0=E[aa,1-hh[aa]];t0=ex.dt[aa]
        high=(c0/t0)>Pc;old=np.maximum(c0-Pc*t0,0)<=s0
        # Use production scalar here: core.advance rejects a few rounded scalar
        # caps at large S0 due to its absolute 1e-12 state validation tolerance.
        sfinal=np.array([scalar(ee,ss,cc,tt,E0,S0,Pc,32)[1] for ee,ss,cc,tt in zip(e0,s0,c0,t0)])
        shortage=high&(sfinal<=S0*1e-12)&(c0-Pc*t0>0)
        # Independent reference for every putative discrepancy plus deterministic sample.
        cand=np.flatnonzero(old&shortage)
        chosen_indices=np.unique(np.r_[cand,np.linspace(0,len(aa)-1,min(160,len(aa)),dtype=int)])
        for j in chosen_indices:
            _,_,pathok=reference(e0[j],s0[j],c0[j],t0[j],E0,S0,Pc)
            if pathok!=old[j]:
                phys.append(dict(model=name,origin=origin,row=int(aa[j]),cost=c0[j],dt=t0[j],E=e0[j],S=s0[j],E0=E0,S0=S0,Pc=Pc,old_pass=bool(old[j]),reference_pass=bool(pathok)))
        try:
            fit=ex.fit(m,theta);p=ex.probabilities(m,fit,mask);p0=ex.base[g]
            dp=p-p0
            prob.append(dict(model=name,origin=origin,theta=json.dumps(theta),max_abs_change=abs(dp).max(),mean_abs_change=abs(dp).mean(),
                mean_added_W=float(dp[:,1].mean()),max_added_W=float(dp[:,1].max()),changed_fraction=float((abs(dp).max(1)>1e-10).mean()),
                fatigue_H_R_correlation=float(np.corrcoef(s[:,0],s[:,1])[0,1]),**scores(p,ex.y[mask],z[mask])))
            if m in (2,3):
                rr=rrows(g,S[ix,1-hh[ix]],Pc,ex.cr,ex.times,ex.starts,ex.sizes)
                prob[-1].update(r_one=float((rr==1).mean()),r_zero=float((rr==0).mean()))
            if m==1:
                la,lb=fit[1:3];hH=1-S[ix,hh[ix]]/S0;hR=1-S[ix,1-hh[ix]]/S0
                validb=(ex.base[:,0]>0)&(ex.base[:,0]<1)&(ex.base[:,1]>0)&(ex.base[:,1]<1-ex.base[:,0])
                pd.DataFrame({'group':np.flatnonzero(validb),'delta_e':la[validb]-logit(ex.base[validb,0]),
                    'delta_f':lb[validb]-logit(ex.base[validb,1]/(1-ex.base[validb,0]))}).to_csv(out/('D_intercepts_'+origin+'.csv'),index=False)
                if origin=='frozen':
                    q=pd.DataFrame(dict(row=ix,beta_h_H=theta[3]*hH,beta_h_R=theta[4]*hR,L_change=dp[:,0],W_change=dp[:,1],Q_change=dp[:,2:].sum(1)))
                    q.to_parquet(out/'D_logistic_changes.parquet',index=False)
            if origin=='frozen':
                pd.DataFrame({'row':ix,'E_A':E[ix,0],'E_B':E[ix,1],'S_A':S[ix,0],'S_B':S[ix,1]}).to_parquet(out/(name+'_states.parquet'),index=False)
        except ValueError as err:prob.append(dict(model=name,origin=origin,theta=json.dumps(theta),error=str(err)))
        if m==3:
            mr=means(S[np.arange(n),1-hh],Pc,ex.cr,ex.times,ex.starts,ex.sizes,ex.flat,ex.off)
            latent=np.divide(ex.base[:,2:],mr,out=np.full_like(mr,np.inf),where=mr>0)
            slack=1-ex.base[:,0]-latent.sum(1)
            validity.append(dict(model=name,origin=origin,invalid_groups=int((slack<-1e-12).sum()),invalid_observed_groups=int(((slack<-1e-12)&(counts>0)).sum()),min_slack=float(np.nanmin(slack)),mean_r=float(mr.mean())))
            if origin=='frozen':pd.DataFrame(dict(group=np.arange(G),train_visits=counts,slack=slack,mean_r=mr.mean(1))).to_csv(out/'D_calibrated_slack.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'C_state_distributions.csv',index=False)
    pd.DataFrame(sat).to_csv(out/'C_saturation.csv',index=False)
    pd.DataFrame(prob).to_csv(out/'D_probability_changes.csv',index=False)
    pd.DataFrame(phys,columns=['model','origin','row','cost','dt','E','S','E0','S0','Pc','old_pass','reference_pass']).to_csv(out/'A_feasibility_disagreements.csv',index=False)
    pd.DataFrame(validity).to_csv(out/'D_validity.csv',index=False)
    return frame

def ledger(out):
    rows=[]
    for stage,path in [('stage1',TOP/'results/stage1-20261203/candidates.jsonl'),('stage2',TOP/'results/stage2-20261203/stage2_candidates.jsonl')]:
        for l in path.read_text().splitlines():
            d=json.loads(l);metrics=d.get('train') if stage=='stage1' else d.get('metrics')
            rows.append(dict(stage=stage,model=d['model'],theta=json.dumps(d['theta']),valid=metrics is not None,error=d.get('reason',d.get('error')),**(metrics or {})))
    d=pd.DataFrame(rows);d.to_csv(out/'F_all_candidates.csv',index=False)
    d[d.valid].groupby(['stage','model'])[['stroke_nll','crps','winner_brier']].agg(['count','min','max','std']).to_csv(out/'F_candidate_ranges.csv')
    d[d.valid][['stroke_nll','crps','winner_brier']].corr().to_csv(out/'H_objective_correlations.csv')

def run(ex,out):
    numerical(out);frame=actual(ex,out);ledger(out)
    return frame
