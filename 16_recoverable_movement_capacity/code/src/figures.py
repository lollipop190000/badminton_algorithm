"""Thirty requested figure slots, with measured/proxy/scenario/NA scopes explicit.

No terminal demand, physiological failure time or intended target is invented.
Each export has a provenance row and both PNG and vector PDF versions.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_audit import KEY,RALLY,TOPIC
from capacity import Parameters,advance,ceiling,kernel
from fitting import replay_frame

TITLES=[
'Terminal label proportions','Success and terminal candidate counts','Long load proxy in an observed rally',
'Short resource replay in an observed rally','Performed demand and available short resource',
'Observed terminal vs first predicted deficit','Successful reception margin','Terminal candidate demand uncertainty',
'Premature deficit audit','Failure time difference is not identifiable','Failure time agreement is not identifiable',
'Capacity variants: validation likelihood','Development loss surface','Rally length: observed vs model scope',
'Stroke-index terminal hazard calibration','Movement cost components','Distance and short load proxies',
'Partial short-resource recovery','Energy-dependent recovery ceiling','Equal total load, different order',
'Capacity threshold changes the probability kernel','A/B/C/D policies in a common environment',
'Policy-environment cross evaluation','Natural and capacity terminal mechanisms',
'Recommended shot vs short resource','Recommended shot vs long resource','Computed buildup scenario',
'Bellman vs immediate win policy','Parameter and grid sensitivity','Donor uncertainty and threshold sensitivity']


def make_figures(out):
    dest=out/'figures';dest.mkdir(exist_ok=True)
    f=pd.read_parquet(out/'stroke_loads.parquet');frozen=json.loads((out/'C_selection_frozen.json').read_text())
    # A long observed U-ending test rally, selected by length then source order, not fit quality.
    candidates=f[f.split.eq('test')&f.valid].groupby(RALLY,sort=False).filter(lambda q:q['class'].iloc[-1]=='U')
    counts=candidates.groupby(RALLY,sort=False).size();key=counts.idxmax()
    obs=f.set_index(RALLY).loc[[key]].reset_index();idx=obs.stroke_no.to_numpy()
    p=Parameters(**frozen['choices']['long_short']['parameters']);E,S,M=replay_frame(f,p)
    mask=np.logical_and.reduce([f[k].eq(v) for k,v in zip(RALLY,key)]);E=E[mask];S=S[mask];M=M[mask]
    pc=pd.read_csv(out/'policy_cross_evaluation.csv');mc_path=out.parent/'20261202-recovery-verification/mc_verification.csv';mc=pd.read_csv(mc_path) if mc_path.exists() else pd.read_csv(out/'policy_mc.csv');mc=mc[mc.depth.eq(1)] if 'depth' in mc else mc
    grid=pd.read_csv(out/'capacity_development_grid.csv');metrics=pd.read_csv(out/'predictive_metrics.csv')
    pred=pd.read_parquet(out/'predictions.parquet');bf=pd.read_parquet(out/'bfmd_terminal_demand_proxies.parquet')
    ledgers=[]
    def save(n,scope,sources,draw=None,reason=None):
        fig,ax=plt.subplots(figsize=(9,5.3),layout='constrained')
        if draw is not None:draw(ax)
        else:
            ax.axis('off');ax.text(.5,.56,reason,ha='center',va='center',wrap=True,transform=ax.transAxes,fontsize=12)
        ax.set_title(f'{n:02d}. {TITLES[n-1]}\n[{scope}]',fontsize=12)
        name=f'{n:02d}_'+TITLES[n-1].lower().replace(' ','_').replace('/','_')
        for ext in ['png','pdf']:fig.savefig(dest/f'{name}.{ext}',dpi=150)
        plt.close(fig);ledgers.append(dict(figure=n,title=TITLES[n-1],scope=scope,sources=sources,missing_reason=reason or '',png=f'figures/{name}.png',pdf=f'figures/{name}.pdf'))
    a=json.loads((out/'data_audit.json').read_text())
    term={k:v for k,v in a['classes'].items() if k!='C'}
    save(1,'OBSERVED LABELS; U is not fatigue', 'data_audit.json',lambda ax:ax.pie(list(term.values()),labels=list(term),autopct='%1.1f%%'))
    save(2,'OBSERVED LABELS','data_audit.json',lambda ax:(ax.bar(list(a['classes']),list(a['classes'].values())),ax.set_ylabel('Annotated strokes')))
    def long(ax):
        for j in range(2):ax.plot(idx,E[:,j],marker='.',label='AB'[j])
        ax.set(xlabel='Observed stroke',ylabel='E proxy [J/kg]');ax.legend()
    save(3,'FROZEN long_short REPLAY; not measured physiology','stroke_loads.parquet; C_selection_frozen.json',long)
    def short(ax):
        for j in range(2):ax.plot(idx,S[:,j],marker='.',label='AB'[j])
        ax.set(xlabel='Observed stroke',ylabel='S proxy [equivalent m]');ax.legend()
    save(4,'FROZEN long_short REPLAY','stroke_loads.parquet; C_selection_frozen.json',short)
    def demand(ax):
        rec=np.where(obs.hitter.eq('A'),1,0);s=S[np.arange(len(obs)),rec]
        ax.plot(idx,s,label='Available receiver S');ax.plot(idx,obs.B_R,label='Performed B (continuing only)',marker='.')
        ax.axvline(idx[-1],color='k',ls=':',label='Observed U; required demand NA')
        ax.set(xlabel='Observed stroke',ylabel='Equivalent m');ax.legend()
    save(5,'REPLAY + PERFORMED LOAD; terminal demand NA','stroke_loads.parquet',demand)
    save(6,'PARTLY UNIDENTIFIED','stroke_loads.parquet; failure_timing_metrics.csv',lambda ax:(demand(ax),ax.text(.02,.05,'No observed earlier deficit in this frozen replay.\nTerminal physical threshold cannot be tested.',transform=ax.transAxes)))
    c=pd.read_parquet(out/'C_static_stroke_capacity.parquet')
    save(7,'SUCCESS PERFORMED-LOAD MARGIN','C_static_stroke_capacity.parquet',lambda ax:(ax.hist(c.loc[c.interval_valid,'receiver_margin'].dropna(),bins=50),ax.set(xlabel='S - performed B [equivalent m]',ylabel='Observed continuing intervals')))
    save(8,'CONDITIONAL BFMD PROXY; not physical bounds','bfmd_terminal_demand_proxies.parquet',lambda ax:(ax.boxplot([bf.loc[bf.reach_assumed_m.eq(r),'B_acceleration_proxy_m'] for r in [0,.5,1]],tick_labels=['0','0.5','1']),ax.set(xlabel='Assumed reach [m]',ylabel='Landing-directed acceleration proxy [m]')))
    pre=pd.read_csv(out/'premature_failure_rallies.csv')
    save(9,'OBSERVED SUCCESS CONTRADICTION AUDIT','premature_failure_rallies.csv',reason=f'{len(pre)} premature deficit cases under the frozen candidate models.\nNo counterexample is fabricated.')
    for n in [10,11]:save(n,'UNIDENTIFIED','failure_timing_metrics.csv',reason='Physical terminal demand/time and verified fatigue cause are unavailable.\nExact and +/-1 or +/-2 stroke agreement are NA, not zero.')
    def variants(ax):
        q=grid.groupby('variant').validation_log_loss.min();ax.bar(q.index,q);ax.set_ylabel('Validation log loss');ax.tick_params(axis='x',rotation=15)
    save(12,'DEVELOPMENT; all best candidates equal baseline','capacity_development_grid.csv',variants)
    def surface(ax):
        q=grid[grid.variant.eq('long_short')&grid.tau.eq(120)].pivot(index='S0',columns='E0',values='validation_log_loss')
        im=ax.imshow(q.to_numpy(),aspect='auto',origin='lower');ax.set_xticks(range(len(q.columns)),[f'{x:.0f}' for x in q.columns]);ax.set_yticks(range(len(q)),[f'{x:.0f}' for x in q.index]);ax.set(xlabel='E0 [J/kg proxy]',ylabel='S0 [equivalent m]');plt.colorbar(im,ax=ax,label='Validation log loss; inf masked')
    save(13,'DEVELOPMENT GRID; no physiological confidence interval','capacity_development_grid.csv',surface)
    def lengths(ax):
        lens=f[f.split.eq('test')&f.valid].groupby(RALLY).size();ax.hist(lens,bins=30,label='Observed complete test rallies');ax.legend();ax.set(xlabel='Strokes',ylabel='Rallies')
        ax.text(.48,.65,'MC starts at the first eligible >=4th stroke.\nIts remaining length is a different estimand;\nfull-length model comparison is unavailable.',transform=ax.transAxes,fontsize=9)
    save(14,'OBSERVED; model full-rally distribution unavailable','stroke_loads.parquet; policy_mc.csv',lengths)
    def hazard(ax):
        q=pred[pred.model.eq('A')&pred.split.eq('test')].copy();q['observed_terminal']=q.event.ne(2);q['predicted_terminal']=1-q.p_C
        ag=q.groupby('stroke_no')[['observed_terminal','predicted_terminal']].mean().iloc[:30];ag.plot(ax=ax);ax.set(xlabel='Eligible stroke index',ylabel='Terminal hazard (common fit rows)')
    save(15,'TEACHER-FORCED PREDICTION; common eligible rows','predictions.parquet',hazard)
    def components(ax):
        q=f[f.interval_valid];l=q.cL_R.mean();b=19.985*q.B_R.mean();ax.bar(['M0','M3 numerator','Normalized M3'],[l,l,(l+b)/2.117928286058064],label='Distance / normalized total');ax.bar(['M0','M3 numerator','Normalized M3'],[0,b,0],bottom=[0,l,0],label='19.985 x raw B');ax.set_ylabel('Transferred cost proxy [J/kg]');ax.legend()
    save(16,'TRANSFERRED PROXIES; raw B before normalization','stroke_loads.parquet',components)
    save(17,'PERFORMED-LOAD TRANSFER','stroke_loads.parquet',lambda ax:(ax.hexbin(f.cL_R,f.B_R,gridsize=45,mincnt=1),ax.set(xlabel='Receiver distance cost [J/kg]',ylabel='Receiver B [equivalent m]')))
    times=np.linspace(0,10,200);pp=Parameters(100,10,120)
    save(18,'EXPLANATORY SCENARIO','capacity.py; tau=120',lambda ax:(ax.plot(times,[advance(100,3,0,1,t,pp)[1] for t in times]),ax.set(xlabel='Recovery interval [s]',ylabel='S after spending and recovery [equivalent m]')))
    ev=np.linspace(0,100,100)
    save(19,'EXPLANATORY SCENARIO; positive floor=.25','capacity.py',lambda ax:(ax.plot(ev,ceiling(ev,pp)),ax.set(xlabel='E proxy',ylabel='Smax proxy')))
    order=pd.read_csv(out/'equal_total_different_order.csv')
    def ordered(ax):
        for n,g in order.groupby('sequence'):ax.plot(g.step,g.S_after,marker='o',label=n)
        ax.legend();ax.set(xlabel='Step',ylabel='S after step; same multiset of loads/times')
    save(20,'EXPLANATORY SCENARIO','equal_total_different_order.csv',ordered)
    def probability(ax):
        ss=np.linspace(0,6,120);qs=[kernel(.2,.1,np.array([.2,.5]),[2,4],s) for s in ss]
        ax.plot(ss,[q[0] for q in qs],label='W');ax.plot(ss,[q[1] for q in qs],label='L');ax.plot(ss,[q[2].sum() for q in qs],label='Q total');ax.legend();ax.set(xlabel='Receiver S',ylabel='Probability')
    save(21,'EXPLANATORY KERNEL; equality feasible','capacity.py',probability)
    def policies(ax):
        q=pc[pc.depth.eq(1)&pc.environment.eq('D1_scenario')];ax.barh(q.policy,q.value);ax.set_xlabel('A win probability; common scenario environment')
    save(22,'SCENARIO ONLY','policy_cross_evaluation.csv',policies)
    def heat(ax):
        q=pc[pc.depth.eq(1)].pivot(index='environment',columns='policy',values='value');im=ax.imshow(q.to_numpy(),vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(len(q.columns)),q.columns,rotation=70,fontsize=7);ax.set_yticks(range(len(q)),q.index);plt.colorbar(im,ax=ax,label='Conditional A win probability')
    save(23,'SCENARIO ONLY','policy_cross_evaluation.csv',heat)
    def causes(ax):
        q=mc[mc.environment.eq('C_raw')].groupby('policy')[['natural_actor_win','natural_actor_loss','capacity_win_A','capacity_loss_A']].mean();q.plot.bar(stacked=True,ax=ax);ax.set_ylabel('Terminal mechanism probability (actor vs A labels differ)');ax.tick_params(axis='x',rotation=65)
    save(24,'GRID MONTE CARLO; not causal attribution','../20261202-recovery-verification/mc_verification.csv',causes)
    npz=np.load(out/'policy_grid_depth1.npz');pol=npz['C_raw_Bellman'];ns=json.loads((TOPIC/'code/configs/protocol.json').read_text())['short_grid_points'];ne=len(npz['Egrid'])//ns
    def recommendation(ax,short_axis):
        state=0;fixed=len(npz['Egrid'])-1;shots=sorted(s for s in f.loc[f.eligible & f.split.eq('train'),'shot_type_standardized'].unique() if 'service' not in s)
        ids=np.arange(ns)+(ne-1)*ns if short_axis else np.arange(ne)*ns+ns-1
        # Modeled action is shot type. No intended target is inferred.
        ax.step(np.linspace(0,1,len(ids)),pol[state,ids,fixed],where='mid');ax.set(xlabel='Own S/Smax' if short_axis else 'Own E/E0',ylabel='Supported shot type');ax.set_yticks(range(len(shots)),shots,fontsize=8);ax.text(.02,.9,'State=0; opponent full. Intended target zone is unobserved.',transform=ax.transAxes,fontsize=9)
    save(25,'SHOT-ONLY SCENARIO; target-zone recommendation UNIDENTIFIED','policy_grid_depth1.npz',lambda ax:recommendation(ax,True))
    save(26,'SHOT-ONLY SCENARIO','policy_grid_depth1.npz',lambda ax:recommendation(ax,False))
    trace=pd.read_csv(out/'computed_buildup_trace.csv')
    def buildup(ax):
        ax.plot(trace.step,trace.S_A,label='A short resource');ax.plot(trace.step,trace.S_B,label='B short resource');ax.set_xticks(trace.step,[f'{n}\n{s}' for n,s in zip(trace.step,trace.shot)],rotation=65,fontsize=7);ax.legend();ax.set_ylabel('S proxy [equivalent m]')
    save(27,'COMPUTED SCENARIO; longest of fixed 50 starts','computed_buildup_trace.csv; computed_buildup_alternatives.csv',buildup)
    full=pd.read_csv(out/'full_history_cross_e2_s3.csv')
    def greedy(ax):
        q=full[full.environment.eq('C_raw')&full.policy.isin(['C_raw','immediate_W','empirical'])];ax.bar(q.policy,q.value);ax.set_ylabel('A win probability; full history, coarse resources')
    save(28,'SCENARIO ONLY','full_history_cross_e2_s3.csv',greedy)
    sens=pd.read_csv(out/'policy_sensitivity.csv')
    save(29,'SCENARIO SENSITIVITY; not fit selection','policy_sensitivity.csv',lambda ax:(ax.barh(sens.variable+':'+sens.setting.astype(str),sens.value),ax.set_xlabel('Conditional A win probability')))
    def uncertainty(ax):
        q=bf.pivot_table(index=['match_name','game','rally_index'],columns='reach_assumed_m',values='B_acceleration_proxy_m');ax.plot(q.T,alpha=.3);ax.set(xlabel='Assumed reach [m]',ylabel='Conditional landing-directed B proxy');ax.text(.02,.9,'Not a measured confidence interval or physical minimum.',transform=ax.transAxes,fontsize=9)
    save(30,'CONDITIONAL PROXY UNCERTAINTY','bfmd_terminal_demand_proxies.parquet; policy_sensitivity.csv',uncertainty)
    ledger=pd.DataFrame(ledgers);ledger.to_csv(out/'figure_coverage.csv',index=False)
    lines=['# Figure coverage','', 'Measured labels, transferred performed loads, structural scenarios and unavailable quantities are distinguished. Figures 10/11 intentionally display missing-data explanations; they are not empirical timing estimates.','']
    for r in ledgers:lines += [f"## {r['figure']:02d}. {r['title']}",'',f"Scope: {r['scope']}. Sources: {r['sources']}.",'',f"![{r['title']}]({r['png']})",'',f"[Vector PDF]({r['pdf']})",'']
    (out/'FIGURES.md').write_text('\n'.join(lines))
    print('Exported 30 figure slots, PNG and PDF; see figure_coverage.csv')
