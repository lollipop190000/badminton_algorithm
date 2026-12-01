"""Results figures; missing empirical mechanisms stay missing, scenarios are labeled."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from natural_physics import zone_probabilities,reception_probability,required_time


def make_figures(frame,out):
    dest=out/'figures';dest.mkdir(exist_ok=True)
    ledger=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':300})
    def save(fig,num,title,kind,source):
        fig.suptitle(title,fontsize=12)
        fig.tight_layout(rect=[0,0,1,.95])
        stem=f'{num:02d}_'+''.join(x if x.isalnum() else '_' for x in title.lower()).strip('_')[:90]
        fig.savefig(dest/(stem+'.png'));fig.savefig(dest/(stem+'.pdf'));plt.close(fig)
        ledger.append(dict(number=num,title=title,status='COMPLETED',kind=kind,source=source,png='figures/'+stem+'.png',pdf='figures/'+stem+'.pdf'))
    def blocked(num,title,reason):ledger.append(dict(number=num,title=title,status='BLOCKED',kind='unidentified',source=reason,png=None,pdf=None))
    f=frame[frame.analysis_eligible].copy()
    fig,ax=plt.subplots(figsize=(9,4));ax.axis('off')
    boxes=[(.02,.62,'Observed past\npositions / workload'),(.37,.62,'L / W / C predictor\nvalidated on matches'),(.72,.62,'Natural Markov\nshot-type policy'),(.18,.1,'Fatigue / recovery\nphysiology UNIDENTIFIED'),(.64,.1,'Target / execution / failed-shot\nflight time UNIDENTIFIED')]
    for x,y,text in boxes:ax.text(x,y,text,transform=ax.transAxes,bbox=dict(boxstyle='round,pad=.7',facecolor='#dce9f0' if y>.5 else '#f5e1d4'),va='center')
    for start,end in [((.27,.62),(.36,.62)),((.64,.62),(.71,.62))]:ax.annotate('',xy=end,xytext=start,xycoords='axes fraction',arrowprops=dict(arrowstyle='->'))
    save(fig,1,'Model structure and identification limits','conceptual','MODEL_DEFINITION.md')
    pred=pd.read_parquet(out/'predictions.parquet');selected=json.loads((out/'selection_frozen.json').read_text())['selected']
    p=pred[(pred.model==selected)&(pred.split=='test')]
    fig,ax=plt.subplots(figsize=(7,4));p.groupby('shot_type_standardized')[['p_L','p_W','p_C']].mean().plot.bar(stacked=True,ax=ax,color=['#c96a52','#439f88','#557caa']);ax.set_ylim(0,1);ax.set_ylabel('Mean predicted probability');ax.set_xlabel('Shot type');ax.tick_params(axis='x',rotation=35)
    save(fig,2,'Variable continuation probability by shot','observed-data prediction','predictions.parquet')
    # Hazard from all eligible complete rallies (including first three strokes), not only n>=4.
    full=frame[frame.valid_rally];lengths=full.groupby('rally_id').size().to_numpy()
    h=[]
    for n in range(1,min(51,lengths.max()+1)):
        risk=int((lengths>=n).sum());end=int((lengths==n).sum())
        if risk:h.append(dict(stroke=n,at_risk=risk,ended=end,hazard=end/risk))
    hazard=pd.DataFrame(h);hazard.to_csv(out/'empirical_hazard.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(hazard.stroke,hazard.hazard,'o-',ms=3);ax.set(xlabel='Stroke number',ylabel='P(end at n | reaches n)',ylim=(0,.5));save(fig,3,'Observed conditional rally termination hazard','observed','empirical_hazard.csv')
    blocked(4,'Empirical execution-error distribution','No labeled intended targets and no counterfactual landings for intercepted shots; endpoint spread is not execution error')
    eps=np.array([1.,2.,4.]);fig,ax=plt.subplots(figsize=(6,4));ax.plot(eps,eps,'o-',label='variance multiplier');ax.plot(eps,np.sqrt(eps),'s-',label='SD multiplier');ax.set(xlabel='Hypothetical covariance multiplier epsilon',ylabel='Multiplier');ax.legend();save(fig,5,'SCENARIO covariance and standard deviation scaling','SCENARIO_ASSUMPTION','N(mu,epsilon Sigma), no measured fatigue mapping')
    locations={'center':(0,0),'side':(2.3,0),'rear':(0,-3.1),'corner':(2.3,-3.1)};risk=[]
    for name,mean in locations.items():
        for epsilon in eps:risk.append(dict(target=name,epsilon=epsilon,out_mass=zone_probabilities(mean,np.diag([.2**2,.3**2]),epsilon)[-1]))
    risk=pd.DataFrame(risk);risk.to_csv(out/'scenario_target_risk.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4));risk.pivot(index='target',columns='epsilon',values='out_mass').plot.bar(ax=ax);ax.set(ylabel='Potential OUT mass',xlabel='Hypothetical target');save(fig,6,'SCENARIO Gaussian potential landing risk','SCENARIO_ASSUMPTION','scenario_target_risk.csv; SD 0.2m/0.3m assumed, not fitted')
    blocked(7,'Actual reception versus counterfactual landing','No paired reception and unimpeded landing trajectory observations')
    d=np.linspace(0,6,80);times=np.linspace(.2,2,80);D,T=np.meshgrid(d,times)
    reach=reception_probability(D,T,4.,6.,.25,.1)
    fig,ax=plt.subplots(figsize=(7,4));im=ax.imshow(reach,origin='lower',aspect='auto',extent=[0,6,.2,2],vmin=0,vmax=1,cmap='viridis');fig.colorbar(im,ax=ax,label='Reception probability');ax.set(xlabel='Required displacement (m)',ylabel='Available time (s)');save(fig,8,'SCENARIO reception as a time competition','SCENARIO_ASSUMPTION','a=4m/s2,v=6m/s,sigma=0.1s assumed; reaction0.25s contextual prior only')
    fig,ax=plt.subplots(figsize=(7,4))
    for scale in [.8,1.,1.2]:ax.plot(d,required_time(d,4.*scale,6.*scale,.25),label=f'speed/acceleration multiplier {scale}')
    ax.set(xlabel='Required displacement (m)',ylabel='Arrival time (s)');ax.legend();save(fig,9,'SCENARIO lower movement capacity reduces reachable range','SCENARIO_ASSUMPTION','Explicit capacity perturbation, not an empirically fitted fatigue curve')
    g=full.groupby(['match_id','set_id','rally_id']);dt=(g.frame_num.shift(-1)-full.frame_num)/full.fps
    valid=dt.gt(0)&full.terminal.eq(0);flight=full.loc[valid,['shot_type_standardized']].copy();flight['inter_contact_seconds']=dt[valid]
    flight.groupby('shot_type_standardized').inter_contact_seconds.agg(['count','mean','median','std']).to_csv(out/'inter_contact_times.csv')
    fig,ax=plt.subplots(figsize=(9,4));shots=sorted(flight.shot_type_standardized.unique());ax.boxplot([flight.loc[flight.shot_type_standardized==s,'inter_contact_seconds'] for s in shots],tick_labels=shots,showfliers=False);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('Observed inter-contact time (s)');save(fig,10,'Successful interception times by shot type','observed conditional on continuation','inter_contact_times.csv; NOT free-flight time for failed receptions')
    # Representative choice fixed by maximum valid rally length, no outcome-based selection.
    key=full.groupby('rally_id').size().idxmax();r=full[full.rally_id==key]
    fig,ax=plt.subplots(figsize=(8,4))
    for tau in [5,20,60,120,300]:ax.plot(r.elapsed,r[f'M0_F{float(tau)}_A'],label=f'tau={tau}s')
    ax.set(xlabel='Elapsed rally time (s)',ylabel='Filtered workload (J/kg)');ax.legend(ncol=3);save(fig,11,'Observed-interval workload filters at two time scales','workload proxy','audited_features.parquet; tau values are exploratory filters, not physiology')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,mode in zip(axes,['M0','M3']):
        for player in ['A','B']:ax.plot(r.elapsed,r[f'{mode}_D_{player}'],label=player)
        ax.set(title=mode,xlabel='Elapsed time (s)',ylabel='Cumulative proxy cost (J/kg)');ax.legend()
    save(fig,12,'Both players workload in longest valid observed rally','observed-derived costs','audited_features.parquet; no physiological measurement')
    metrics=pd.read_csv(out/'metrics.csv');test=metrics[metrics.split=='test'].set_index('model')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,col in zip(axes,['log_loss','brier']):test[col].sort_values().plot.barh(ax=ax,color='#557caa');ax.set_xlabel(col)
    save(fig,13,'Reused-test predictive loss and Brier score','reused historical test','metrics.csv')
    cal=pd.read_csv(out/'calibration.csv');cal=cal[(cal.split=='test')&(cal.model==selected)]
    fig,ax=plt.subplots(figsize=(5,5));ax.plot([0,1],[0,1],'--',color='gray')
    for label,g in cal.groupby('event'):ax.plot(g.predicted,g.observed,'o-',label=label)
    ax.set(xlabel='Predicted probability',ylabel='Observed frequency',xlim=(0,1),ylim=(0,1));ax.legend();save(fig,14,'Class-wise calibration on reused test matches','reused historical test','calibration.csv')
    paired=pd.read_csv(out/'paired_match_intervals.csv');dev=paired[(paired.split=='validation')&(paired.reference=='F0')]
    fig,ax=plt.subplots(figsize=(8,5));ax.errorbar(dev.difference,np.arange(len(dev)),xerr=[dev.difference-dev.low95,dev.high95-dev.difference],fmt='o');ax.axvline(0,color='gray',ls='--');ax.set_yticks(np.arange(len(dev)),dev.model);ax.set_xlabel('Validation log-loss difference vs F0');save(fig,15,'Development ablations with match uncertainty','development selection','paired_match_intervals.csv')
    energy=pd.read_csv(out/'policy_energy.csv')
    fig,ax=plt.subplots(figsize=(9,4));energy.pivot(index='policy',columns=['cost_model','player'],values='expected_J_per_kg').plot.bar(ax=ax);ax.tick_params(axis='x',rotation=20);ax.set_ylabel('Expected continuation cost (J/kg)');save(fig,16,'M0 and M3 accounting under the same natural policies','conditional model accounting','policy_energy.csv; no identified fatigue means policies do not change with cost model')
    blocked(17,'Fatigue-dependent intended-target recommendation heatmaps','Intended-target action kernel and physiological link unidentified; shot-only policy_grid.csv provided separately')
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True);axes[0].plot(r.elapsed,r.shot_target_zone,'o-',label='Observed receiving-zone proxy');axes[0].set_ylabel('Zone (0 means invalid/terminal)');axes[0].legend()
    for player in ['A','B']:axes[1].plot(r.elapsed,r[f'M0_F20.0_{player}'],label=player)
    axes[1].legend();axes[1].set(xlabel='Elapsed time (s)',ylabel='Filtered workload J/kg');save(fig,18,'Representative observed rally state and workload','observed-derived example','Longest valid rally; no fabricated recommendations for unidentified physical state')
    fig,ax=plt.subplots(figsize=(8,4));cost=energy[energy.cost_model=='M0'].pivot(index='policy',columns='player',values='expected_J_per_kg');cost.plot.bar(ax=ax);ax.set_ylabel('Expected J/kg');ax.tick_params(axis='x',rotation=20);save(fig,19,'Own and opponent costs in natural rallies','conditional model accounting','policy_energy.csv; table is transferred cost not measured expenditure')
    summary=pd.read_csv(out/'policy_summary.csv');fig,ax=plt.subplots(figsize=(9,4));summary.pivot(index='policy',columns='environment',values='value').plot.bar(ax=ax);ax.set_ylabel('Conditional model win probability');ax.set_ylim(0,1);ax.tick_params(axis='x',rotation=20);save(fig,20,'Natural policy values across estimated environments','model comparison','policy_summary.csv; not a causal match effect')
    lab=out/'external/laboratory_recomputed_summary.csv'
    if lab.exists():
        a=pd.read_csv(lab);fig,axes=plt.subplots(1,2,figsize=(9,4))
        for ax,metric in zip(axes,['speed','accuracy']):ax.errorbar(a['time (min)'],a[metric+'_mean'],yerr=a[metric+'_std'],fmt='o-');ax.set(xlabel='Intervention minutes',ylabel=metric+' (km/h)' if metric=='speed' else 'accuracy score')
        save(fig,21,'Independent laboratory source audit - sample discrepancy','external mechanism audit only','external/laboratory_audit.json; file n25 versus article n24, no match-model validation')
    else:blocked(21,'Independent full-match transition validation','No newly independent complete W/L/Q match data; laboratory audit is not a substitute')
    dg=pd.read_csv(out/'development_grid.csv');dg=dg[dg.model.str.startswith(('F3','F4'))]
    best=dg.groupby(['model','tau_fast'],dropna=False).validation_log_loss.min().reset_index()
    fig,ax=plt.subplots(figsize=(8,4))
    for name,g in best.groupby('model'):ax.plot(g.tau_fast,g.validation_log_loss,'o-',label=name)
    ax.set(xlabel='Hypothetical workload filter time (s)',ylabel='Validation log loss');ax.legend(ncol=2);save(fig,22,'Workload time-scale sensitivity before test evaluation','development sensitivity','development_grid.csv; no physiological recovery-time identification')
    pd.DataFrame(ledger).to_csv(out/'figure_ledger.csv',index=False)
