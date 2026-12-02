"""Documents and 44 result panels generated only from saved numerical artifacts."""
import json,platform,subprocess,sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import ROOT,TOPIC,PRIOR,ENERGY,KEY,RALLY,digest,write_json
from .model import Parameters,DemandCDF

def md(f):
    f=f.copy()
    def val(x):
        if isinstance(x,(float,np.floating)):return 'NA' if np.isnan(x) else 'inf' if np.isposinf(x) else '-inf' if np.isneginf(x) else f'{x:.7g}'
        return str(x).replace('|','/')
    return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(val(v) for v in row)+' |' for row in f.itertuples(index=False,name=None))+'\n'


def grid_table(out):
    g=pd.read_csv(out/'grid_convergence.csv')
    if (out/'numerical_refinement.csv').exists():
        extra=pd.read_csv(out/'numerical_refinement.csv')
        g=pd.concat([g,extra],ignore_index=True,sort=False)
    return g


def figure_panels(out):
    f=pd.read_parquet(out/'estimated_stroke_demands.parquet');tr=pd.read_parquet(out/'resource_trajectories.parquet')
    timing=pd.read_csv(out/'failure_timing_metrics.csv');byr=pd.read_parquet(out/'failure_timing_by_rally.parquet')
    cm=pd.read_csv(out/'classification_metrics.csv');pm=pd.read_csv(out/'predictive_metrics.csv');gc=grid_table(out)
    cal=pd.read_csv(out/'calibration.csv');don=pd.read_csv(out/'donor_contexts.csv');mask=pd.read_csv(out/'masked_endpoint_metrics.csv')
    bf=pd.read_parquet(out/'bfmd_transfer_comparison.parquet');pred=pd.read_parquet(out/'predictions.parquet')
    cross=pd.read_csv(out/'policy_cross_evaluation.csv');mc=pd.read_csv(out/'continuous_grid_mc.csv');bu=pd.read_csv(out/'representative_buildup.csv')
    al=pd.read_csv(out/'buildup_action_alternatives.csv');mp=pd.read_csv(out/'resource_policy_map.csv');sens=pd.read_csv(out/'policy_sensitivity.csv')
    primary=tr[tr.model.eq('C_replace_long_short')&tr.method.eq('common')]
    testcm=cm[cm.split.eq('test')&cm.method.eq('common')];testtim=timing[timing.split.eq('test')&timing.method.eq('common')&timing.terminal_class.eq('U')]
    testby=byr[byr.model.eq('C_replace_long_short')&byr.method.eq('common')&byr.split.eq('test')&byr.terminal_class.eq('U')&byr.estimated]
    freeze=json.loads((out/'C_selection_frozen.json').read_text());p=Parameters(**freeze['choices']['long_short']['parameters'])
    d=np.load(out/'joint_demand_kernel.npz');cdf=DemandCDF(d['loads'],float(d['sigma']))
    k=np.load(out/'terminal_probability_kernel.npz');state=int(f[f.split.eq('train')&f.eligible].state.mode().iloc[0]);a=5;z=state%16;ss=np.linspace(.01,14,120)
    F=np.array([[np.interp(np.log(s),cdf.loggrid,cdf.cdf[z,a,j]) for j in range(16)] for s in ss]);W=(1-k['event'][state,a,0])*((1-F)*k['destination'][state,a]).sum(1)
    titles=[
      'Available fields by event','Failed-return estimation coverage','Table versus donor demand','Masked endpoint MAE',
      'BFMD transfer versus acceleration proxy','Successful and failed reception demand','Demand by shot type','Donor uncertainty by shot',
      'Sparse-context backoff','Receiver margin by observed event','Capacity classification comparison','Exact terminal timing agreement',
      'First deficit timing error','Terminal deficit missed','Successful returns called impossible','Exact timing versus rally length',
      'Observed rally demand and resource','Training/validation parameter search','Terminal and premature errors','Terminal probability mass by model',
      'W as receiver capacity changes','Q as receiver capacity changes','Mean W versus archived W0','Mean Q versus archived Q0',
      'Held-out log loss and Brier','Held-out W/L/C calibration','Long-resource occupancy','Short-resource occupancy',
      'Zero long-resource frequency','Uniform and nonuniform E grids','Demand thresholds and S grid','Grid value refinement',
      'Policy agreement on common starts','Runtime and peak memory','Equal-state grids versus finest','Bellman, grid MC, continuous MC',
      'Common-environment policy evaluation','Resource-dependent shot recommendations','Archived A versus new policy','Generated buildup long resources',
      'Generated buildup short resources','Generated demands and available capacity','Immediate W and Bellman action value','Frozen-policy sensitivity']
    def bar(ax,x,y):
        ax.bar(np.arange(len(y)),y);ax.set_xticks(np.arange(len(x)),[str(s).replace('C_replace_','').replace('combined_','') for s in x],rotation=35,ha='right',fontsize=7)
    def panel(n,ax):
        if n==1:
            v=pd.read_csv(out/'raw_field_availability.csv');v=v[v.event.isin(['C','U'])&v.field.isin(['landing_x','hit_x','hit_height','opponent_location_x'])];q=v.pivot(index='field',columns='event',values='fraction');q.plot.bar(ax=ax,rot=30);ax.set_ylim(0,1.05)
        elif n==2:
            u=f[f['class'].eq('U')];ex=pd.read_parquet(out/'coordinate_terminal_extension.parquet');bar(ax,['pattern','coordinate proxy','pattern unavailable'],[u.B_req.notna().sum(),ex.coordinate_B_req.notna().sum(),u.B_req.isna().sum()])
        elif n==3:
            u=f[f['class'].eq('U')];ax.scatter(u.table_B_R,u.donor_B_mean,s=5,alpha=.25);ax.set_xlabel('Table B (equivalent m)');ax.set_ylabel('Train conditional donor mean')
        elif n==4:
            q=mask[mask.split.eq('test')];bar(ax,q.method,q.mae);ax.set_ylabel('MAE versus observation-assisted proxy')
        elif n==5:
            q=bf[bf.reach_assumed_m.eq(.5)];ax.scatter(q.B_acceleration_proxy_m,q.B_frozen_transfer_unknown_shot,s=15);ax.set_xlabel('Rest-start acceleration proxy B');ax.set_ylabel('Frozen transfer B (shot assumed)')
        elif n in [6,10]:
            for cls in ['C','U']:
                v=f.loc[f['class'].eq(cls),'B_req'].dropna() if n==6 else primary.loc[primary['class'].eq(cls),'receiver_margin'].dropna()
                ax.hist(v,bins=35,density=True,alpha=.45,label=cls)
            ax.legend();ax.set_xlabel('Estimated B' if n==6 else 'S - estimated B')
        elif n==7:
            q=f[f.B_req.notna()&f.action.ge(0)];groups=[g.B_req.to_numpy() for _,g in q.groupby('shot_type_standardized')];labs=[s for s,_ in q.groupby('shot_type_standardized')];ax.boxplot(groups,tick_labels=labs,showfliers=False);ax.tick_params(axis='x',rotation=35,labelsize=7)
        elif n==8:
            q=don.groupby('shot')[['B_q10','B_mean','B_q95']].mean();x=np.arange(len(q));ax.errorbar(x,q.B_mean,yerr=[q.B_mean-q.B_q10,q.B_q95-q.B_mean],fmt='o');ax.set_xticks(x,q.index,rotation=35,ha='right',fontsize=7)
        elif n==9:
            q=f[f['class'].eq('U')].backoff.value_counts();bar(ax,q.index,q.values)
        elif n==11:bar(ax,testcm.model,testcm.balanced_accuracy);ax.axhline(.5,color='grey',ls='--');ax.set_ylim(0,1)
        elif n==12:bar(ax,testtim.model,testtim.exact);ax.set_ylim(0,1)
        elif n==13:ax.hist(testby.error.dropna(),bins=20);ax.set_xlabel('First model deficit - observed T (strokes)')
        elif n==14:bar(ax,testtim.model,testtim.terminal_missed);ax.set_ylim(0,1)
        elif n==15:bar(ax,testcm.model,1-testcm.specificity)
        elif n==16:
            q=testby.assign(length_bin=pd.cut(testby['T'],[0,5,10,20,40,1000])).groupby('length_bin',observed=True).exact.mean();bar(ax,q.index,q.values)
        elif n==17:
            gg=primary[primary.split.eq('test')&primary['class'].eq('U')].sort_values('stroke_no',ascending=False).iloc[0]
            q=primary[primary.rally_id.eq(gg.rally_id)&primary.match_id.eq(gg.match_id)&primary.set_id.eq(gg.set_id)]
            rec=np.where(q.hitter.eq('A'),q.S_B,q.S_A);B=np.where(q.hitter.eq('A'),q.B_B_req,q.B_A_req);ax.plot(q.stroke_no,rec,label='receiver S');ax.plot(q.stroke_no,B,label='estimated B');ax.legend()
        elif n==18:
            q=pd.read_csv(out/'capacity_development_grid.csv');q=q[q.validation_log_loss.map(np.isfinite)]
            ax.scatter(q.S0,q.validation_log_loss,c=pd.Categorical(q.variant).codes,s=8,alpha=.3);ax.set_xscale('log');ax.set_ylim(0,min(5,q.validation_log_loss.max()));ax.set_xlabel('S0');ax.set_ylabel('Validation NLL')
        elif n==19:
            q=primary[primary.split.eq('test')&primary['class'].isin(['C','U'])];ax.scatter(q.stroke_no,q.receiver_margin,c=q['class'].eq('U'),s=5,alpha=.15);ax.axhline(0,color='black');ax.set_xlabel('Observed stroke number');ax.set_ylabel('S-B')
        elif n==20:
            pr=pred[pred.split.eq('test')];q=pr.groupby('model')[['p_W','p_L','p_C']].mean();q.plot.bar(stacked=True,ax=ax,rot=35,fontsize=7);ax.set_ylim(0,1)
        elif n in [21,22]:
            ax.plot(ss,W if n==21 else 1-k['event'][state,a,0]-W,label='replace');ax.axhline(k['event'][state,a,1 if n==21 else 2],color='grey',ls='--',label='A');ax.set_xlabel('Receiver S');ax.legend()
        elif n in [23,24]:
            q=pred[pred.split.eq('test')&pred.model.eq('C_replace_long_short')].groupby(['state','action']).mean(numeric_only=True);x=q['A_p_W' if n==23 else 'A_p_C'];y=q['p_W' if n==23 else 'p_C'];ax.scatter(x,y,s=7,alpha=.35);ax.plot([0,1],[0,1],ls='--',color='grey');ax.set_xlabel('Archived average');ax.set_ylabel('Replacement average')
        elif n==25:
            q=pm[pm.split.eq('test')];bar(ax,q.model,q.log_loss);ax.set_ylabel('Log loss (unclipped)')
        elif n==26:
            for event in ['L','W','C']:
                q=cal[cal.split.eq('test')&cal.model.eq('C_replace_long_short')&cal.event.eq(event)];ax.plot(q.predicted,q.observed,'o-',label=event)
            ax.plot([0,1],[0,1],'--',c='grey');ax.legend()
        elif n in [27,28]:
            for split in ['train','test']:
                q=primary[primary.split.eq(split)][['e_A','e_B'] if n==27 else ['s_A','s_B']].to_numpy().ravel();ax.hist(q,bins=40,alpha=.4,density=True,label=split)
            ax.legend();ax.set_xlabel('E/E0' if n==27 else 'S/Smax(E)')
        elif n==29:
            occ=pd.read_csv(out/'resource_occupancy.csv');q=occ[occ.resource.eq('e')&occ.split.eq('test')];bar(ax,q.model,q.zero_fraction);ax.set_ylim(0,1)
        elif n==30:
            for idx,label in enumerate(['uniform_3x5','combined_3x5','combined_4x9']):
                ar=np.load(out/(label+'_policy.npz'));ax.scatter(ar['Egrid'],np.full(len(ar['Egrid']),idx),label=label)
            ax.legend(fontsize=7);ax.set_xlabel('Normalized E nodes')
        elif n==31:
            ax.hist(np.clip(d['loads'][...,3].ravel()/p.S0,0,1),bins=35,density=True);ar=np.load(out/'combined_4x9_policy.npz')
            for s in ar['Sgrid']:ax.axvline(s,color='orange',alpha=.7)
            ax.set_xlabel('B/S0; grid nodes in orange')
        elif n==32:bar(ax,gc.grid,gc.value);ax.set_ylim(gc.value.min()-.002,gc.value.max()+.002)
        elif n==33:bar(ax,gc.grid,1-gc.policy_agreement);ax.set_ylabel('Recommendation change on held-out starts')
        elif n==34:
            ax.plot(gc.states/1e6,gc.seconds,'o-',label='seconds');a2=ax.twinx();a2.plot(gc.states/1e6,gc.peak_RSS_MiB,'s--',c='orange');ax.set_xlabel('Total states (million)');ax.set_ylabel('Seconds');a2.set_ylabel('Peak RSS MiB')
        elif n==35:
            ref=pd.read_csv(out/('combined_5x11_start_values.csv' if (out/'combined_5x11_start_values.csv').exists() else 'combined_4x9_start_values.csv')).value.to_numpy();vals=[];labels=[]
            for label in ['uniform_3x5','occupancy_3x5','threshold_3x5','combined_3x5']:
                vals.append(abs(pd.read_csv(out/(label+'_start_values.csv')).value.to_numpy()-ref).mean());labels.append(label)
            bar(ax,labels,vals);ax.set_ylabel('Mean absolute value error vs finest saved grid')
        elif n==36:
            q=(pd.read_csv(out/'finest_continuous_grid_mc.csv') if (out/'finest_continuous_grid_mc.csv').exists() else mc)[['Bellman','grid_MC','continuous_MC']].mean();bar(ax,q.index,q.values);ax.set_ylim(q.min()-.01,q.max()+.01)
        elif n==37:
            q=cross.pivot_table(index='environment',columns='policy',values='win_lower');im=ax.imshow(q,aspect='auto',vmin=.4,vmax=.7);ax.set_xticks(range(len(q.columns)),q.columns,rotation=40,ha='right',fontsize=7);ax.set_yticks(range(len(q)),q.index);plt.colorbar(im,ax=ax)
        elif n==38:
            st=mp.state.iloc[0];q=mp[mp.state.eq(st)].pivot(index='own_s',columns='opponent_s',values='shot');labs=sorted(mp.shot.unique());ax.imshow(q.map(lambda s:labs.index(s)).to_numpy(),aspect='auto');ax.set_xticks(range(len(q.columns)),q.columns);ax.set_yticks(range(len(q)),q.index)
            for x in range(q.shape[0]):
                for y in range(q.shape[1]):ax.text(y,x,q.iloc[x,y],ha='center',va='center',fontsize=6,color='white')
            ax.set_xlabel('Opponent S/S0');ax.set_ylabel('Own S/S0')
        elif n==39:
            q=mp.assign(different=mp.shot.ne(mp.A_shot)).groupby('opponent_s').different.mean();bar(ax,q.index,q.values);ax.set_ylabel('Fraction differing from A')
        elif n in [40,41]:
            for player in ['A','B']:ax.plot(bu.stroke,bu[('E_' if n==40 else 'S_')+player],marker='o',label=player)
            ax.legend();ax.set_xlabel('Generated stroke')
        elif n==42:
            ax.plot(bu.stroke,bu.B_R,'o-',label='sampled B_R');ax.plot(bu.stroke,np.where(bu.hitter.eq('A'),bu.S_B,bu.S_A),'s-',label='available S_R');ax.legend()
        elif n==43:
            q=al[al.hitter.eq('A')];ax.scatter(q.immediate_W,q.Bellman_A,c=q.chosen,s=15);ax.set_xlabel('Immediate W');ax.set_ylabel('Fixed-A Bellman value')
        elif n==44:
            q=sens.groupby('setting').win_lower.mean();bar(ax,q.index,q.values);ax.set_ylim(q.min()-.01,q.max()+.01)
    figs=out/'figures';figs.mkdir(exist_ok=True);coverage=[]
    for group in range(11):
        fig,axes=plt.subplots(2,2,figsize=(14,9));fig.suptitle(f'Study 17 computed results: panels {4*group+1}-{4*group+4}',fontsize=14)
        for local,ax in enumerate(axes.ravel()):
            n=4*group+local+1;panel(n,ax);ax.set_title(f'{n}. {titles[n-1]}',fontsize=10);ax.grid(alpha=.15)
            coverage.append(dict(required_panel=n,title=titles[n-1],figure=f'figures/figure_{group+1:02d}.png',panel=local+1,status='COMPUTED_PROXY_OR_NUMERICAL_RESULT'))
        fig.tight_layout();fig.savefig(figs/f'figure_{group+1:02d}.png',dpi=140);fig.savefig(figs/f'figure_{group+1:02d}.pdf');plt.close(fig)
    pd.DataFrame(coverage).to_csv(out/'figure_coverage.csv',index=False)

def run(out):
    pm=pd.read_csv(out/'predictive_metrics.csv');cm=pd.read_csv(out/'classification_metrics.csv');tim=pd.read_csv(out/'failure_timing_metrics.csv');gc=grid_table(out)
    freeze=json.loads((out/'C_selection_frozen.json').read_text());p=freeze['choices']['long_short']['parameters'];audit=json.loads((out/'stage0_audit.json').read_text())
    f=pd.read_parquet(out/'estimated_stroke_demands.parquet');cross=pd.read_csv(out/'policy_cross_evaluation.csv');mc=pd.read_csv(out/'continuous_grid_mc.csv');sens=pd.read_csv(out/'sensitivity.csv')
    test=pm[pm.split.eq('test')];c=cm[cm.split.eq('test')&cm.method.eq('common')];t=tim[tim.split.eq('test')&tim.method.eq('common')&tim.terminal_class.eq('U')]
    one=t[t.model.eq('C_replace_long_short')].iloc[0];cc=c[c.model.eq('C_replace_long_short')].iloc[0]
    dynamic=test[test.model.eq('C_replace_long_short')].iloc[0];aval=test[test.model.eq('A')].iloc[0]
    failure=f[f['class'].eq('U')];missing=failure[failure.B_req.isna()];missing.groupby(['shot_type_standardized','exclusion_reason'],dropna=False).size().rename('n').reset_index().to_csv(out/'unavailable_failure_reasons.csv',index=False)
    dist=[]
    for (split,cls),g in f[f['class'].isin(['C','U'])].groupby(['split','class']):
        a=g.B_req.dropna();dist.append(dict(split=split,event=cls,n=len(a),mean=a.mean(),median=a.median(),q90=a.quantile(.9),q95=a.quantile(.95),max=a.max()))
    pd.DataFrame(dist).to_csv(out/'demand_distribution_summary.csv',index=False)
    # Model-based replay breakdowns retain all player/shot/length denominators.
    by=pd.read_parquet(out/'failure_timing_by_rally.parquet');sub=by[by.terminal_class.eq('U')]
    for field in ['shot','player','T']:
        q=sub.groupby(['model','method','split',field]).agg(n=('T','size'),estimated=('estimated','sum'),exact_n=('exact','sum'),early_n=('early','sum'),missed_n=('missed','sum')).reset_index();q['exact_rate']=q.exact_n/q.estimated.replace(0,np.nan);q.to_csv(out/f'timing_by_{field}.csv',index=False)
    # B-only and distance-only ranking controls against the same proxy label.
    from sklearn.metrics import roc_auc_score
    basecontrols=[]
    for split in ['train','validation','test']:
        q=f[f.split.eq(split)&f.valid&f['class'].isin(['C','U'])&f.B_req.notna()]
        for name,col in [('B_only','B_req'),('distance_only','L_req')]:
            a=q[q[col].notna()];basecontrols.append(dict(split=split,control=name,n=len(a),roc_auc=roc_auc_score(a['class'].eq('U'),a[col])))
    pd.DataFrame(basecontrols).to_csv(out/'ranking_controls.csv',index=False)
    occ=pd.read_csv(out/'resource_occupancy.csv');oo=occ[occ.model.eq('C_replace_long_short')&occ.split.eq('test')]
    fit=pd.read_csv(out/'capacity_development_grid.csv');near=fit[fit.variant.eq('long_short')&fit.validation_log_loss.le(freeze['choices']['long_short']['validation_log_loss']+.001)]
    crossmean=cross.pivot_table(index='environment',columns='policy',values='win_lower');fitchoices=pd.DataFrame([dict(c['parameters'],variant=v,validation_log_loss=c['validation_log_loss']) for v,c in freeze['choices'].items()])
    req='등가 길이 m의 운동학적 대리 요구량이며 최소 공중 요격이나 생리적 피로 원인의 직접 측정이 아닙니다.'
    common='기존 연구01~16 및 M0/M3 전체표를 변경하지 않았습니다. PR #29 게시 commit에 의존하며 main에 직접 병합하지 않습니다.'
    model=r'''# 모형 정의

현재 이력 i=(z1,z2,z3)는 이전 세 타구의 도착 구획을 시간 순으로 담습니다.
현재 타구의 도착 구획 j가 다음 수신 구획입니다. 이후 i'=((16i)+j-1) mod4096.
보관 비용표 parity r=1은 A 타구, 새 코드 role=0은 A 타구이므로 r=1-role입니다.
가치는 항상 고정 선수 A의 승리 확률입니다. A는 지원 구종의 가치 최대화, B는 학습 경험 정책을 따릅니다.

\[B=2.117928286058064\,C_{M3,move}/19.985-L.\]
M3-M0를 B로 사용하지 않습니다. 성공·실패 모두 같은 표를 조회하며 원 관측 B_A/B_B를 보존합니다.
실패 착지 구획은 공중 수신 구획의 공간 대리값입니다. 표를 못 쓰는 문맥은 학습 성공 donor를 사용합니다.

\[L=L_0,\quad W=(1-L_0)\sum_j p_jP(B>S_R),\quad Q_j=(1-L_0)p_jP(B\le S_R).\]
W0를 독립 종료항으로 더하지 않습니다. S=B에서 성공. S를 크게 하면 W→0이며 A로 복원되지 않습니다.
p_j는 학습 유효 C+U 타구 도착 분포의 global→z3→z2,z3→전체이력 수축 추정입니다.
평균 유지 lognormal B_R 불확실성 sigma는 학습 masked-endpoint 잔차에서만 추정했습니다.
각 잠재 B에서 종료는 B>S라는 결정론적 조건입니다. 이는 logistic 임계 조건이 아닙니다.

\[E'=\max(0,E-c_{shot}-19.985L),\quad S_{max}=S_0[f+(1-f)E/E_0],\]
\[S_{spent}=\min(S_{max}(E'),\max(0,S-B)),\quad S'=S_{max}(E')-(S_{max}(E')-S_{spent})e^{-\Delta t/\tau}.\]
현재 수신 가능 여부를 회복보다 먼저 검사합니다. 현 타구자의 스윙 비용은 한 번만 차감합니다.
E=0 자체의 패배는 없습니다. 타구자 준비 이동의 부족은 clipping 근사이며 해당 타구의 추가 실책이 아닙니다.
f=0.25는 가정이고 f=0도 민감도로 비교합니다. 최초 세 타구 비용도 지불합니다.
예측 목적의 재생은 첫 부족 뒤에도 관측 패턴을 따라가는 모순 진단이며 성공한 모의 랠리가 아닙니다.
미래 시뮬레이션은 첫 실책 또는 수신 부족에서 종료합니다. D와 beta 피팅은 없습니다.
'''
    docs={
      'MODEL_DEFINITION.md':model,
      'BASELINE_COMPARISON.md':'# A와 대체 C 비교\n\n'+md(test)+'\n공통 7,143개 역사적 시험 타구입니다. 더 낮은 Log loss/Brier가 좋습니다. 새 C가 A보다 나쁩니다. 확률 차이와 예측 향상은 구별합니다.\n\n'+md(pd.read_csv(out/'paired_match_intervals.csv')),
      'TERMINAL_DEMAND_ESTIMATION.md':'# 실패 수신 요구량\n\n'+f'U {len(failure)}건 중 {failure.B_req.notna().sum()}건({failure.B_req.notna().mean():.3%})에 추정량을 부여했습니다. 실패를 S보다 크게 만드는 사후 조정은 없습니다.\n\n'+req+'\n\n표 키는 i,j,r,s,player,next_zone입니다. r=1-A hitter를 반드시 변환합니다. 원 B_A/B_B terminal NA는 그대로입니다.\n\n'+md(pd.read_csv(out/'unavailable_failure_reasons.csv'))+'\n\n'+md(pd.read_csv(out/'masked_endpoint_metrics.csv'))+'\nBFMD 원본 추가 다운로드는 자동 승인 검토에서 출처·권한 미확인으로 거절됐습니다. 게시된 27후보·81개 reach proxy를 사용했습니다. 실패 주석에 구종/전체 이력이 없어 완전한 패턴별 BFMD 정답 비교는 수행하지 못했고, defensive_shot 가정 G와 가속도 proxy 비교를 별도 파일에 보존했습니다. 이 한계는 ShuttleSet 종료 재생을 차단하지 않습니다.\n',
      'DEMAND_DISTRIBUTION.md':'# 요구량과 공동 분포\n\n'+md(pd.DataFrame(dist))+'\n성공과 실패에 같은 패턴 비용을 사용했습니다. 실패 요구량이 성공보다 낮은 방향의 차이가 있어 용량 부족 가설과 맞지 않습니다.\n\n학습 C+U 표 조회값으로 공동 행을 만들고 B_R 순위로 11개 donor를 보존했습니다. 원 3 donor/성공 전용/좌표/꼬리1.25배를 대조합니다. 부하·시간을 독립 추출하지 않습니다. 연속 B_R marginal은 학습 잔차 lognormal 혼합이며, 다른 부하는 동일 누적순위의 공동 donor로 결합합니다. 이 순위 결합은 완전한 관측 공동분포 복원이 아니고 별도 근사입니다.\n\n'+md(sens[sens.analysis.eq('joint_distribution')]),
      'FITTING_METHOD.md':'# 피팅 절차\n\n'+f"{len(fit)}개 후보, 사전설정에 따른 S0 학습 NLL 최소화 후 E0/tau 및 용량군을 검증 NLL로 선택했습니다. 시험은 동결 후 평가했습니다. 성공 오판 제약만으로 큰 용량을 고르지 않았습니다. 선택: {freeze['selected_variant']}.\n\n"+'우도는 L/W/C와 다음구획 보조 우도입니다. 0확률 수를 기록하고 NLL을 inf로 유지합니다. clipping으로 0확률을 숨기지 않습니다. 경험 donor만의 확률과 학습 추정오차를 적분한 확률을 구별합니다. 경기500회 bootstrap은 역사적 시험의 표본 불확실성으로 인과 추정이 아닙니다.\n',
      'FITTING_RESULTS.md':'# 동결 파라미터와 결과\n\n'+md(fitchoices)+'\n\n'+md(test)+'\n회복 없는 모형은 S0 탐색 상한192에서 선택됐고 검증 NLL이 inf입니다. 범위 경계와 0확률 문제를 성공으로 처리하지 않습니다. 생리 파라미터 식별이 아니라 대리모형 피팅입니다. long_short near-optimal validation≤best+.001 범위:\n\n'+md(near[['E0','S0','tau']].agg(['min','max']).reset_index(names='bound')),
      'FAILURE_TIMING_VALIDATION.md':'# 실제 패턴을 이용한 종료 시점 재생\n\n'+md(t)+'\n\n'+md(c)+'\n분모는 U 후보 수와 요구량 추정 가능한 U 랠리 수를 따로 표시합니다. exact는 최초 부족=T, one_early는 최초 부족=T-1, two_within_early는 T-2≤최초 부족≤T입니다. missed는 관측 T까지 최초 부족 없음, terminal_missed는 T에서 B≤S인 경우로 조기 부족 후 회복된 사례도 포함합니다. L 랠리는 마지막을 설명하지 않고 그 전의 잘못된 조기 부족을 별도로 집계합니다.\n\n미래 타구를 예측한 결과가 아니라 관측 구종·도착 구획을 이용한 사후 모형 재현입니다. 관측 T 이후 타구를 만들지 않았습니다. 첫 실패 뒤의 자원 기록은 teacher-forced 모순 진단입니다.\n',
      'NONUNIFORM_GRID_METHOD.md':r'''# 비균일 자원 격자

e=E/E0, s=S/Smax(E). f=0이고 Smax=0이면 s=0으로 정의합니다.
양 선수 4차원 tensor 선형 보간은 searchsorted 구간 탐색과 실제 구간 길이의 가중치를 사용합니다.
경계는 [0,1]로 제한하고 가중치는 비음수·합1입니다. 구종 번호는 보간하지 않습니다.
E는 학습 연속 재생 분위수와 0/1 경계, S는 학습 방문과 B/S0 임계 분포의 결합입니다.
occupancy/threshold/combined 및 균일 같은 상태 수를 비교합니다. 낮은 E 도메인은 삭제하지 않았습니다.
수신 실패 질량은 lognormal 혼합 CDF로 적분합니다. 성공 조건부 u=(d+.5)/D * F(S)의
분위수로 성공 후 자원 전이를 적분하므로 단기 임계 불연속 때문에 W 질량이 donor 해상도에 맞춰 바뀌지 않습니다.
그 밖의 부하·시간은 동일 u의 공동 순위 donor입니다. 고차원 전이행렬은 만들지 않습니다.
다음 이력은 z2,z3에만 의존하므로 z1의16개 이력에서 동일한 자원 보간을 재사용합니다.
모든 주 계산은4096이력·양측4자원입니다. 잔차1e-8과 초기 가치 변화.001 기준을 결과 전 동결했습니다.
''',
      'GRID_CONVERGENCE.md':'# 실제 격자 결과\n\n'+md(gc)+'\n\n'+md(mc)+'\n같은 격자 MC와 Bellman 일치는 구현 검사이며, 연속 체력 MC 차이가 격자 근사오차입니다. 평균 가치 변화만으로 전체 방문 영역의 오차가 작다고 주장하지 않습니다.\n',
      'STRATEGY_ANALYSIS.md':'# 전략과 빌드업\n\n'+md(crossmean.reset_index())+'\n공통 시작830개에서 뽑은 동일 시작/난수로 7정책×3환경×2seed를 비교했습니다. 표는 연속 자원 모의 승률입니다. 양측 최적화 minimax가 아니며 고정 A만 제어합니다.\n\n실제 계산 정책에서100개 랠리를 생성하고 용량 종료 사례 중 가장 긴 사례를 선택했습니다. generated_policy_traces.parquet는 모든100개, representative_buildup.csv는 선택 사례, buildup_action_alternatives.csv는 대안 전체입니다. 경로 선택 편향이 있어 전형적 실제 경기라고 부르지 않습니다.\n\n후보 가치가 즉각 W와 달라질 수 있으나 타구자 준비 이동 clipping과 성공 기반 전달계수의 양의 dt 탄성 때문에 회복 시간을 줄인다는 생리 인과 의도는 확정하지 못합니다. 고정 총비용의 순서 효과와 회복 효과는 모형 가정입니다. 예측 성능이 A보다 나쁘므로 실전 우월 전략을 추천하지 않습니다.\n',
      'SENSITIVITY_ANALYSIS.md':'# 민감도\n\n'+md(sens[sens.analysis.ne('joint_next_zone')])+'\n\n'+md(pd.read_csv(out/'policy_sensitivity.csv'))+'\n좌표는 receiver-centred landing과 fixed-A player 좌표를 변환한 거리이고 reach0/.5/1m를 별도 저장했습니다. 이동시간은 학습 구종/구획 donor 평균이며 실제 실패 비행시간이 아닙니다. tail1.25와 B0.75/1.25는 명시적 가정이며 통계적 신뢰구간이 아닙니다.\n',
      'VALIDATION_PROTOCOL.md':'# 동결 검증 기준\n\n사전 파일 code/configs/capacity_terminal.json을 첫 계산 전 commit했습니다. train/validation/test 경기 분할은 기존 연구와 같습니다. 시험은 여러 과거 연구에서 사용됐으며 신규 독립 시험이 아닙니다.\n\n확률합1, S=B 성공, W0 독립항 제거, 현재 수신 이전 회복 금지, E=0 강제 패배 금지, 최초 세타구 비용, 고정 A 관점,4차원 보간 선형함수 복원, 0확률 공개, Bellman 잔차≤1e-8, 격자 평균가치 변화≤.001, 독립 및 공통 난수 MC4SE 검사를 사용합니다. 검열은 승패에 강제로 배분하지 않습니다.\n\n새 C가 A보다 나쁘거나 종료 재현이 실패해도 수치를 공개합니다. 대리 요구량을 이용한 검증을 수행한 것과 수신 실패의 생리적 원인을 입증한 것은 다릅니다.\n',
      'DATA_LIMITATIONS.md':'# 해석과 접근 범위\n\n'+req+'\n\n'+common+'\n\n1. 기존 비용표는 성공 수행량에서 학습한 수축 전달값이고 착지 구획은 공중 수신의 공간 대리입니다.\n2. 실패 타구의 dt는 학습 donor 추정입니다. 관측된 착지 시간으로 가장하지 않습니다.\n3. 원 M3는 B 전체를 회귀하므로 개별 X 성분을 ShuttleSet에서 따로 복원하지 않았습니다.\n4. BFMD12경기는 이미 비용 전달 개발에 사용됐으며 독립 새 검증이 아닙니다. 추가 원본 Drive 접근은 자동 승인 검토에서 차단돼 게시 자료만 썼습니다.\n5. 과거 시험 재사용, 초기 상태 동일, 준비이동 clipping, 순위 결합, lognormal 오차 및 격자 적분이 결과에 영향을 줍니다.\n6. 작은 Bellman 잔차는 연속 상태 오차나 실제 경기 타당성을 보증하지 않습니다.\n7. 회복 없는 모형의 탐색 경계 및 비유한 우도도 남겼습니다.\n',
    }
    
    docs['TERMINAL_DEMAND_ESTIMATION.md']+='\n## 원본 필드와 좌표 기반 확장\n\n'+md(pd.read_csv(out/'raw_field_availability.csv').query("event == 'U'"))+'\n원본238개 CSV를 프레임 번호까지63410타구 전부와 일치시켰습니다. hit_height는 원본 필드의 존재를 뜻하며 실제3D 높이를 새로 측정한 것이 아닙니다.\n'
    docs['TERMINAL_DEMAND_ESTIMATION.md']+='\n패턴 표 추정1768건 이외의57건은 도착 구획이 유효하지 않은53건과 미지원 서비스4건입니다. 착지 좌표 자체는1825건 전부에 있습니다. 좌표+학습 구종 시간의 별도 proxy는1825건 전부에 부여했으며 서비스 외삽과 구획 계약 이탈을 표시하고 주 피팅에는 섞지 않았습니다.\n'
    docs['BASELINE_COMPARISON.md']+='\nC_additive는 연구16의 확률식을 같은 새 자원/요구량 분포에 적용한 구조 대조군입니다. 동결된 PR29의 실증 선택 C_static은 A와 같은 예측이며, 이를 새 파라미터의 C_additive 수치와 혼동하지 않습니다.\n'
    docs['SENSITIVITY_ANALYSIS.md']+='\n'+md(pd.read_csv(out/'ambiguous_label_sensitivity.csv'))+'\n'+md(pd.read_csv(out/'equal_total_different_order.csv'))
    if (out/'accuracy_vs_finest.csv').exists():
        docs['GRID_CONVERGENCE.md']+='\n## 5×11 및 donor 정밀화\n\n'+md(pd.read_csv(out/'numerical_refinement.csv'))+'\n'+md(pd.read_csv(out/'accuracy_vs_finest.csv'))
    if (out/'finest_continuous_grid_mc.csv').exists():
        fm=pd.read_csv(out/'finest_continuous_grid_mc.csv')
        docs['GRID_CONVERGENCE.md']+='\n'+md(fm)+'\n연속 상태 MC의 표준오차와 격자 편향은 별개입니다. 0.001 이내의 연속 가치 정확도를 이 표만으로 확인했다고 주장하지 않습니다.\n'
    if (out/'visited_state_convergence.csv').exists():
        vs=pd.read_csv(out/'visited_state_convergence.csv')
        active=vs.role.eq(0)&vs.material_gap.gt(.001)
        judgement=dict(mean_abs_visited_difference=float(vs.absolute_difference.mean()),material_action_agreement=float(vs.loc[active,'action_finest'].eq(vs.loc[active,'action_4x9']).mean()),visited_strokes=len(vs),continuous_0_001_accuracy='not_confirmed')
        write_json(out/'numerical_accuracy_judgement.json',judgement)
        docs['GRID_CONVERGENCE.md']+='\n'+md(pd.DataFrame([judgement]))
    bu=pd.read_csv(out/'representative_buildup.csv')
    docs['STRATEGY_ANALYSIS.md']+='\n## 계산된 대표 경로 일부\n\n'+md(pd.concat([bu.head(6),bu.tail(3)])[['stroke','hitter','shot','S_A','S_B','B_R','receiver_failure']])+'\n선택 경로의 전체 타구와 후보 가치는 run CSV를 확인합니다. 교차 평가는4×9 정책, 추가 수치 검증은5×11로 구분합니다.\n'
    docs['DATA_LIMITATIONS.md']+='\nWork 실행 환경 중단 후 원 run은 failed checkpoint로 보존하고 새 run에서 누락 파일만 복구했습니다. 416후보 CSV와 동결 파라미터, 완전한3×5 배열을 재사용했습니다. 원5×11은 마지막106회까지만 확인돼 완료로 간주하지 않았습니다.\n'
    for name,text in docs.items():(TOPIC/name).write_text(text,encoding='utf-8')

    answers=[
      f'실패 U에서 패턴/구종/착지 구획/현재 양측 위치를 점검했습니다. 실제 다음 타구 위치·시간은 없습니다. data_availability.csv 참조.',
      f'{len(failure)}중 {failure.B_req.notna().sum()}건({failure.B_req.notna().mean():.3%}) 추정. valid 제외는 별도 분모입니다.',
      'i/j/r/s/player 키로 M3 이동항을 조회해 B=den*M3_move/19.985-L. 잘못된 M3-M0를 쓰지 않았습니다.',
      '성공·실패 공통 frozen table + 학습 donor fallback. 관측 보조 성공 비용 재생도 별도 비교했습니다.',
      'masked_endpoint_metrics.csv의 학습/검증/시험 MAE·RMSE·bias. 실제 최소 요구량 오차가 아닌 관측 보조 proxy와의 차이입니다.',
      'BFMD27후보·81proxy에서 G와 일정가속 proxy를 수치 비교했습니다. 보존 데이터의 구종/전체이력 부재와 추가 원본 접근 차단 때문에 정확한 패턴별 일치는 미확정입니다.',
      'demand_distribution_summary.csv: 실패의 B가 오히려 낮은 경향으로, 비용표를 그대로 쓰는 부족 가설의 문제를 확인했습니다.',
      f'주 동결 common 시험에서 성공의 {cc.specificity:.3%}가 B≤S.',
      f'추정 가능한 시험 실패 {int(cc.tp+cc.fn)}건 중 {cc.sensitivity:.3%}가 B>S.',
      f'시험 U {int(one.n)}중 추정 가능 {int(one.estimated)}. 최초 부족 정확 일치 {one.exact:.3%}.',
      f'시험 U 조기 부족(전체 U 분모) {one.early:.3%}; 추정 가능 U의 관측 구간 내 미검출 {one.missed:.3%}; T에서 부족 미검출 {one.terminal_missed:.3%}.',
      '일정/소모/소모회복 모두 분류와 타이밍을 계산했습니다. 회복 동적 모형이 전체 예측을 개선했다고 채택할 결과는 아닙니다.',
      '검증에서 recovery가 no_recovery보다 좋으나 static 대비 이득은 작고, 시험에서는 static보다 나쁩니다. 생리 회복 기전 지지로 해석하지 않습니다.',
      'E0 큰 경계 선택, E=0 빈도0, long_short와 recovery 시험 차이 작음. 장기 연결의 필요성은 지지되지 않습니다.',
      '유한 proxy 최적점은 구했으나 E0 탐색 경계, tau 매우 짧은 선택, near-optimal 범위 때문에 생리 식별 개선으로 주장하지 않습니다.',
      '예. 새 C의 W에 W0 독립항이 없습니다. A와 C_additive는 대조군입니다.',
      'baseline_compatibility.csv의 평균 및 MAE를 계산했습니다. 동일 평균 재현을 강제하지 않았고 예측 손실은 A보다 큽니다.',
      '예. 낮은 S에서 W가 커지고 충분한 S에서는0에 접근하므로 W0 위·아래가 모두 가능합니다.',
      f'아니요. 공통 시험 NLL A={aval.log_loss:.7f}, 새 장단기 C={dynamic.log_loss:.7f}.',
      'S0를 키우면 W→0이므로 A와 같아지는 퇴화는 제거됐지만, 대신 실제 U에 극히 낮은 확률을 줄 수 있어 큰 S0가 우도로 불리해집니다.',
      'resource_occupancy.csv: 주 모형 시험의 E=0 관측분율0.',
      '학습/시험 E와 S 분위수 및 공동 궤적을 저장했습니다. 시험 E 분위수는 높은 영역에 집중됩니다.',
      '학습 E 방문 분위수+0/1, 학습 S 방문과 B/S0 임계 분포의 결합. 수치 기준은 사전 동결.',
      '같은3×5 상태 수에서 uniform/occupancy/threshold/combined를 가장 조밀한5×11 기준과 비교했습니다. 연속 MC의 오차를 별도로 제시하며 비균일이라는 이유만으로 우수 판정을 하지 않습니다.',
      'grid_convergence.csv에서 잔차와 초기값/정책 변화를 분리했습니다. 수치 기준 충족 여부는 GRID_CONVERGENCE.md의 실제 값으로 판단합니다.',
      'continuous_grid_mc.csv와 finest_continuous_grid_mc.csv에4×9/5×11의 격자 MC와 연속 체력 MC를 별도로 기록했습니다. 4SE 검사와 격자 편향을 구별합니다.',
      'resource_policy_map.csv와 7정책×3환경 교차표. A는 자원 독립이고 새 C는 자원 상태에 따라 구종이 바뀝니다.',
      '실제 계산 정책에서100개 랠리를 생성해 용량 종료 빌드업 사례를 추출했습니다. 생리적 인과 목적을 확정한 실제 경기 사례는 아닙니다.',
      '준비 이동·시간·미래 수신을 통한 모형상 보존/회복 동기가 있으며 대안 행동 가치를 저장했습니다. 실증 우월성은 확인하지 못했습니다.',
      'paired_policy_mc.csv에서 새 C와 immediate_W 차이를 같은 환경·공통 난수로 비교했습니다.',
      '요구량 추정,분포,꼬리,회복 제거,f0,E0,tau,B배율,초기S를 비교했습니다. 단일 대표값만으로 강건성을 주장하지 않습니다.',
      'MC 표준오차·격자 차이·donor 근사를 정책 차이와 함께 제시합니다. 작은 차이를 의미 있는 실전 개선으로 채택하지 않습니다.',
      '실증: 요구량 적용 범위와 낮은 예측/종료 재현 성능. 모형 조건부: Bellman/MC 및 빌드업. 실제 피로 원인·실전 승률 향상은 검증되지 않았습니다.'
    ]
    (TOPIC/'FINAL_ANSWERS.md').write_text('# 필수33질문 답변\n\n'+md(pd.DataFrame({'번호':range(1,34),'답변':answers})),encoding='utf-8')
    registry=[]
    for name,value in p.items():registry.append(dict(parameter=name,value=value,unit='J/kg proxy' if name=='E0' else 'equivalent m' if name=='S0' else 's' if name=='tau' else 'dimensionless',classification='validation_selected_proxy' if name in ['E0','S0','tau'] else 'structural_assumption',physiologically_identified=False))
    registry.extend([dict(parameter='kL',value=19.985,unit='J/kg/m',classification='frozen prior benchmark',physiologically_identified=False),dict(parameter='M3_denominator',value=2.117928286058064,unit='1',classification='frozen normalization',physiologically_identified=False),dict(parameter='log_B_uncertainty_sigma',value=audit['sigma'],unit='log m',classification='train masked-endpoint residual',physiologically_identified=False)])
    pd.DataFrame(registry).to_csv(TOPIC/'PARAMETER_REGISTRY.csv',index=False)
    figure_panels(out)
    summary=f'''# 연구17: 요구량에 기반한 종료와 비균일 자원 격자

## 1. 원인 / 하는 이유 / 개요

기존 W0 추가 종료를 제거하고 성공·실패 공통 비용으로 용량 가설을 검증했습니다.
실패 {len(failure)}건 중 {failure.B_req.notna().sum()}건을 추정했지만, 새 C의 예측 손실은 기존 A보다 컸고, 실제 종료 시점 재현율도 낮았습니다.
이 결과를 숨기지 않고 정책의 모형 조건부 수치 결과와 구별합니다. {req}

## 2. 과정

의존: 연구11 frozen 비용표/전달모형, 연구15 자연 kernel, 연구16 PR #29 commit b92d041a0809e6608c83b6a4ba76036d32759604.
{common}
새 연구는 [원 지시](REQUEST.md)의 Stage 순서를 따릅니다. [모형](MODEL_DEFINITION.md), [실패 요구량](TERMINAL_DEMAND_ESTIMATION.md), [피팅](FITTING_METHOD.md), [격자](NONUNIFORM_GRID_METHOD.md).

재현: `python run.py capacity-terminal --run-id NEW_UNIQUE_RUN_ID --stage all`.
기존 결과 검사: `python run.py capacity-terminal --run-id {out.name} --stage verify`.
준비 실행기가 각 code 원본을 조립하며 결과는 해당 topic의 고유 run에 저장합니다.

## 3. 결과

{md(test)}

주 동결 common 재생: 시험 U {int(one.n)}개, 추정 가능 {int(one.estimated)}개, 정확 종료 일치 {one.exact:.3%}, 성공 오판 {1-cc.specificity:.3%}.
실패를 체력 부족으로 만드는 사후 조정은 없었습니다. 실패 B가 성공 B보다 낮은 경향이 있어 사용한 요구량 proxy가 실패 원인을 설명하지 못했습니다.

{md(gc)}

{md(mc)}

[실행 결과](results/runs/{out.name}/RUN.json), [실제 종료 검증](FAILURE_TIMING_VALIDATION.md), [예측 비교](BASELINE_COMPARISON.md),
[격자 수렴](GRID_CONVERGENCE.md), [전략](STRATEGY_ANALYSIS.md), [민감도](SENSITIVITY_ANALYSIS.md),
[33질문](FINAL_ANSWERS.md), [제한](DATA_LIMITATIONS.md), [재개](RESUME.md).
44필수 결과 항목은 [그림 목록](results/runs/{out.name}/figure_coverage.csv)과11개 PNG/PDF의44패널로 제공합니다.
전체 가치·정책·행동 가치는 이력 구간별 npz로 보존하며 대표 표본만으로 대체하지 않았습니다.
'''
    
    summary+='\n원본 실패 타구의 착지 좌표는1825건 전부 존재하며, 좌표 기반 별도 proxy도1825건에 계산했습니다. 주 패턴 추정은1768건입니다. 5×11 자원 격자24780800상태와 donor1/3/5/9 수치 비교를 추가했지만 연속 가치의0.001 정확도는 별도 미확인으로 남겼습니다.\n'
    summary+='\nWork 환경 중단의 원 checkpoint는 results/runs/20261202-replace-v1/RUN.json에 보존했습니다. 복구는 새 run ID이며 416후보 탐색을 반복하지 않았습니다. GitHub Actions에서 누락된 큰 배열/궤적만 재구성했습니다.\n'
    if (out/'recovery_metric_audit.json').exists():
        summary+='\n복구 과정에서 과거 관측 보조 재생의 공유 이동시간 입력 변경을 정확히 재현했습니다. 416후보와 선택 파라미터는 유지했고, 회복 모형 및 C_additive의 수정 common 재생 지표를 원 지표와 구분합니다. 주 long_short 지표와 정책 연산자는 변하지 않았습니다. [복구 감사](results/runs/'+out.name+'/recovery_metric_audit.json), [전체 비교](results/runs/'+out.name+'/recovered_metrics_comparison.csv), [복구 경위](RECOVERY_EXECUTION.md).\n'
    (TOPIC/'REPORT.md').write_text(summary,encoding='utf-8')

    (TOPIC/'RESUME.md').write_text(f'''# 재개 및 결과 검사

브랜치 research/17-capacity-based-terminal. PR #29 기반, main 직접 병합 금지.
run={out.name}. 완료된 demand/fit/grids/analysis 결과를 재계산하지 마세요.
`python run.py capacity-terminal --run-id {out.name} --stage verify`.
대체 W0 모형과 실패 요구량 추정은 구현·실행했습니다. 실패 종료 설명력은 낮으며 결과를 성공으로 바꾸지 마세요.
최종 게시 상태는 publication.json 및 PR 실제 HEAD/검사를 읽으세요.
전체 value_role0/1 및 actions_0000~3584는 모든4096이력을 보존합니다. checkpoint 파일은 완결 후 지웠으며 완료 파일로 이어갑니다.
추가 원본 Google Drive 다운로드는 자동 승인 검토에서 거절됐으므로 우회하지 마세요.
''',encoding='utf-8')
    from .completion import augment_report
    augment_report(out)
    from .recovery import input_manifest
    inputs=input_manifest(out)
    report_path=TOPIC/'REPORT.md'
    report_path.write_text(report_path.read_text()+'\n직접 입력·설정 '+str(len(inputs))+'개의 크기와 SHA256는 [입력 manifest](results/runs/'+out.name+'/dependency_input_manifest.json)에 있습니다. 전체 재현의 --stage all은 보완 정책 비교와 전체 Q 저장까지 포함하며, 완료된 보완 항목 검사는 --stage request-audit로 수행합니다.\n')
    # Do not include mutable verification/publication files as recursive RUN outputs.
    source=[dict(path=str(x.relative_to(ROOT)),sha256=digest(x)) for x in (TOPIC/'code').rglob('*.py') if '__pycache__' not in x.parts]
    write_json(out/'executed_code_snapshot.json',source)
    write_json(out/'RUN.json',dict(schema_version=1,run_id=out.name,status='completed',code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      command='python 17_capacity_based_terminal_model/code/scripts/recover_capacity_terminal_on_github.py' if (out/'recovery_seed.json').exists() else f'python run.py capacity-terminal --run-id {out.name} --stage all',seed=20261202,
      environment=dict(python=platform.python_version(),platform=platform.platform(),packages={name:__import__('importlib.metadata',fromlist=['version']).version(name) for name in ['numpy','pandas','scipy','pyarrow','numba','matplotlib']},initial_fit_grid='preserved 416-candidate checkpoint; no repeated search'),
      inputs=inputs,config=dict(path=str((TOPIC/'code/configs/capacity_terminal.json').relative_to(ROOT)),sha256=digest(TOPIC/'code/configs/capacity_terminal.json')),
      split='frozen historical match train/validation/test; old test reused',metrics=dict(failures_estimated=int(failure.B_req.notna().sum()),test_NLL_C=float(dynamic.log_loss),test_NLL_A=float(aval.log_loss),timing_exact=float(one.exact),grid_count=len(gc)),
      outputs=[dict(path=str(x.relative_to(out)),sha256=digest(x)) for x in sorted(out.rglob('*')) if x.is_file() and x.name not in ['RUN.json','verification.json','publication.json'] and not x.name.startswith('environment_')],
      limitations=[req,'Historical reused test','Extra original Drive source blocked by automatic approval review; preserved BFMD artifacts reused','Low predictive accuracy; no physiological or real-win-rate claim']))
