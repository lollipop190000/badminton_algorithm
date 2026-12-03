"""Create report and fourteen reproducible figures from saved measurements."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from common import *

def table(d):
    return d.to_markdown(index=False,floatfmt='.7g')

def figures(out):
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.figsize':(8,4.7),'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(n,title):
        plt.title(title);plt.tight_layout();plt.savefig(figdir/f'{n:02d}.png',dpi=150);plt.close()
    tr=pd.read_csv(out/'A_rally_trace.csv');longest=tr.groupby('rally_id').size().idxmax();r=tr[tr.rally_id==longest]
    for col in ['E_A_pre','S_A_pre','Smax_A_pre']:plt.plot(r.stroke_no,r[col],label=col)
    plt.yscale('log');plt.xlabel('Stroke');plt.ylabel('Frozen proxy resource');plt.legend();save(1,'Frozen logistic: pre-event resources')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for name in MODELS[1:]:
        d=pd.read_parquet(out/(name+'_states.parquet'));t=frozen()['models'][name]
        for ax,col,scale in [(axs[0],'E_A',t[0]),(axs[1],'S_A',t[1])]:
            ax.hist(d[col]/scale,bins=50,density=True,histtype='step',label=name)
    axs[0].set_title('E/E0');axs[1].set_title('S/S0');axs[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'02.png',dpi=150);plt.close(fig)
    cs=pd.read_csv(out/'C_saturation.csv');cs=cs[(cs.origin=='frozen')&(cs.epsilon==.01)]
    ff=pd.read_parquet(out/'actual_features.parquet');fig,axs=plt.subplots(1,2,figsize=(11,4))
    for name in MODELS[1:]:
        t=frozen()['models'][name];power=ff.cost_R_posthoc/ff.dt_posthoc/t[2]
        axs[0].hist(np.log10(power[power>0]),bins=60,density=True,histtype='step',label=name)
    axs[0].axvline(0,color='gray');axs[0].set_xlabel('log10(P/Pc)');axs[0].legend(fontsize=7)
    axs[1].bar(cs.model,cs.power_above);axs[1].set_ylim(0,1.08);axs[1].set_ylabel('Fraction P > Pc');axs[1].tick_params(axis='x',rotation=20)
    fig.tight_layout();fig.savefig(figdir/'03.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for name in MODELS[1:]:
        t=frozen()['models'][name];d=pd.read_parquet(out/(name+'_states.parquet'))
        demand=np.maximum(ff.cost_R_posthoc-t[2]*ff.dt_posthoc,0)/t[1]
        short=np.where(ff.hitter.eq('A'),d.S_B,d.S_A)/t[1]
        axs[0].hist(demand[np.isfinite(demand)],bins=50,density=True,histtype='step',label=name)
        axs[1].hist(short,bins=50,density=True,histtype='step',label=name)
    axs[0].set_title('D/S0');axs[1].set_title('S_receiver/S0');axs[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'04.png',dpi=150);plt.close(fig)
    d=pd.read_parquet(out/'D_logistic_changes.parquet')
    for c in ['L_change','W_change','Q_change']:plt.hist(d[c],bins=100,histtype='step',label=c)
    plt.yscale('log');plt.legend();plt.xlabel('Probability change');save(5,'Frozen logistic WLQ changes')
    d=pd.read_csv(out/'D_valid_parameter_region.csv');plt.scatter(d.Pc,d.S0,c=d.valid.astype(int),cmap='coolwarm',s=50)
    plt.xscale('log');plt.yscale('log');plt.colorbar(label='Probability valid');plt.xlabel('Pc');plt.ylabel('S0');save(6,'Calibrated valid-region screening (E0 pooled)')
    d=pd.read_csv(out/'B_cost_controls.csv');plt.errorbar(d.delta_vs_natural,np.arange(len(d)),xerr=np.array([d.delta_vs_natural-d.lo95,d.hi95-d.delta_vs_natural]),fmt='o')
    plt.yticks(np.arange(len(d)),d.control);plt.axvline(0,c='gray');plt.xlabel('Historical test NLL change vs natural');save(7,'Cost controls: beta refit, frozen physical scales')
    d=pd.read_csv(out/'F_profiles.csv');fig,axs=plt.subplots(2,3,figsize=(10,6))
    for ax,(name,r) in zip(axs.flat,d.groupby('parameter',sort=False)):
        ax.plot(r.fixed,r.train_nll,marker='o');ax.set_title(name)
        if name in ['E0','S0','Pc']:ax.set_xscale('log')
        ax.set_ylabel('Train NLL')
    axs.flat[-1].axis('off');fig.suptitle('Finite-budget profile: other coordinates reoptimized');fig.tight_layout();fig.savefig(figdir/'08.png',dpi=150);plt.close(fig)
    theta=np.array([json.loads(x) for x in d.theta]);plt.scatter(theta[:,0],theta[:,1],c=d.train_nll,cmap='viridis')
    plt.xscale('log');plt.yscale('log');plt.xlabel('E0');plt.ylabel('S0');plt.colorbar(label='Train NLL');save(9,'Compensating physical scales in profile fits')
    syn=json.loads((out/'F_synthetic_recovery.json').read_text());a=np.array([r['true_theta'][:3] for r in syn]);b=np.array([r['estimated_theta'][:3] for r in syn])
    for j,name in enumerate(['E0','S0','Pc']):plt.scatter(a[:,j],b[:,j],label=name,alpha=.7)
    plt.plot([1e-2,1e9],[1e-2,1e9],c='gray');plt.xscale('log');plt.yscale('log');plt.xlabel('Generating value');plt.ylabel('Recovered value');plt.legend();save(10,'Synthetic parameter recovery (finite DE budget)')
    d=pd.read_csv(out/'G_synthetic_power.csv')
    for (name,reg),r in d.groupby(['model','regime']):plt.plot(r.actual_effect,r.detection_rate,marker='o',label=name+' '+reg)
    plt.xscale('symlog',linthresh=1e-8);plt.ylim(-.05,1.05);plt.legend(fontsize=7);plt.xlabel('Actual mean absolute probability effect');plt.ylabel('Oracle detection fraction');save(11,'Synthetic effect detection: match-block inference')
    d=pd.read_csv(out/'H_mc_convergence.csv');fig,axs=plt.subplots(1,2,figsize=(10,4))
    for name,r in d.groupby('model'):
        for ax,k in zip(axs,['fair_crps','fair_brier']):
            z=r.groupby('mc')[k].agg(['mean','std']);ax.errorbar(z.index,z['mean'],yerr=z['std'],marker='o',label=name);ax.set_xscale('log');ax.set_title(k)
    axs[0].legend(fontsize=7);fig.suptitle('Three seeds: mean ± seed SD');fig.tight_layout();fig.savefig(figdir/'12.png',dpi=150);plt.close(fig)
    d=pd.read_csv(out/'G_length_subgroups.csv');d=d[d.metric.eq('crps')];p=d.pivot(index='posthoc_length_group',columns='model',values='score')
    for name in MODELS[1:]:plt.plot(p.index,p[name]-p['M-Natural'],marker='o',label=name)
    plt.axhline(0,c='gray');plt.legend();plt.ylabel('CRPS change vs natural');save(13,'Final-length subgroups (post-hoc)')
    d=pd.read_csv(out/'E_flexible_links.csv');d=d[d.fatigue_added]
    plt.errorbar(d.delta,np.arange(len(d)),xerr=np.array([d.delta-d.lo95,d.hi95-d.delta]),fmt='o')
    plt.yticks(np.arange(len(d)),d.model);plt.axvline(0,c='gray');plt.xlabel('Test NLL change after adding fatigue');save(14,'Same context, richer probability links')

def run(out):
    sat=pd.read_csv(out/'C_saturation.csv');changes=pd.read_csv(out/'D_probability_changes.csv');frozenchanges=changes[changes.origin.eq('frozen')].set_index('model')
    a=json.loads((out/'A_numerical.json').read_text());idx=json.loads((out/'A_index_and_order.json').read_text())
    validity=pd.read_csv(out/'D_valid_parameter_region.csv');cand=pd.read_csv(out/'F_all_candidates.csv');mc=pd.read_csv(out/'H_mc_convergence.csv')
    pair=pd.read_csv(out/'H_mc_paired.csv');flex=pd.read_csv(out/'E_flexible_links.csv');clock=pd.read_csv(out/'E_next_shot_clock_control.csv')
    costs=pd.read_csv(out/'B_cost_controls.csv');sparse=pd.read_csv(out/'G_state_support.csv');prof=pd.read_csv(out/'F_profiles.csv')
    syn=json.loads((out/'F_synthetic_recovery.json').read_text());synframe=pd.DataFrame([{k:v for k,v in r.items() if k not in ['true_theta','estimated_theta']} for r in syn])
    synframe.to_csv(out/'F_synthetic_summary.csv',index=False)
    fs=sat[sat.origin.eq('frozen')&sat.epsilon.eq(.01)].set_index('model')
    original=pd.read_csv(TOP/'results/stage2-20261203/historical_test_metrics.csv')
    num=pd.read_csv(out/'A_integration_metric_sensitivity.csv');err=num.groupby('model')[['stroke_nll','crps','winner_brier']].agg(lambda v:v.max()-v.min())
    err.to_csv(out/'A_integration_metric_ranges.csv')
    mcsummary=mc[mc.mc.eq(2048)].groupby('model')[['crps','winner_brier','fair_crps','fair_brier']].agg(['mean','std']);mcsummary.to_csv(out/'H_mc_seed_summary.csv')
    hypothesis=[]
    def add(h,method,result,evidence,verdict,impact,follow):hypothesis.append(dict(가설=h,검증방법=method,실제결과=result,정량적근거=evidence,판정=verdict,영향도=impact,후속조치=follow))
    dis=pd.read_csv(out/'A_feasibility_disagreements.csv')
    add('구현 오류','독립 DOP853·장애물 최적화·극한','수치 본체는 일치; D≤S 조건과 전구간 수행 가능성 불일치',f"독립 {a['cases']} cases; 32-step max S/S0 error {a['max_S_error_32']:.3g}; 실제 불일치 {len(dis)}행(후보 중복 포함)",'부분적으로 지지됨','동결 세 모형에서 NLL 적분 민감도 별도 표; 조건 차이가 성능 부진의 주원인인지는 미확인','별도 수정 모형에서 전구간 조건 비교')
    add('비용 인덱스 오류','실제 순서·역할·미래 섭동','적격 행에서 슬라이딩 및 역할 오류 없음',f"index errors={idx['state_shift_errors']}; role errors={idx['repeated_hitter_errors']}; 미래섭동 prestate 변화={idx['current_future_perturb_prestate_error']}",'지지되지 않음','검사 범위에서 영향 없음; 첫 3타 proxy는 upstream 검토 필요','원 영상·고정선수 좌표 정의 대조')
    c0=costs.iloc[0]
    add('기존 비용 정보 부족','실제/대표/상수/시간/조건부 donor 재피팅','대표비용보다 확실한 종료 예측 이득 없음',f"실제비용 test NLL={c0.historical_test_nll:.9f}; 자연 대비 Δ={c0.delta_vs_natural:.3g} [{c0.lo95:.3g},{c0.hi95:.3g}]",'부분적으로 지지됨','물리 척도를 고정하고 beta만 재피팅한 정보량 진단; 비용 물리적 타당성의 반증 아님','경기 경로의 실제 개인별 운동 요구량 확보')
    add('장기 체력 포화','최적·경계 후보 상태 분포','1단계 해는 거의 소진; 동결 해는 작은 장기 감소',f"stage1 Logistic S=0 비율 {sat[(sat.model=='M-Logistic')&(sat.origin=='stage1_nll')&(sat.epsilon==.01)].S_zero.iloc[0]:.4%}",'확인됨','상태 퇴화 확인; 예측 차이의 인과 기여는 ablation 범위','생리 척도 식별 없이 E0를 실체화하지 않음')
    add('단기 체력 비활성화','P/Pc·D·상한 접촉 비율','동결 해에서 상한 추종 또는 거의 전부 D=0',f"Additional D=0 {fs.loc['M-Additional','D_zero']:.6%}; Logistic S/Smax≈1 {fs.loc['M-Logistic','cap_near1']:.6%}",'확인됨','현재 단기 변수의 독립 자유도가 작음','장기/단기 제거 결과와 비교')
    fadd=flex[flex.fatigue_added]
    add('로지스틱 연결 문제','규제 다변수·GAM·부스팅의 문맥쌍 비교','더 유연한 종료 연결에서도 체력 추가 이득 없음', '; '.join(f"{r.model} Δ={r.delta:.4g}" for r in fadd.itertuples()),'지지되지 않음','검사한 변수·모형·분할 내 결론; 모든 연결을 배제하지 않음','종료 이외 경로·대체 원자료 우선')
    add('Additional 구조적 편향','추가 W 질량·활성화·성공 불가능','추가 종료만 허용하며 최적 해는 이를 대부분 비활성화',f"mean added W={frozenchanges.loc['M-Additional','mean_added_W']:.6g}",'강하게 지지됨','구조 확인; 통제 모형 제거 성능은 별도 제한','원인/사건 구분을 우선')
    add('Calibrated 제약 문제','전 상태 유효영역·학습 보존','비활성 해만 유효하기 쉬움; 평균 보존은 수치상 정확',f"격자 유효 {validity.valid.sum()}/{len(validity)}; frozen mean |Δp|={frozenchanges.loc['M-Calibrated','mean_abs_change']:.3g}",'강하게 지지됨','유효영역 screening 결과; 글로벌 체적 추정은 아님','희소 상태 제약과 실제 방문의 역할 분리')
    jac=json.loads((out/'F_jacobian.json').read_text())
    add('파라미터 식별 불가능','profile·예측 Jacobian·합성 복원','동결 해의 두 방향은 국소 예측 변화가 거의 없고 파라미터 복원도 불안정',f"Jacobian condition={jac['condition']:.3g}; profiles={len(prof)}; 합성 datasets={len(syn)}",'강하게 지지됨','동결 해의 국소 결과; 글로벌/생리학적 개별 식별은 입증 못함','실측 앵커·관측 설계 우선')
    add('최적화 부족','추가 다중시작 profile·동일 seed 비교','예산 내 profile/DE가 충분한 수렴 증거를 주지 못함',f"profile success {prof.optimizer_success.sum()}/{len(prof)}; 합성 결과는 F_synthetic_summary.csv",'부분적으로 지지됨','최적화 부족 가능성은 남지만 더 넓은 탐색이 종료 신호를 만든다는 증거 없음','유효영역·신호 검증 후 탐색 예산 결정')
    cc=clock.iloc[-1]
    add('종료 이외 피로 효과','조건부 next-zone/shot·시간통제','구종 예측 이득은 시간통제 후 약화',f"clock-controlled ΔNLL={cc.delta:.6g} [{cc.lo95:.6g},{cc.hi95:.6g}]",'부분적으로 지지됨','탐색적 연관; 인과 피로효과 아님','독립 경기로 사전 지정 검증')
    add('표본 및 검정력 부족','경기 cluster·합성 oracle 검정력','작은 효과와 생리 효과 부재를 구분할 수 없음',f"실제 91경기; train62/validation14/test15; 적격 타구 {idx['eligible']}",'부분적으로 지지됨','선수 반복 및 역사적 시험 재사용은 추가 불확실성','독립 외부 데이터·사전 검정력 설계')
    m2048=pair[pair.mc.eq(2048)&pair.metric.eq('winner_brier')&pair.model.eq('M-Logistic')]
    add('Monte Carlo 오차','48..2048 × 3 seeds·유한표본 보정','기존 작은 개선이 seed에 안정적이지 않음',f"2048회 Logistic ΔBrier 범위 {m2048.delta.min():.6g}..{m2048.delta.max():.6g}",'확인됨','최초 512회 개선을 독립 효과로 해석할 수 없음','큰 MC·여러 seed 및 검증선택 안정성 보고')
    matrix=pd.DataFrame(hypothesis);matrix.to_csv(out/'ROOT_CAUSE_MATRIX.csv',index=False)
    # Exploratory multiplicity correction across flexible links and next events.
    nxt=pd.read_csv(out/'E_next_state_action.csv');alternatives=pd.read_csv(out/'E_alternative_link.csv')
    tests=pd.concat([fadd.assign(test=lambda d:'termination_'+d.model),nxt[nxt.fatigue_added].assign(test=lambda d:d.target),clock[clock.fatigue_added].assign(test='next_shot_clock'),
        alternatives.rename(columns={'delta_vs_natural':'delta','experiment':'test'})],ignore_index=True)
    se=(tests.hi95-tests.lo95)/(2*1.96);p=2*norm.sf(abs(tests.delta/se));order=np.argsort(p);q=np.empty(len(p));q[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    tests['normal_approx_p']=p;tests['BH_q']=np.minimum(q,1);tests.to_csv(out/'G_exploratory_multiplicity.csv',index=False)
    figures(out)
    report=f'''# 연구 18-D 원인 진단

## 1. 원인 / 하는 이유 / 개요

연구 18의 작은 성능 차이가 무엇을 의미하는지 실제 자료로 분해했다.
핵심 결과는 **현재 종료 예측에서 체력 상태가 주는 추가 정보가 작고,
물리 모형은 상한 추종·D=0 해로 퇴화하며, 작은 자유 롤아웃 개선은
Monte Carlo seed에 안정적이지 않다**는 것이다. 수치적분의 오차나
적격 상태 인덱스 오류가 주원인이라는 증거는 발견하지 못했다.

기준 commit `1893e81f101eb12f2eadf9eeecc8bba77e43d1ab`; 기존 core.py,
stage1.py, stage2.py, 비용표 및 stage1/2 결과를 변경하지 않았다.
모든 비용은 M3 대리변수다. 생리 측정이나 피로의 인과효과를 주장하지 않는다.

## 2. 과정

[사전 프로토콜](DIAGNOSTIC_PROTOCOL.md) 순서로 독립 해법, 전 실제
ledger, 비용 대조, 문맥 통제 예측기, finite-budget profile,
fixed-path/완전 종료 합성 랠리, 3-seed MC를 실행했다.
실제 ledger 63,410행, 91경기; 학습 62, 검증 14, 역사적 시험 15경기.
적격 예측은 44,461행이다. 학습만으로 대표 비용·시간 donor·변환·보정을
계산했고 validation으로 예측기 복잡도를 선택했다. 시험은 진단 전용이다.
독립 외부 시험이 없으며 다수 진단으로 역사적 시험에 적응할 위험이 있다.

실행: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python
18_critical_power_capacity/code/diagnostics/run.py --inputs .inputs18`.
고정 입력 획득은 코드의 prepare_inputs.py 참조. 실행별 출처·환경·SHA256은
[EXECUTION](EXECUTION.json), [RUN](RUN.json), 개별 DONE 파일에 기록한다.

대조 비용은 같은 동결 물리 척도에 beta를 각각 재피팅했다. 전 파라미터
재최적화 결과와 혼동하지 않는다. Profile은 나머지 좌표를 재최적화한
상한 추정이며 글로벌 profile 최소점이나 수렴의 증명이 아니다.
합성 복원은 기존 DE를 제한된 예산으로 사용한다. 완전 랠리 생성은 실제
train/validation의 prefix와 상태에서 출발해 행동·zone·시간·종료를 자유
표본한다. calibration law는 원래 학습 법칙에 고정되어 생성과 복원이
같은 조건부 모형을 갖는다. 이는 합성 자료에서 calibration을 다시
추정하는 전체 재학습 실험과 구별된다.

## 3. 결과

### 원인 판정표

{table(matrix)}

### 기존 성능과 MC 정밀화

{table(original[['model','stroke_nll','crps','winner_brier']])}

2,048회·3 seed의 원 평가량과 fair 평가량은
[H_mc_seed_summary.csv](H_mc_seed_summary.csv), 모형간 경기 paired 구간은
[H_mc_paired.csv](H_mc_paired.csv)에 있다. MC prefix들은 서로 독립이 아니고,
독립성은 3개 seed 사이에서만 확보했다. Fair CRPS는 U-statistic,
fair Brier는 p(1-p)/(M-1)을 빼서 유한 MC 제곱편향을 보정했다.

### 체력과 확률 연결 분리

{table(flex)}

같은 문맥에서 현재 체력 변수를 추가한 세 예측기 모두 시험 종료 NLL을
낮추지 못했다. 따라서 단순히 더 유연한 연결로 바꾸면 해결된다는
가설을 지지하지 않는다. 제한된 변수군·모형군의 결과이므로 모든
비선형 연결을 배제하는 증거는 아니다.

대체 피로 지표의 [원구조 재피팅](E_alternative_link.csv)에서는 최근 일률이
작은 원시 구간 개선을 보였다. 이는 많은 대조 중 하나이며
[다중비교 표](G_exploratory_multiplicity.csv)와 함께 탐색적으로 해석한다.
현재 체력 변수의 부진을 모든 운동 이력 정보의 부재로 일반화하지 않는다.

{table(nxt)}

{table(clock)}

시간 통제 전 next-shot 효과는 탐색적으로 관측됐지만, 시간 통제 후
구간이 0을 포함한다. 체력의 독립 정보나 인과효과로 확정할 수 없다.
현재 모형이 조건부 다음 행동의 상대비율을 고정하는 구조적 한계와
종료만으로 피로를 판별하기 어려운 데이터 한계를 구별해야 한다.

### 비용 대조

{table(costs[['control','beta_e','beta_f','historical_test_nll','delta_vs_natural','lo95','hi95']])}

같은 상태/행동/zone/역할이면 M3 lookup 비용은 결정적이다. 실제 개인의
그 순간 운동 강도가 추가로 관측된 것이 아니다. 대표값 대조와의 차이가
작다고 M3의 물리적 타당성이 부정되는 것은 아니다.

### 필수 질문에 대한 답

1. **실제 구현 오류?** 수치 본체의 독립 검증은 통과했다. D≤S가 감소
   상한을 포함한 전구간 수행 가능성과 동등하지 않다는 실제 반례가 있다.
   매우 큰 S0에서는 scalar/core 사이 절대 허용오차의 roundoff 거부도 있다.
2. **M3의 추가 정보?** 종료 예측에서 실제 history의 대표/상수 대비
   안정적인 이득은 확인하지 못했다. 다음 구종의 탐색적 신호는 시간통제 후 약화된다.
3. **체력 상태는 변하는가?** 변하지만 동결 Logistic은 S≈Smax,
   Additional은 거의 전부 D=0이며 단기 체력이 독립적으로 작동하기 어렵다.
4. **자연 종료에 가까운 해가 선택되는 이유?** 큰 종료 신호를 강제로
   주는 활성 후보는 비용을 실제 성공전이와 충돌시킨다. 제한적·퇴화된
   효과가 더 잘 맞으며, MC 표본 변동도 후보 선택에 영향을 준다.
5. **Logistic의 작은 효과 원인?** 낮은 상태 변동·강한 양 선수 상관과
   학습 평균 보정이 크다. 유연한 종료 연결도 이득을 주지 않아 현재 변수의
   추가 정보 부족 쪽을 더 지지한다.
6. **Additional이 비활성인 이유?** 높은 Pc 때문에 대부분 D=0이다.
   자연 종료에 W만 더하는 구조는 이미 종료가 많은 문맥에서 악화될 수 있다.
7. **Calibrated 제약?** 전 상태의 latent W≥0 제약이 활성 영역을 제한한다.
   관측되지 않은 상태의 제약과 실제 방문량은 별도로 측정했다.
8. **E0/S0/Pc 개별 식별?** 현재 예측 적합만으로 독립 생리 파라미터
   식별을 주장할 수 없다. Profile 및 합성에서 파라미터 오차와 확률 오차를 분리했다.
9. **합성 효과 복원?** [F_synthetic_summary.csv](F_synthetic_summary.csv)의
   실제 효과·확률복원·파라미터복원·최적화 gap을 함께 판단해야 한다.
   Calibrated의 weak/medium/strong은 유효 후보의 상대 순서이며 절대 강한
   효과가 존재한다는 뜻이 아니다. 강한 유효 효과를 만들 수 없으면 이를
   강한 효과 검출 실패로 해석할 수 없다.
10. **더 많은 탐색?** 제한 예산 수렴은 충분하지 않다. 그러나 실제 종료
    변수의 추가 신호가 없는 상황에서 탐색 확대만으로 해결된다는 근거도 없다.
11. **다음 행동에 나타나는가?** 시간통제 전 next-shot 이득은 있으나
    통제 후 불확실하다. 외부 데이터에서 사전 검증할 후속 가설이다.
12. **데이터가 충분한가?** 유효 독립 cluster는 타구 수보다 훨씬 작다.
    합성 oracle 검정력은 명시적 DGP에 조건부이며 생리 효과의 검정력을
    측정한 것이 아니다. 선수 중복·경기 편향과 외부 시험 부재가 남는다.
13. **다음 연구 우선순위?** 독립 경기와 선수별 운동 요구량·실패 전이
    시간을 확보하고, 수행 가능성 조건을 수정한 별도 버전을 감사한 뒤,
    시간통제된 전술 선택 경로를 사전 지정 검증한다. Bellman은 수행하지 않았다.

### 범위와 한계

통계 구간은 경기 단위 paired bootstrap이다. 동일 선수의 여러 경기라는
추가 의존성이 완전히 제거된 것은 아니다. 선수별 작은 표본은 기술통계만
제시한다. 다중비교 BH 표는 bootstrap 구간으로 근사한 정규 p값이므로
확증적 검정으로 사용하지 않는다. 사후 최종 길이 구간과 예측 시점
누적 정보 구간은 별개 파일에 있다. 첫 세 타구는 기존 proxy를 유지했다.
성공 donor는 실패 요구량을 식별하지 못하며 fallback은 자료를 평탄화한다.
Profile·복원·검정력은 제한된 계산 예산이고 global optimum·생리학적
동일성을 보증하지 않는다. 실제 체력 효과가 없다는 결론을 내리지 않는다.

### 원자료와 그림

원본 CSV/JSON/Parquet/MC NPZ는 이 run 폴더에 있다. 각 그림 01~14는
해당 원자료에서 reporting.py로 다시 생성할 수 있다. Figure 06은 3차원
격자를 Pc/S0로 투영했으므로 유효영역의 글로벌 체적으로 해석하지 않는다.

'''
    for i in range(1,15):report+=f'![진단 그림 {i:02d}](figures/{i:02d}.png)\n\n'
    (out/'DIAGNOSTIC_REPORT.md').write_text(report)
    audit=f'''# 구현 감사

기존 수치 core는 변경하지 않았다. 독립 solver는 기존 advance/scalar를
복사하지 않고 DOP853 이벤트 및 전구간 장애물 최적화를 사용한다.

{json.dumps(a,indent=2,ensure_ascii=False)}

{json.dumps(idx,indent=2,ensure_ascii=False)}

## 실제 지표의 적분 민감도 (8..256)

{table(err.reset_index())}

실제 reference 추적 오차는 A_actual_reference_trace.csv. 32-step의 일반
국소오차와 실제 동결 확률·지표 오차를 혼동하지 않는다. S0가 매우 큰
경우 floating-point 곱셈 순서 차이로 core의 절대 1e-12 tolerance가
scalar가 만든 상태를 거부할 수 있다. 이는 실제 stage1/2가 사용하는
scalar 계산의 성능 부진을 설명하지 못한다.

수행 가능성 불일치 원자료는 A_feasibility_disagreements.csv. frozen
물리 모형·stage1 Logistic·active control의 결과를 혼합하여 원인 영향도를
과장하지 않는다. 단기 자원 shortage 후 clipping은 상태 범위를 유지하지만
원래 가능한 운동을 보장하지 않는다.
'''
    (out/'IMPLEMENTATION_AUDIT.md').write_text(audit)
    ident=f'''# 파라미터 식별 진단

{table(prof)}

{table(synframe)}

좌표 고정 후 다른 좌표를 재최적화한 finite-budget profile이다.
실패·미수렴도 그대로 기록했다. F_parameter_compensation.csv는 parameter
거리, state MAE, probability MAE, JS를 각각 구별한다. F_jacobian.json은
평활 Logistic의 예측 지도 국소 특이값이며 비미분 physical 목적함수의
Hessian으로 주장하지 않는다. 합성 DE는 생성값을 초기 population에 넣지
않았으며 oracle 생성값 NLL과 optimizer NLL을 별도로 기록한다.
'''
    (out/'IDENTIFIABILITY_REPORT.md').write_text(ident)
    (out/'DIAGNOSTIC_RESUME.md').write_text('''# 연구18-D 복구

기존 stage1/2는 재실행하지 않는다. DIAGNOSTIC_PROTOCOL과 EXECUTION,
RUN.json 및 *_DONE.json을 먼저 읽는다. 각 합성 조합 F_synthetic_*.json과
MC_seed_model.npz를 재사용한다. 실행 코드는 code/diagnostics/run.py.
core.py/stage1.py/stage2.py와 비용·WLQ는 기준 commit과 동일하다.
후속 성능 선택에 역사적 test를 사용하지 않는다. 보고서에 있는 미확정
가설을 다음 연구의 확정 사실로 인용하지 않는다.
''')
