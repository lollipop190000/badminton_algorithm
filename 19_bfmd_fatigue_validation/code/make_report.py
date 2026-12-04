"""Publication figures and Korean reports, strictly from completed results."""
import argparse,json,sys,platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from validation import *

def fmt(x):
 if isinstance(x,(float,np.floating)):
  if np.isnan(x):return 'NA'
  if np.isinf(x):return '∞'
  return f'{x:.6g}'
 return str(x)
def table(d,cols=None):
 if cols:d=d[cols]
 return '| '+' | '.join(d.columns)+' |\n|'+'|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in d.itertuples(index=False,name=None))+'\n'

def figures(run):
 d,fc,off=load(run);out=run/'figures';out.mkdir(exist_ok=True);catalog=[]
 plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False})
 def save(n,title,fig,note):
  fig.suptitle(title,fontsize=12);fig.tight_layout(rect=(0,0,1,.95));stem=f'{n:02d}';fig.savefig(out/(stem+'.png'),dpi=160,bbox_inches='tight');fig.savefig(out/(stem+'.pdf'),bbox_inches='tight');plt.close(fig);catalog.append(dict(n=n,title=title,note=note,png='figures/'+stem+'.png',pdf='figures/'+stem+'.pdf'))
 summary=pd.read_csv(run/'oof_summary.csv');eq=summary[summary.objective=='equal'].set_index('model');models=[x for x in eq.index if x!='Natural'];natural=eq.loc['Natural']
 arrays=[]
 for fold in range(6):
  test=d.match.isin(json.loads((run/f'fold{fold}/FROZEN.json').read_text())['outer_test_matches'])&d.observed_pair&~d.terminal;b=pd.read_parquet(run/f'fold{fold}/cost_B.parquet');c=pd.read_parquet(run/f'fold{fold}/cost_C.parquet')
  for p in (0,1):arrays.extend(zip(b.loc[test,f'cost{p}'],c.loc[test,f'cost{p}']))
 a=np.array(arrays);fig,ax=plt.subplots(figsize=(6,4));ax.hexbin(a[:,0],a[:,1],gridsize=30,mincnt=1);ax.set(xlabel='Frozen projected lookup (J/kg proxy)',ylabel='Trajectory cost (J/kg proxy)');save(1,'Lookup versus observed trajectory costs',fig,'B는 공간 상태를 평균한 구종·역할 사영이며 원16구획 직접 lookup이 아니다.')
 fig,ax=plt.subplots(figsize=(6,4))
 for p in (0,1):
  q=d[~d.terminal].dropna(subset=[f'd{p}',f'L{p}']);ax.scatter(q[f'd{p}'],q[f'L{p}'],s=3,alpha=.15)
 ax.plot([0,12],[0,12],'k--');ax.set(xlabel='Straight displacement (m)',ylabel='Integrated path (m)',xlim=(0,12),ylim=(0,15));save(2,'Estimated path versus displacement',fig,'bbox 지상 대리궤적의 거리이며 독립 위치 계측값이 아니다.')
 usable=np.flatnonzero(d.observed_pair&~d.terminal);i=int(usable[np.argsort(d.loc[usable,'cost0'].to_numpy())[int(.8*len(usable))]]);lo,hi=off[i:i+2];power=fc[lo:hi]*30;xx=np.arange(hi-lo)/30;fig,ax=plt.subplots(figsize=(7,4))
 for p in (0,1):ax.step(xx,power[:,p],where='post',label=f'D player {p}');ax.axhline(d.loc[i,f'cost{p}']/d.dt.iloc[i],ls='--',label=f'C player {p}')
 ax.set(xlabel='Time (s)',ylabel='Power (W/kg proxy)');ax.legend();save(3,'Equal total cost: mean and frame power',fig,'첫100ms 스윙 배분은 가정이다. C와D 총비용은 같다.')
 rr=pd.read_csv(run/'rally_audit.csv');rid=rr[rr.complete_pair&(rr.n_hits>=4)].sort_values('n_hits').iloc[-1].rally_id;match=d[d.rally_id==rid].match.iloc[0];fold=next(f for f in range(6) if match in folds(d)[f]);fr=json.loads((run/f'fold{fold}/FROZEN.json').read_text());fig,axes=plt.subplots(1,3,figsize=(12,4))
 for kind in ('B','C','D'):
  h=pd.read_parquet(run/f'fold{fold}/evaluation/{kind}-L/equal/history.parquet');h=h[h.rally_id==rid];theta=fr['models'][kind+'-L']['equal']['theta']
  for p in (0,1):
   for ax,col,den in [(axes[0],'E',theta[0]),(axes[1],'S',theta[1]),(axes[2],'Smax',theta[1])]:ax.plot(h.stroke_no,h[f'{col}{p}']/den,label=f'{kind}, p{p}',ls='-' if p==0 else ':')
 for ax,label in zip(axes,['E/E0','S/S0','Smax/S0']):ax.set(xlabel='Stroke',ylabel=label)
 axes[0].legend(fontsize=6);save(4,'Resources along one complete observed rally',fig,'독립 피팅한 각 모형의 정규화 상태이며 생리학적 체력 비교가 아니다.')
 pc=fr['models']['D-L']['equal']['theta'][2];fig,axes=plt.subplots(2,1,figsize=(7,5),sharex=True);axes[0].step(xx,power[:,0],where='post');axes[0].axhline(pc,color='r',label='Fitted Pc');axes[0].legend();axes[0].set(ylabel='Power proxy');axes[1].fill_between(xx,np.maximum(power[:,0]-pc,0),step='post',label='Depletion above CP');axes[1].fill_between(xx,-np.maximum(pc-power[:,0],0),0,step='post',alpha=.4,label='Recovery potential');axes[1].set(xlabel='Time (s)',ylabel='Relative to Pc');axes[1].legend();save(5,'Depletion and recovery intervals',fig,'Pc는 대리 척도이며 실제 회복은 현재S와 감소 상한에 달린다.')
 fig,axes=plt.subplots(1,3,figsize=(12,4))
 for ax,key in zip(axes,['stroke_nll','crps','winner_brier']):
  val=100*(1-eq.loc[models,key]/natural[key]);ax.barh(models,np.where(np.isfinite(val),val,np.nan));ax.axvline(0,color='k',lw=.8);ax.set(xlabel='Improvement over Natural (%)',title=key)
  for j,v in enumerate(val):
   if not np.isfinite(v):ax.text(0,j,'infinite NLL',fontsize=7)
 save(6,'Out-of-fold predictive improvement',fig,'양수는 개선이다. 무한대NLL은 삭제·clipping하지 않고 표시했다. paired구간은 결과표를 따른다.')
 distributions={m:[[],[],[]] for m in models};fig,axes=plt.subplots(1,3,figsize=(12,4))
 for model in models:
  for f in range(6):
   fr=json.loads((run/f'fold{f}/FROZEN.json').read_text());theta=fr['models'][model]['equal']['theta'];h=pd.read_parquet(run/f'fold{f}/evaluation/{model}/equal/history.parquet');h=h[h.match.isin(fr['outer_test_matches'])&(h.stroke_no>=4)]
   for p in (0,1):
    distributions[model][0].extend(h[f'E{p}']/theta[0]);distributions[model][1].extend(h[f'S{p}']/theta[1]);distributions[model][2].extend(np.divide(h[f'S{p}'],h[f'Smax{p}'],out=np.zeros(len(h)),where=h[f'Smax{p}']>1e-12))
  for ax,v in zip(axes,distributions[model]):ax.hist(v,bins=30,density=True,histtype='step',label=model)
 for ax,label in zip(axes,['E/E0','S/S0','S/Smax']):ax.set(xlabel=label,ylabel='Density')
 axes[0].legend(fontsize=6);save(7,'Held-out resource distributions',fig,'상한 추종과 소진 분포다. 관측된 생리 체력 분포가 아니다.')
 pars=pd.read_csv(run/'frozen_parameters.csv');pars=pars[pars.objective=='equal'];fig,axes=plt.subplots(1,3,figsize=(12,4))
 for j,ax in enumerate(axes):
  for k,m in enumerate(models):ax.scatter(np.full(sum(pars.model==m),k),pars.loc[pars.model==m,f'param{j}'],s=12)
  ax.set(yscale='log',ylabel=['E0','S0','Pc'][j]);ax.set_xticks(range(len(models)),models,rotation=70)
 save(8,'Independently fitted parameters',fig,'6개외부fold의 극한해와 변동을 보존했다. 점추정이 생리학적 식별을 뜻하지 않는다.')
 points=[]
 for f in range(6):
  fr=json.loads((run/f'fold{f}/FROZEN.json').read_text());theta=fr['models']['C-L']['equal']['theta'];h=pd.read_parquet(run/f'fold{f}/evaluation/C-L/equal/history.parquet');mask=d.match.isin(fr['outer_test_matches'])&~d.terminal
  for p in (0,1):
   ix=np.flatnonzero(mask&d[f'speed95{p}'].notna());points.extend(zip(h.loc[ix,f'S{p}']/theta[1],d.loc[ix,f'speed95{p}']))
 a=np.array(points);fig,ax=plt.subplots(figsize=(6,4));ax.hexbin(a[:,0],a[:,1],gridsize=35,mincnt=1);ax.set(xlabel='Pre-transition S/S0',ylabel='Next-interval speed95 (m/s)');save(9,'Past resources and subsequent movement',fig,'다음 구간 비용이 이전 체력에 들어가지 않았다. 산점도는 인과 증거가 아니다.')
 kin=pd.read_csv(run/'kinematic/summary.csv');kin=kin[(kin.model=='C-L')&~kin.posthoc];targets=list(kin.target.unique());xx2=np.arange(len(targets));fig,ax=plt.subplots(figsize=(7,4))
 for j,fat in enumerate([False,True]):ax.bar(xx2+(j-.5)*.35,[kin[(kin.target==y)&(kin.fatigue==fat)].rmse.iloc[0] for y in targets],.35,label='Task + resources' if fat else 'Task only')
 ax.set_xticks(xx2,targets);ax.set(ylabel='OOF RMSE (different target units)');ax.legend();save(10,'Prospective kinematic prediction',fig,'같은 Ridge구조에서 자원변수만 추가했다. 서로 다른 종속변수의 절대RMSE는 직접 비교하지 않는다.')
 prof=pd.read_csv(run/'diagnostics/profile.csv');jac=pd.read_csv(run/'diagnostics/jacobian.csv');fig,axes=plt.subplots(1,2,figsize=(10,4))
 for axis,q in prof.groupby('axis'):axes[0].plot(q.log_shift,q.nll-q.nll.min(),marker='o',label=['E0','S0','Pc'][int(axis)])
 axes[0].set(xlabel='Fixed log-parameter shift',ylabel='Profile NLL above minimum');axes[0].legend()
 for name,q in jac[jac.fold==0].groupby('model'):axes[1].plot(q['index'],q.singular_value.clip(lower=1e-20),marker='.',label=name)
 axes[1].set(yscale='log',xlabel='Singular-value index',ylabel='Prediction Jacobian');axes[1].legend(fontsize=6);save(11,'Profiles and local identifiability',fig,'제한예산으로 다른좌표를 재최적화했다. 로그표시 하한1e-20은 원수치를 변경하지 않는다.')
 syn=pd.read_csv(run/'synthetic/summary.csv');fig,axes=plt.subplots(1,3,figsize=(12,4))
 for r in syn.itertuples():
  true=np.array(json.loads(r.true_theta));est=np.array(json.loads(r.estimated_theta))
  for j,ax in enumerate(axes):ax.scatter(true[j],est[j],marker='o' if r.regime=='active' else 'x')
 for j,ax in enumerate(axes):
  ax.set(xscale='log',yscale='log',xlabel='True '+['E0','S0','Pc'][j],ylabel='Recovered');lo2,hi2=ax.get_xlim();ax.plot([lo2,hi2],[lo2,hi2],'k--')
 save(12,'Full synthetic rally recovery',fig,'3개비용·active/near-null·각2seed의12자료. 상태/확률 복원오차도 별도 보존했다.')
 c=pd.read_csv(run/'controls/summary.csv');a=pd.read_csv(run/'ablation/summary.csv');fig,axes=plt.subplots(1,2,figsize=(12,4));q=c[c.fit=='all_parameter_nll'];axes[0].barh(q.control,q.stroke_nll);axes[0].axvline(eq.loc['C-L','stroke_nll'],color='r');axes[0].set(xlabel='Stroke NLL');q=a[a.fit=='full_refit'];axes[1].barh(q.variant,q.stroke_nll);axes[1].set(xlabel='Stroke NLL');save(13,'Cost controls and dynamics ablations',fig,'NLL 진단의 전체파라미터 재피팅이다. 주9개모형은 네 목적함수를 모두 탐색했다.')
 old=pd.read_csv(ROOT/'18_critical_power_capacity/results/stage2-20261203/historical_test_metrics.csv').set_index('model');labels=[];values=[]
 for suffix,name in [('L','M-Logistic'),('A','M-Additional'),('C','M-Calibrated')]:labels.append('ShuttleSet '+suffix);values.append(100*(1-old.loc[name,'stroke_nll']/old.loc['M-Natural','stroke_nll']))
 for m in models:labels.append('BFMD '+m);values.append(100*(1-eq.loc[m,'stroke_nll']/natural.stroke_nll))
 fig,ax=plt.subplots(figsize=(8,4));ax.barh(labels,np.where(np.isfinite(values),values,np.nan));ax.axvline(0,color='k');ax.set(xlabel='Within-dataset NLL improvement (%)');save(14,'Descriptive within-dataset relative effects',fig,'상태·Q사건·평가표본이 달라 절대성능이나 데이터우열 비교가 아니다. 무한대 값은 표에서 확인한다.')
 effects=pd.read_csv(run/'match_effects.csv');fig,axes=plt.subplots(1,3,figsize=(12,4))
 for ax,key in zip(axes,['stroke_nll','crps','winner_brier']):
  for name in ['C-L','D-L']:
   q=effects[(effects.model==name)&(effects.objective=='equal')&(effects.metric==key)].sort_values('match');ax.plot(np.arange(len(q)),q.delta,marker='o',label=name)
  ax.axhline(0,color='k');ax.set(xlabel='Test match',ylabel='Model minus Natural',title=key);ax.legend()
 save(15,'Match-level effects and uncertainty',fig,'paired95%구간과 sign permutation은 paired_statistics.csv에 보존했다. 선수 반복은 추가 의존성이다.')
 miss=pd.read_csv(run/'quality/missing_by_rally_length.csv');fig,ax=plt.subplots(figsize=(7,4));ax.bar(miss.length_group,miss.complete_pair);ax.set(xlabel='Rally length bin',ylabel='Completely observed fraction');save(16,'Continuous-history availability',fig,'전체 운동학 행수와 처음부터 연속인 랠리 수를 구분했다. 완전 표본은13랠리/6경기다.')
 dump(run/'FIGURES.json',catalog);(run/'FIGURES.md').write_text('# 연구19 그림\n\n'+'\n\n'.join(f"{r['n']}. **{r['title']}** — {r['note']}\n\n![{r['title']}]({r['png']})\n\n[PDF]({r['pdf']})" for r in catalog))

def reports(run):
 topic=ROOT/'19_bfmd_fatigue_validation';rel='results/runs/'+run.name;summary=pd.read_csv(run/'oof_summary.csv');eq=summary[summary.objective=='equal'];case=pd.read_csv(run/'complete_case/oof_summary.csv');case=case[case.objective=='equal'];pair=pd.read_csv(run/'paired_statistics.csv');contrast=pd.read_csv(run/'cost_contrasts.csv');kin=pd.read_csv(run/'kinematic/summary.csv');kp=pd.read_csv(run/'kinematic/paired.csv');state=pd.read_csv(run/'diagnostics/state_degeneracy.csv');jac=pd.read_csv(run/'diagnostics/jacobian.csv');counts=json.loads((run/'quality/counts.json').read_text());cols=['model','n_strokes','n_rallies','stroke_nll','joint_nll','stroke_brier','crps','winner_brier']
 scope='12경기·원11,301타구 중 QC 통과10,989타구/1,028랠리. 주 평가7,542타구·822랠리. 완전 이력만은13랠리·6경기·79전체타구·38예측타구다. 결측 보완 전체표본과 완전표본을 각각 독립 재피팅했다.'
 limit='BFMD에는 원16구획 착지 history가 없어 공통 상태를 직전3개 구종+현재 구종, Q를 다음 구종으로 바꿨다. B는 원 lookup의 공간 평균 사영이며 직접 공간 lookup은 unavailable이다. 원 M3 계수/정규화/스윙을 보존했고 기존 비용 보정의 BFMD 노출을 독립 생리검증으로 취급하지 않는다. 프레임 스윙시간 배분과 원 주석의 온라인 인과성은 실측 사실이 아니다.'
 links=f'[실제 OOF]({rel}/oof_summary.csv) · [동결 파라미터]({rel}/frozen_parameters.csv) · [경기별 CI/검정]({rel}/paired_statistics.csv) · [MC]({rel}/mc_precision.csv) · [그림16종 PNG/PDF]({rel}/FIGURES.md)'
 commands='\n'.join(['    python 19_bfmd_fatigue_validation/code/download_raw.py --dest RAW19','    python 19_bfmd_fatigue_validation/code/data.py --raw RAW19 --out '+rel,'    python 19_bfmd_fatigue_validation/code/fit.py --fold 0','    # fold 0..5 각각 실행; 완료 후보는 캐시 재사용','    python 19_bfmd_fatigue_validation/code/complete_case.py --fold 0','    # 완전 표본도 fold 0..5','    python 19_bfmd_fatigue_validation/code/recover_summary.py','    python 19_bfmd_fatigue_validation/code/verify.py','    python 19_bfmd_fatigue_validation/code/test_research19.py -v'])
 findings='전체 표본 C-L의 NLL은0.379660으로 Natural0.378359보다 높다. 차이+0.001301의 경기 paired95%구간은[-0.001159,0.004552]다. C-L의 작은 CRPS 개선(-0.004077)도 구간[-0.029605,0.024516]이0을 포함한다. D-L은 주요 지표가 개선되지 않았다. C-C/D-C는 일부 성공 전이에0확률을 줘 시험NLL이∞다. B-C의 매우 작은 CRPS 차이는 별도 기록하며 실제 궤적 정보의 이득으로 해석하지 않는다. 완전13랠리의 일부 개선은 표본 선택·작은 경기수와 함께 해석해야 한다.'
 docs={}
 docs['DATA_AUDIT.md']='# BFMD 데이터 감사\n\n'+scope+'\n\n'+limit+'\n\n'+table(pd.DataFrame([counts]).drop(columns=['unavailable','common_state_limitation']).T.reset_index().rename(columns={'index':'항목',0:'값'}))+f'\n[랠리 연속성]({rel}/rally_audit.csv) · [승자 복원]({rel}/winner_label_audit.csv) · [원주석84파일 해시]({rel}/quality/raw_inputs.json)\n\n원08의19,922선수행·중간14,088행·완전T7,444행·완전적분7,206행을 재확인했다. 누락 프레임은 비용0이 아니다. null 승자는 점수 한쪽만 정확히1증가한 경우만 복원했다. 초기0개라는 수치는 승자 복원 전 집계이며 COUNT_CORRECTION.json에서13개로 정정했다. 마지막 타구/승자는 관측되지만 실패 운동 요구량과 종료 이후 outgoing 운동시간은 계측되지 않았다. bbox 하단중심, pose presence, 선수A/B, 코트·점프 QC를 유지했다.'
 docs['MODEL_DEFINITION.md']=r'''# 유지한 모형

\(E'=Ee^{-c/E_0}\), \(S_{max}=S_0E/E_0\),
\(\dot S=-[P-P_c]_+ +[P_c-P]_+(1-S/S_{max})\).
두 선수는 독립 상태이며 첫 타구에서 E0/S0로 초기화한다. 첫3타 이력도 포함한다. S=0 자체로 패배시키지 않는다. 원18 scalar를 재사용했다.

Logistic: h=1-S/S0, e=sigmoid(a+beta_e h_H), f=sigmoid(b+beta_f h_R), L=e,W=(1-e)f,Q=(1-e)(1-f)q0/sum(q0). 학습 방문에서 평균L/W를 보존하도록 절편을 이분법으로 결정한다.

Additional: L=L0,Q=q0*r,W=1-L-sum(Q). Calibrated: b=q0/mean_train(r),Q=b*r,W=1-L-sum(Q), sum(b)<=1-L0 제약. 음수확률 clipping/재정규화는 하지 않았다.

B/C는 원연구의 [c-Pc*dt]+<=S_R 판정을 유지한다. D는 시간별 소모·회복·감소하는 상한과 raw shortfall을 계산한다. gross demand<=초기S를 필요충분조건으로 쓰지 않는다. 평균 일률의 전구간 판정은 별도 민감도다. 미래는 학습 경기 joint tuple(시간,양선수비용,파형)에서 생성하며 성공하면 같은 수행가능 donor 조건부분포를 사용한다. 실제 다음 운동은 입력하지 않는다. 성공 donor를 실패 요구량에 적용한 선택 편향은 남는다.
'''+ '\n'+limit+f'\n\n[판정/고정PR33전달]({rel}/diagnostics/physical_and_transfer.csv) · [적분 수렴]({rel}/diagnostics/integration_precision.csv)'
 docs['COST_RECONSTRUCTION.md']=r'''# 비용 재구성

\[c_{p,n}=\frac{19.985}{2.117928286058064}(L+0X_v+X_++0.25X_-+0.6234X_{curve})+c_{shot}1_{p=H}.\]

원11 beta=(0,1,.25,.6234),v0=3.0492896829408895,정규화·8종스윙을 보존했다. X±는 접선 가감속*속력/g의 적분, Xcurve는 (sqrt(1+(a_n/g)^2)-1)*속력의 적분이다. 스윙은 한 번만 더하며 서비스는 기존8종 평균 스윙의 명시적 prefix proxy다.

B는 원2,097,152행 lookup을 구종·역할에 공간 평균했다. C는 과거 코트 sample,3Hz one-sided exponential 위치 필터,backward 차분의 궤적이다. 원자료 추정 자체가 온라인 인과적으로 생성됐는지는 미검증이다. 예전 양방향bw3 값은 사후 비교용이다.

D는 프레임 비용 합이C와 같고 P=delta_cost/delta_time이다. 스윙은 첫3개30fps프레임(더 짧으면 전체)에 배분한 가정이며 전이 균등 배분/8시간bin 민감도를 별도로 실행했다. C의 평균일률 분모는 실제 전체 전이시간이며 이동시간만 나누어 전체시간에 적용하지 않았다.

결측은 train-only joint donor로 보완하고 알려진 전체시간에 총비용 보존 resampling했다. 한 선수만 결측이면 관측된 다른 선수 값을 보존한다. 주 donor4,민감도8/16이다. history/current/next-shot fallback을 사용하며 미관측상태 보정 방문은 최대8개 deterministic train visits다. 원 공간계수·정규화의 과거 BFMD 노출은 남고 train-only Gamma 비용전달 대조를 별도로 제공한다.
'''+f'\n[전이]({rel}/events.parquet) · [전체파형]({rel}/frame_costs.npz) · [C/D 총량검사]({rel}/sensitivity/equal_total_cost_checks.csv) · [가정민감도]({rel}/sensitivity/input_assumptions.csv)'
 docs['FITTING_METHOD.md']='# 피팅 방법\n\n'+scope+'\n\n외부6fold(2경기씩)/내부2fold, 완전표본6경기 leave-one-match-out/내부2fold다. BFMD 자체WLQ(alpha3/10/30/100)와 ShuttleSet pseudo-count0/10/50을 내부 NLL로 비교했다. 연도 중복을 검사했고 공통WLQ는 같은fold 모든모형에 공유했다. 외부시험으로 donor/절편/회귀변환을 학습하지 않았다.\n\nLogistic5개/Additional·Calibrated3개를 비용별·목적별 독립 피팅했다. log factor[-6.907755,9.210341],beta[0,30],DE24iteration×2restart/popsize6,Powell120평가,경계해범위확장DE12iteration과 null/원18 warm start를 포함한다. 전역수렴을 주장하지 않으며 optimizer budget 종료를 보존했다. NLL·CRPS·Brier·동일비중정규화 목적을 각각 탐색했다. 탐색MC64/내부fold최대128시작,외부equal2048×3seed,다른목적256MC다. finite ensemble의 fair CRPS/Brier와 common random numbers를 사용했다.\n\n전체 외부학습으로 donor/보정을 재구성하면 Calibrated feasible set이 변할 수 있다. 학습만으로 유효성을 다시 검사하고 내부순서의 다음 유효후보를 고른 뒤 FROZEN을 확정했다. 시험점수는 사용하지 않는다. 실제 미래 궤적/시간은 입력하지 않고 다음구종·종료·운동donor를 자유 생성한다. Bellman은 수행하지 않았다.\n\n'+commands
 docs['FITTING_RESULTS.md']='# 피팅 결과\n\n'+findings+'\n\n## 결측 보완 전체표본\n\n'+table(eq,cols)+'\n## 독립 완전표본\n\n'+table(case,cols)+'\n## 모든 목적\n\n'+table(summary,['model','objective','stroke_nll','crps','winner_brier'])+'\n'+links+'\n\n∞는 실제 성공에0확률을 준 결과다. likelihood floor로 숨기지 않았다. 명목95%구간과 permutation은 다중 탐색·선수 반복까지 해결한 확증 검정이 아니다.'
 docs['KINEMATIC_VALIDATION.md']='# 운동학적 수행 검증\n\n과거운동→현재E/S→다음관측 speed95/accel95/brake95/거리/시간 순서를 유지했다. 기준은 선수·현재 양선수위치·역할·구종/history·타수·경과시간의Ridge이며 동일구조에 E/E0,S/S0,S/Smax,cap-zero만 추가했다. alpha(.1,1,10,100)는 학습 내부에서 고르고 양쪽에 동일하게 사용했다. imputer/scaler/계수/vocabulary를 보존했다. 관측speed가 있는 공통 운동학 표본을 사용해 추적선택 편향이 남는다. prospective는 현재정보만,post-hoc은 실제거리/시간을 추가하며 시간자체를 시간예측 입력에 넣지 않는다. 후자는 매개·사후 선택 편향 가능성이 있다.\n\n'+table(kin[(kin.model=='C-L')&~kin.posthoc],['target','fatigue','n','rmse','mae','oof_r2'])+'\n'+table(kp[(kp.model=='C-L')&~kp.posthoc],['target','delta','lo95','hi95','permutation_p'])+f'\n[전체9모형]({rel}/kinematic/summary.csv) · [보조물리피팅]({rel}/kinematic/aux_summary.csv) · [종료예측교차평가]({rel}/kinematic/aux_ending.csv)\n\n보조실험은 종료Logistic beta를 학습에서 동결하고 물리3개를 speed95/accel95의Ridge 예측손실 또는 종료와 공동목적으로 재피팅했다. Ridge는 관측연결함수이며 새 종료구조가 아니다. 각aux_fold에 profile/Jacobian/link계수를 보존했다. 실제 관측속력/가속도를 최대능력·실측 체력으로 간주하지 않는다.'
 docs['IDENTIFIABILITY_REPORT.md']='# 식별 가능성\n\n'+table(jac.groupby('model',as_index=False).agg(median_condition=('condition','median'),min_rank=('rank','min')))+'\n'+table(state.groupby('model',as_index=False)[['S_zero','S_cap','D_zero','P_above_CP','mean_abs_WLQ_change','successful_motion_infeasible']].mean())+f'\n[profile]({rel}/diagnostics/profile.csv) · [Jacobian]({rel}/diagnostics/jacobian.csv) · [근최적범위]({rel}/diagnostics/near_optimal_ranges.csv) · [합성복원]({rel}/synthetic/summary.csv)\n\nJacobian은 log물리/선형beta좌표이며 제약경계 미분불가NA를 남겼다. rank기준은 최대특이값의1e-8이다. profile은 다른좌표를 제한예산으로 재최적화한 결과이며 전역최적하한은 아니다. 합성은B/C/D×active/near-null×2seed,각400완전종료랠리다. 생성과 복원은 같은 원학습 보정법칙을 공유하며 합성 방문으로 그 법칙을 다시 적합하지 않았다. 물리값·상태·확률 복원오차를 구분했다. 운동학/공동 보조 profile/Jacobian도 저장했다. 비용단위의 재척도화와 관측연결 nuisance가 있어 국소rank만으로 생리학적 용량/CP를 식별했다고 할 수 없다.'
 controls=pd.read_csv(run/'kinematic/task_controls/summary.csv');cpair=pd.read_csv(run/'kinematic/task_controls/paired.csv')
 motion='\n\n## 직전 운동과 이동 과제를 더 통제한 별도 민감도\n\n직전 구간 속력·가속·감속, 이전 위치에서 현재 위치까지의 평균속도 성분을 prospective 기준에 추가했다. post-hoc에는 실제 끝 위치와 이동 방향 성분도 추가했다. 본래 예측은 보존하고 별도 파일로 실행했다.\n\n'+table(controls[controls.target=='speed95'])+'\n'+table(cpair[cpair.target=='speed95'])+f'\n[전체 통제 결과]({rel}/kinematic/task_controls/summary.csv)\n\n속력의 자원 추가 이득은 직전 운동 통제 후 더 작아지고, 실제 끝 위치·방향까지 통제하면 구간이0을 포함한다. 단순히 체력이 수행능력을 직접 측정·설명한다고 결론내리지 않는다. 구간은 타구가중 효과의 경기 bootstrap,permutation은 경기평균 효과의 부호반전으로 가중 정의가 다르다.'
 docs['KINEMATIC_VALIDATION.md']+=motion
 aj=[]
 for p in (run/'kinematic').glob('aux_fold*/jacobian.csv'):
  q=pd.read_csv(p);q['fold']=p.parent.name;aj.append(q)
 aj=pd.concat(aj,ignore_index=True);docs['IDENTIFIABILITY_REPORT.md']+='\n\n## 운동학 관측연결의 국소 식별 진단\n\n'+table(aj.groupby(['fit','target'],as_index=False).agg(median_condition=('condition','median'),median_rank=('rank','median')))+'\n관측회귀를 학습에서 다시 적합한 예측 Jacobian이다. 규제와 nuisance 관측연결을 조건으로 하며 종료모형의 Jacobian과 척도·차원이 달라 condition 숫자만으로 식별성 향상을 단정하지 않는다.\n'
 docs['DATASET_LIMITATION_REPORT.md']='# 데이터셋 한계\n\n'+scope+'\n\n'+limit+'\n\n'+findings+'\n\n'+table(contrast,['contrast','link','metric','delta','lo95','hi95','permutation_p'])+f'\n[추적품질]({rel}/sensitivity/quality_strata.csv) · [신규선수하위군]({rel}/sensitivity/player_generalization.csv) · [정밀도근사]({rel}/sensitivity/precision_limits.csv) · [ShuttleSet12경기평가재표집]({rel}/sensitivity/shuttleset_12match_evaluation.csv)\n\n12경기 재표집은 기존15시험경기 중 평가12개를 추출한 보조분석이며12경기로 재학습한 비교가 아니다. 학습규모 감소효과는 분리되지 않았다. 완전13랠리는 짧은 랠리에 치우친 선택표본이며 전표본은 이력 보완에 의존한다. 긴/고강도 운동의 결측,미분/코트갱신오차,실패요구량 부재가 남는다. 경기 bootstrap만으로 충분한 검정력을 보장하지 않으며 선수 반복도 있다. 한 결과로 데이터셋 또는 체력모형 단독원인을 확정하지 않는다.'
 answers=[('연속 이력은 충분한가',scope),('C가 B보다 우수한가','직접paired 비교는 cost_contrasts.csv를 따른다. 이 비교는 공간사영B에 대한 것이며 원16구획lookup 직접비교가 아니다.'),('D가 C보다 우수한가','동일 총비용에서의 차이와 swing/donor/시간해상도 민감도를 함께 본다. 전체표본에서 일관된 추가이득은 확인되지 않았다.'),('비활성화가 재발하는가','S=0/상한접촉/D=0/P>Pc/WLQ변화의 실제 비율을 state_degeneracy.csv에 기록했다.'),('식별성이 개선되는가','종료·운동학 profile/Jacobian/합성복원은 공개했으나 적합오차 감소만으로 물리3개 식별을 주장하지 않는다.'),('수행 능력과 관련되는가','같은 회귀구조에 이전 자원만 추가한OOF를 평가했다. 단순상관 또는 관측속력을 최대능력으로 해석하지 않는다.'),('종료보다 운동학에서 뚜렷한가','각각의 경기paired구간·부호를 비교한다. 다른 지표의 절대크기를 직접비교하지 않는다.'),('대표비용/시간보다 유용한가','대표·일정비용/일률·조건부donor·train-onlyGamma를 전체물리재피팅과 물리척도고정/beta재피팅으로 구분했다.'),('어떤 구조가 적합한가','내부선택 후 외부결과를 모두 공개하며 시험최저값으로 새대표를 재선택하지 않는다. Calibrated의0확률실패는 중요한제약이다.'),('ShuttleSet 부진이 데이터부족 때문인가','상태변경·고정비용의과거BFMD노출·13완전랠리 때문에 단독원인을 확정할 수 없다.'),('검정력이 충분한가','12경기/완전6경기와 선수반복은 작은효과 확인·배제를 제한한다. precision_limits는 사후정밀도근사이며 충분성보장이 아니다.'),('다음 연구는 무엇인가','완전 연속궤적·실패운동요구량·독립경기 사전검증을 우선한다. 현자료만으로 방정식/비용/연결 중 하나의 교체를 확정하지 않는다.')]
 evidence={
 2:'동일 equal 목적의 C-L−B-L: NLL −0.001314, 경기 paired 95%구간 [−0.003514,0.000883]; CRPS −0.008620 [−0.040781,0.025005]. 두 구간 모두 0을 포함해 실제 궤적 비용의 일관된 우위를 확인하지 못했다. B는 공간 사영 대조군이므로 원16구획 직접 lookup보다 우수하다는 검증도 아니다.',
 3:'D-L−C-L: NLL +0.000702 [−0.002869,0.004020], CRPS +0.016269 [−0.013136,0.050095]. 평균 일률보다 프레임 일률이 안정적으로 우수하다는 근거가 없다. 총비용 동일성은 별도로 확인했다.',
 4:'일부 퇴화가 재발했다. 타구수 가중 평균에서 C-L은 S 상한접촉 66.1%, S=0 36.8%이고 D-L은 각각 62.8%,13.0%다. Additional의 무소모 비율은 B 98.8%,C 96.6%,D 97.6%다. 다만 추가 종료 W가 완전히 0인 것은 아니며 fold별 평균 최대는 약0.008이다. 상한 자체가 0에 가까우면 소진·상한접촉이 겹칠 수 있으므로 서로 배타적 비율로 읽지 않는다.',
 5:'종료 Jacobian의 C-L median condition은 약6.58e19, D-L은5.13e19로 매우 크고 rank는 fold별3~5다. 합성 active 조건에서도 정규화 E 복원 RMSE가0.293~0.549인데 확률 RMSE는0.00373~0.00598이었다. 유사한 확률 예측이 물리 상태·파라미터 복원을 보장하지 않는다. 보조 운동학/공동 피팅의 국소 rank는 대체로3이지만 nuisance 관측연결과 규제에 조건부이므로 생리학적 식별성 개선을 입증했다고 할 수 없다.',
 6:'C-L 자원을 추가한 prospective 속력 RMSE는1.930→1.919m/s, MSE 차이 −0.0430 [−0.0635,−0.0224]였다. 직전 운동 통제 후1.890→1.887, 경기 permutation p=0.0576으로 약해졌고 끝 위치·방향 사후 통제 후1.527→1.525, 차이 구간은0을 포함했다. 제한된 예측 연관은 있지만 최대 수행능력 또는 피로 인과효과를 확인한 결과는 아니다.',
 7:'기본 운동학 예측에서는 작은 개선이 나타났지만 종료 예측 C-L−Natural NLL +0.001301 [−0.001159,0.004552], CRPS −0.004077 [−0.029605,0.024516]은 개선을 확증하지 못했다. 운동학 이득도 직전 운동 통제에 민감하므로 종료 연결 문제만으로 원인을 단정하지 않는다.',
 8:'NLL로 독립 재피팅한 C-L NLL은0.378806이었다. 대표비용0.378741, 일정비용0.378825, 일정일률0.378576으로 실제 이력의 일관된 우위가 없다. 전체 재피팅 ablation도 full0.378496, 장기만0.378544, 단기만0.378547, 누적비용0.378549로 차이가 작다. 물리척도 고정 실험은 별도 열이며 이 NLL 진단을 주 equal 목적 비교와 혼합하지 않는다.',
 9:'전체표본에서 C/D가 Natural보다 안정적으로 좋은 종료구조를 확정하지 못했다. C-C/D-C equal 선택은 시험 타구 NLL이 각각15건/8건 무한대로, 확률 0 지지가 중요한 취약점이다. 작은 B-C CRPS 개선은 다중 탐색과 작은 절대차를 고려해야 하며 실제 궤적의 정보 이득도 아니다. 외부 시험 최저값으로 새 대표모형을 선택하지 않는다.',
 10:'판정 유보다. 실제 운동학을 추가해도 종료 예측의 일관된 개선은 없었으나, 공통 상태 변경, 고정 비용 보정의 과거 BFMD 노출, 완전13랠리와 대부분 결측 보완 이력 때문에 데이터셋·방정식·확률연결 중 어느 하나를 단독 원인으로 확정할 수 없다.',
 11:'충분하다고 볼 수 없다. C-L equal의 사후 80% MDE 근사는 NLL 약0.00510, CRPS 약0.0462이며 관측 차이의 절대값보다 크다. 이는 경기독립을 가정한 정밀도 근사로 선수 반복·다중 탐색을 해결한 사전 power 검증이 아니다. 작은 효과의 존재도 부재도 확정하지 못한다.',
 12:'완전한 양선수 연속궤적과 실패 운동 요구량을 확보하고, 위치 추정·미분 오차를 독립 계측으로 검증한 뒤 별도 경기에서 사전 등록한 평가를 우선한다. 종료 연결과 운동학 관측연결을 구분하고 선수 분리 일반화를 확인한다. 현 결과만으로 새 방정식이나 Bellman 전략 최적화로 넘어갈 근거를 확정하지 않는다.'}
 answers=[(a,evidence.get(i,b)) for i,(a,b) in enumerate(answers,1)]
 docs['FINAL_ANSWERS.md']='# 핵심12질문\n\n'+'\n\n'.join(f'## {i}. {a}\n\n{b}' for i,(a,b) in enumerate(answers,1))
 docs['REPORT.md']='# 연구19: BFMD 실제 운동학과 Critical Power\n\n## 1. 원인 / 하는 이유 / 개요\n\n동일 체력방정식과 종료구조에서 운동정보 수준을 바꾸고 모든 파라미터를 다시 피팅하여 연구18 부진의 원인을 검토했다.\n\n'+scope+'\n\n'+limit+'\n\n## 2. 과정\n\n84주석 해시를 고정하고 단방향 운동학을 재구성했다. 주9모형×4목적×6fold 및 완전표본의 동일432개 목적별 선택을 수행했다. 운동학/공동피팅·대표비용·ablation·합성·profile/Jacobian·MC/경기불확실성을 별도 검증했다. 연결해제 후 원격Actions의6개fold 산출물을 재사용했다.\n\n'+commands+'\n\n## 3. 결과\n\n'+findings+'\n\n'+table(eq,cols)+'\n독립 완전표본:\n\n'+table(case,cols)+'\n'+links+'\n\n[데이터](DATA_AUDIT.md) · [모형](MODEL_DEFINITION.md) · [비용](COST_RECONSTRUCTION.md) · [피팅](FITTING_RESULTS.md) · [운동학](KINEMATIC_VALIDATION.md) · [식별](IDENTIFIABILITY_REPORT.md) · [한계](DATASET_LIMITATION_REPORT.md) · [12질문](FINAL_ANSWERS.md)\n\n실측 생리 체력·피로 인과효과·실전승률 향상·Bellman 전략을 검증한 결과가 아니다. 제약위반·∞손실·optimizer예산종료를 보존했다. 최종검사/해시는 RUN.json과검증파일을 따른다.'
 docs['REPORT.md']+='\n\n다음 운동 예측에서 기본 자원 추가의 속력 RMSE는 1.930→1.919m/s로 작게 개선됐다. 직전 운동을 통제하면 1.890→1.887, 실제 끝 위치·방향까지 통제하면 1.527→1.525로 약해졌다. 과거 운동 정보의 예측 연관과 실제 피로·능력 측정을 구분한다.\n'
 calibration=pd.read_csv(run/'diagnostics/calibration_preservation.csv')
 calerr=calibration[calibration.model.str.endswith('-C')][['max_group_mean_L_error','max_group_mean_W_error','max_group_mean_Q_error']].to_numpy().max()
 audit=f'\n\n학습 Calibrated 평균 WLQ의 최대 성분 오차는 {calerr:.3g}다. Additional의 평균 추가 W는 fold에 따라 최대 약0.008이며 모든 체력효과가 꺼졌다고 할 수 없다. [학습보존감사]({rel}/diagnostics/calibration_preservation.csv)와 [시험0확률 건수]({rel}/diagnostics/zero_support.csv)를 보존했다. 적분 8→64 / native→8 검사는 fold0의 동결 파라미터에서 실시한 수치 민감도이며 전체fold 검사가 아니다.\n'
 docs['FITTING_RESULTS.md']+=audit
 docs['MODEL_DEFINITION.md']+=audit
 docs['IDENTIFIABILITY_REPORT.md']+='\n\nAblation의 원 active_parameters 문자열은 일부 비활성 좌표도 포함한다. short_only에서는 E0가 비활성, recent_power에서는 S0가 소거된다. 추가 correction.json에 실효 좌표를 기록했으며 원 후보·점수·동결값을 수정하지 않았다.\n'
 docs['RESUME.md']='# 재개/검증\n\nrun: '+run.name+'\n\n원격Actions47093718038의6fold 성공결과를 재사용했다. 초기JSON직렬화/무효후보처리,전체외부학습Calibrated유효성guard,paired통계의pandas index명충돌을 수정했다. 후보/파라미터는 외부결과를 보고 재선택하지 않았다. 초기완전표본0개는 점수복원 후13개로 정정했다. 완료DONE·후보캐시를 우선사용하고 기존01~18/M3표를 변경하지 않는다.\n\n'+commands
 for name,text in docs.items():(topic/name).write_text(text+'\n',encoding='utf-8')
 dump(run/'KEY_RESULTS.json',json_safe(dict(counts=counts,main_equal=eq.to_dict('records'),complete_equal=case.to_dict('records'),caveats=limit)))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);a=ap.parse_args()
 for p in ['oof_summary.csv','complete_case/oof_summary.csv','kinematic/summary.csv','synthetic/summary.csv','sensitivity/input_assumptions.csv','controls/summary.csv']:
  if not (a.run/p).exists():raise ValueError('Missing completed result: '+p)
 figures(a.run);reports(a.run)
if __name__=='__main__':main()
