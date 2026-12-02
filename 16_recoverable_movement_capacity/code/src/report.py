"""Write documents from executed files; unavailable inference stays unavailable."""
from pathlib import Path
import json,platform,subprocess,hashlib,importlib.metadata
import pandas as pd
from data_audit import ROOT,TOPIC,KEY,write_json


def table(f):
    if f.empty:return '해당 범위의 관측 또는 계산 결과가 없습니다.'
    def cell(x):
        if pd.isna(x):return 'NA'
        if isinstance(x,float):return f'{x:.8g}'
        return str(x).replace('|','/').replace('\n',' ')
    rows=['| '+' | '.join(map(str,f.columns))+' |','| '+' | '.join(['---']*len(f.columns))+' |']
    return '\n'.join(rows+['| '+' | '.join(cell(x) for x in r)+' |' for r in f.itertuples(index=False,name=None)])


def text(name,value):
    (TOPIC/name).write_text(value.strip()+'\n',encoding='utf-8')


def report(out,p):
    rel=out.relative_to(TOPIC).as_posix();audit=json.loads((out/'data_audit.json').read_text());selection=json.loads((out/'C_selection_frozen.json').read_text());D=json.loads((out/'D_selection_frozen.json').read_text())
    metrics=pd.read_csv(out/'predictive_metrics.csv');timing=pd.read_csv(out/'failure_timing_metrics.csv');profiles=pd.read_csv(out/'parameter_profile_ranges.csv')
    paired=pd.read_csv(out/'paired_match_intervals.csv');external=pd.read_csv(out/'external_predictive_metrics.csv') if (out/'external_predictive_metrics.csv').exists() else pd.DataFrame()
    pc=pd.read_csv(out/'policy_cross_evaluation.csv') if (out/'policy_cross_evaluation.csv').exists() else pd.DataFrame()
    full=pd.read_csv(out/'full_history_cross_e2_s3.csv') if (out/'full_history_cross_e2_s3.csv').exists() else pd.DataFrame()
    bf=json.loads((out/'bfmd_terminal_summary.json').read_text()) if (out/'bfmd_terminal_summary.json').exists() else {}
    cost=json.loads((out/'cost_contract_checks.json').read_text())
    stages=[(0,'PASS_WITH_LIMITATIONS','main/PR·分할·시계·비용 재현. 과거 시험 재사용.'),
        (1,'PASS_WITH_LIMITATIONS','실제 종료 라벨·원본 CSV·BFMD 착지 주석 감사. 피로 원인 확정 라벨 없음.'),
        (2,'PASS_WITH_LIMITATIONS','거리 부하와 원 B_hat 분리. ShuttleSet 개별 X 항은 미식별.'),
        (3,'SCENARIO_ONLY','양의 회복 상한 하한·소모·회복 및 경계 구현. 생리 상태 실측 아님.'),
        (4,'BLOCKED','성공 제약 및 후보 피팅 실행. 실제 운동 한계·피로 원인·최소 요구량 식별 기준 불충족.'),
        (5,'PASS_WITH_LIMITATIONS','W/L/C 전체 우도·확률 보존·대조군 비교 완료. C 추가 예측력 미확인.'),
        (6,'SCENARIO_ONLY','E_A/E_B/S_A/S_B 격자 Bellman. 전체 세 구획은 성긴 자원 격자, 더 조밀한 격자는 축소 이력.'),
        (7,'SCENARIO_ONLY','D1 타구자 직접 효과, D_raw 리시버 중복 민감도 분리.'),
        (8,'PASS_WITH_LIMITATIONS','동결 C 하에서 D 검증. 추가 효과 채택 기준 미통과.'),
        (9,'SCENARIO_ONLY','동일 환경 교차 평가·공통 난수 Monte Carlo. 실제 인과적 승률 아님.'),
        (10,'PASS_WITH_LIMITATIONS','자료 제외 3경기 동결 예측, 파라미터·격자·순서 민감도. 새 생리학 독립 검증 없음.'),
        (11,'PASS_WITH_LIMITATIONS','코드·결과·검증·게시 기록. 원영상/원본 cache 재배포 안 함; PR/CI는 publication.json 확인.')]
    stage=pd.DataFrame(stages,columns=['stage','status','reason']);stage.to_csv(out/'stage_status.csv',index=False)
    text('MODEL_DEFINITION.md',r'''
# 모형의 정확한 정의

모든 승리 가치는 고정 선수 A 관점이다. 예측에는 이전 세 타구 수신 구획
\(i=(z_1,z_2,z_3)\), 타구 차례 \(r\), 양측 자원 \(E_A,E_B,S_A,S_B\)를 구별한다.
의도 목표는 주석되지 않았다. 주 정책 행동은 학습 지원이 있는 구종이며,
실제 다음 수신 구획은 확률변수다. 관측 도착 구획을 의도 행동으로 바꾸지 않는다.

## 비용과 단위

\[
c_L=19.985\widehat L\quad[\mathrm{J/kg}],\qquad
B=X_++0.25X_-+0.6234X_c,\quad c_S=k_SB.
\]

\[
X_+=\int\max(a_\parallel,0)v/g\,dt,\quad
X_-=\int\max(-a_\parallel,0)v/g\,dt,\quad
X_c=\int(\sqrt{1+(a_\perp/g)^2}-1)v\,dt.
\]

각 X와 B는 등가 길이 m이다. k_S=1은 용량 척도 고정이다. S도 같은 대리 단위를
사용하며 PCr/ATP/기계적 W′의 J라고 부르지 않는다. 원 M3는
\(19.985(L+B)/2.117928286058064\)다. **M3−M0를 c_S로 쓰지 않는다.**
동결 전달모형은 B 전체를 직접 예측하므로 ShuttleSet 개별 X 항은 복원되지 않는다.
라켓 스윙 비용은 이동과 따로 기록하고 현 타구자의 E에서 한 번만 차감한다.
서비스 등 전달모형 미지원 도입부의 B는 외삽이며 추가 불확실성이다.

## 자원 갱신과 시간 순서

\[
E'=\max(0,E-c_{\rm shot}-c_L),\quad
S_{\max}(E)=S_0[f+(1-f)E/E_0],\quad f=0.25.
\]

리시버는 현재 S와 해당 이동의 요구량을 먼저 비교한다. \(c_S\le S\)이면 가능하며
등호를 실패로 처리하지 않는다. S=0도 요구량 0을 허용한다. E=0 자체의 패배는 없다.
양의 f 때문에 E=0에서 단기 회복 상한을 0으로 만들어 기존 강제 소진을 재현하지 않는다.

\[
S_{\rm spent}=\min\{S_{\max}(E'),\max(0,S-c_S)\},\quad
S'=S_{\max}(E')-[S_{\max}(E')-S_{\rm spent}]e^{-\rho\Delta t/\tau}.
\]

주 모형은 ρ=1인 이산 부하-회복 순서다. 추가 시나리오는 Smax=S0[f+(1−f)(E/E0)^p]의 p=.5/2도 비교했다.
이는 기본 피팅의 p=1을 바꾸지 않는다. 미래 회복으로 현재 실패를 취소하지 않는다.
회복 없는 대조군은 ρ=0, 일정 용량 대조군은 매 이동 S=S0,
장기 결합을 뺀 회복 대조군은 Smax=S0다. 강도 의존 회복은
\(\rho(I)=1/(1+I/I_*)\)의 명시적 시나리오로만 취급한다.
`continuous_capacity.py`는 상수 강도에서 소모와 회복을 동시에 적분하는 보조 해를 제공한다.
실패 후 관측 경로를 끝까지 재생하는 clipping은 모순 진단용 teacher forcing이며 성공 시뮬레이션이 아니다.

현 타구자는 이미 타격했다. 타구 후 준비 이동 부족만으로 현 타구를 실점시키지 않는다.
준비 부하를 S에서 차감하되 모자란 부분은 clipping하므로 준비 위치의 실제 변화까지
완전히 복원한 기전은 아니다. 이 근사는 별도의 제한이다.

## C와 D의 확률 kernel

\[
W_0+L_0+\sum_jQ_{0j}=1,\quad
r_j=\mathbb 1[c_{{\rm req},j}\le S_R],
\]
\[
Q_{Cj}=Q_{0j}r_j,\quad W_C=W_0+\sum_jQ_{0j}(1-r_j),\quad L_C=L_0.
\]

실패 요구량 미관측 시 학습 성공 구간에서 선택한 공동 donor (부하·시간·구획)를 적분한다.
각 donor에서는 결정론적 경계를 유지한다. 이 donor 분포는 실제 실패의 물리적 최소 요구량
분포로 검증되지 않았다. 평균 donor만 사용한 정책을 별도 민감도로 계산한다.

D1은 \(T=W_0+L_0\), \(d_H=1-E_H/E_0\)에 대해
\[
W_B=T\operatorname{sigmoid}(\log(W_0/L_0)-\beta d_H),\quad
L_B=T-W_B,\quad Q_B=Q_0
\]
를 만든 뒤 동일한 수신 제한을 적용한다. β=0도 후보이며 C를 먼저 동결한다.
D_raw는 \(+\gamma d_R\)를 추가한 중복 가능성 진단이다. 주 D1의 γ는 0이다.
문헌 스매시 속도/정확도 감소를 β나 실책확률 증가율로 환산하지 않았다.

기존 평균 피로가 포함된 기준 확률에 제한을 더한 C_raw/D_raw는 구조적 시나리오다.
\(\bar r\)가 주어지면 \(Q_b=Q_{obs}/\bar r\),
\(W_b=W_{obs}-Q_{obs}(1-\bar r)/\bar r\)가 같은 관측 확률을 생성할 수 있다.
이 보정군을 계산해 기준 자연 득점과 용량 부족의 분리가 비식별적임을 보였다.
음의 W_b를 허용하는 보정은 제외한다. 유연한 C_joint를 유일하게 피팅했다고 주장하지 않는다.

## Bellman

\[
V_A(X)=\begin{cases}
\max_a[W(X,a)+\sum_jQ_j(X,a)V_A(X'_j)],&r=A,\\
\sum_a\pi_B(a|i)[L(X,a)+\sum_jQ_j(X,a)V_A(X'_j)],&r=B.
\end{cases}
\]

회복 때문에 순환하므로 예산 단조 순서 DP를 쓰지 않고 value iteration을 사용한다.
자원 상태는 선수별 (E,S/Smax) 격자이며 양선수의 4차원 선형 보간을 16개 공동
전이 확률로 표현한다. 임계 가능 여부는 보간 전에 검사한다. grid Monte Carlo와
해석적 소규모 해를 비교한다. 최대 타수는 검열이며 승패로 강제 배분하지 않는다.
첫 관측 타구부터 실제 앞 세 타구 부하를 지불한 상태를 시작 격자에 투영한다.
세 구획 전체 해와 더 조밀한 자원 격자의 짧은 이력 해를 구별해 보고한다.
''')
    text('FITTING_METHOD.md',r'''
# 피팅과 자료 분리

경기 단위 기존 train/validation/test를 유지한다. 시험은 과거 연구에서 이미 사용한
역사적 재사용 시험이다. 초기 E0/S0는 랠리마다 동일하며 승자나 종료 시점으로 조정하지 않는다.
τ도 전체 공통 후보다. 비용 전달계수와 기존 확률 checkpoint는 동결했다.

192개 후보는 static/no_recovery/recovery/long_short 4종 × E0 3값 × S0 4값 × τ 4값이다.
E0/S0의 척도는 학습 경기 선수별 랠리 누적 이동부하/운동학 부하의 95백분위로만 정한다.
이는 생리학적 최대 체력 측정이 아니다. kS=1을 고정해 kS와 S0의 배율 비식별성을 제거한다.

관측된 성공 이동에서 margin=S−B_obs를 검사한다. 학습 false infeasible≤1%를 후보
제약으로 사전 지정했다. 선택된 후보의 실제 오판율은 별도 표에 기록한다.
실제 피로 원인이 확인된 실패 라벨이 없으므로 Winner 전체에 음의 margin 제약을 부과하지 않는다.
따라서 제안된 L_failure의 확정 양성 표본 가중합은 비어 있다. 이 한계는 분석 실패를 숨기기 위한 보정이 아니다.

\[
L_{NLL}=-\sum_U\log W_C-\sum_L\log L_C-\sum_C\log\sum_jQ_{Cj}.
\]

실제 다음 구획이 유효한 표본에서는 Q_C,j의 joint likelihood도 보조 지표로 계산할 수 있다.
모호한 M/X는 전체 감사에 보존하고 주 피팅에서 제외한다. 확률 0을 큰 floor로 가리지 않는다.
0확률 성공 후보는 무한 NLL로 남긴다. 관측된 성공의 B_obs와 잠재 요구량 donor를
구별하며 donor는 성공 구간에서의 조건부 수행량 분포라는 제한을 유지한다.

학습 성공 제약을 통과한 후보 중 검증 NLL 최소, 학습 NLL, 사전 순서로 결정론적 tie-break한다.
경기 bootstrap 500회 95% 상한<0이면서 검증 log loss≥0.001 개선해야 추가 효과를 채택한다.
Bellman 승률은 피팅에 전혀 사용하지 않는다. C 선택을 기록한 후 D의 β 후보를 평가한다.
β의 작은 검증 개선도 채택 기준을 통과하지 못하면 실증 효과로 채택하지 않는다.

표의 near-optimal 범위는 검증 loss 최솟값+0.001 내 후보 집합이다. 신뢰구간이 아니다.
E0/S0/τ의 생리학적 신뢰구간을 산출할 자료가 없다. 알려진 파라미터를 갖는 합성
사례에서는 성공/실패 경계 복원 코드를 검증하되 실제 경기 검증으로 바꾸어 표현하지 않는다.

BFMD의 수동 bounce 프레임은 마지막 타격→착지 시간을 제공한다. 수신 위치·도달 높이·
초기 속도·반응·라켓 reach가 확정되지 않아 착지 지향 proxy는 별도 민감도다.
실제 수행한 추적 변위를 필요한 이동거리라고 쓰지 않는다. BFMD 전체는 기존 비용 전달
개발/검증에 이미 쓰였으므로 새 독립 생리학 검증 자료로 세지 않는다.
''')
    text('DATA_AUDIT.md',f'''
# 데이터 감사

기준 main `{p['base_commit']}`. PR 상태·head/merge SHA와 본문은
[{rel}/pr_dependency_audit.json]({rel}/pr_dependency_audit.json)에 고정했다.
PR #24까지 main에 병합됐고 #22는 미병합이었다. 팀원의 브랜치를 변경하지 않았다.

기존 분석: {audit['n_matches']}경기, {audit['n_rallies']}랠리, {audit['n_strokes']}타구.
30fps 73경기, 25fps 17경기, 약29.97fps 1경기. 기존46개 제외 랠리 규칙을 재사용했다.
이 분석은 원본 전체가 아닌 엘리트 QF/SF/F 부분집합이다. 원본 set CSV 248개는 별도로
다운로드해 고정 Git blob SHA를 확인하고 실제 raw lose_reason/컬럼 전체를 집계했다.

{table(pd.DataFrame(audit['terminal_reason_raw'].items(),columns=['원본 종료 라벨','n']))}

원본 경기 중 기존 모델의 분석 대상에 없는 조별리그 3경기를 찾아 계수 동결 상태로 평가했다.
전체 source-release 분포와 엘리트 분석 분포를 같은 모집단처럼 합치지 않았다.
원본 source manifest, 컬럼별 관측가능성 및 중복 video 표는 본 run에 포함한다.

기존 M0 유효 랠리 incoming 비용 재현 최대 오차: {max(cost['M0_incoming_max_absolute_error'].values()):.3g} J/kg.
결측 좌표가 있는 기존 제외 랠리는 새로 정상 관측으로 채우지 않았다.
M0/M3 전체표는 재계산하지 않았으며 해시와 각각2,097,152행의 기존 계약을 보존한다.
''')
    text('TERMINAL_EVENT_AUDIT.md',f'''
# 종료·수신 사건 감사

{table(pd.DataFrame(audit['classes'].items(),columns=['class','n']))}

C는 다음 기록 타구가 발생한 관측 수신 시도이며 전문가가 라켓 접촉을 새로 검수한 라벨은 아니다.
다음 타구가 네트·아웃이어도 현재 타구의 C로 센다. L은 현 타구자 패배와
네트·아웃·반칙 라벨이 일치한 사건이다. U는 착지 득점과 현 타구자 승자가 일치한 후보다.
M은 판단 착오, X는 결측 또는 승자 방향 불일치다. 원본 착지 라벨1,830개 중5개는
승자 방향 불일치로 U에서 제외했다. 자연 실책 라벨도21개가 승자와 불일치한다.
결측12개를 더한 X는33개다. U를 피로 원인의 정답으로 사용하지 않는다.

ShuttleSet 종료 요구량·착지 프레임은 제공된 처리 자료에서 확인되지 않았다.
BFMD 원본72개 파일의 timeline/2D tracking/점수/타격을 추가로 읽었다.
새 감사 요약: `{json.dumps(bf,ensure_ascii=False)}`.
BFMD 후보도 자동 추적·추론 타격·수동 timeline의 결합이며 전문가 U1/U2 확정 분류는 아니다.
확정된 피로 원인 사건은 여전히0개다.
''')
    text('TERMINAL_DEMAND_ESTIMATION.md',r'''
# 종료 요구량: 관측과 조건부 proxy

ShuttleSet의 마지막 타구 뒤에는 다음 타구 프레임이 없다. 성공 수신의 다음 타구 간격을
실패 타구의 착지 시간으로 채우지 않았다. 가능한 다음 구획·운동량 donor는 학습 성공
구간에서만 선택하며 .1/.5/.9 분위 위치의 실제 공동 행을 사용해 부하·시간의 상관을 유지한다.
희소 문맥은 구획×구종×다음구획→구종×다음구획→구종으로 backoff한다.
이 예측 분위 범위는 물리적 하한/상한이 아니다. terminal_demand_estimates의 물리적 범위는 NA다.

BFMD에는 수동 bounce/net_hit timeline과 프레임별 셔틀·선수 box가 실제 존재한다.
마지막 inferred hit부터 해당 bounce까지의 Δt를 계산하고 bounce 부근 셔틀의 영상 좌표를
그 프레임 코트 homography로 지면에 투영한다. 공중 셔틀의 모든 점을 homography로
지면 좌표로 간주하지 않는다. 선수 box 하단중심 역시 지면 대리값이다.
점수상 마지막 타구자가 이겼고 bounce가 단식 코트의 리시버 반면에 있는 경우를 후보로 보존한다.

실제 선수의 net displacement와 현재 위치→bounce 지향 거리를 **별도 컬럼**으로 저장한다.
reach 0/.5/1m를 빼는 조건부 proxy와, 정지 출발·일정 가속으로 이 점에 도달하는
\(a=2d/\Delta t^2\), \(B_+=2d^2/(g\Delta t^2)\)를 계산한다.
이는 착지 지향 특정 운동 가정이며 모든 가능한 더 이른 공중 요격의 최소 요구량이 아니다.
초기 속도, 반응 지연, 런지/라켓 도달, 셔틀 높이와 추적 오차가 미식별이다.
이 proxy로 얻는 부족/시점 일치율은 조건부 민감도이며 실제 피로 원인 정확도가 아니다.

Cohen 이차 항력 모형을 적용하려면 초기 높이/속도·카메라 기하·항력 또는 신뢰할
추적 오차의 근거가 더 필요하다. 2D 추적이 있다는 이유만으로 유일한 3D 최소 요격을
복원했다고 주장하지 않는다. 실제 실패 시점 이후를 만들어 ±1/±2 일치율을 높이지 않는다.
''')
    text('FITTING_RESULTS.md',f'''
# 실제 실행한 피팅 결과

선택된 C 대조군: **{selection['selected_variant']}**. 모든 용량군의 검증 최소 NLL은 기준 A와 같다.
체력 소모·회복의 추가 효과 채택 기준을 통과하지 못했다. 유한한 한 최적점이 있다는
사실을 E0/S0/τ가 식별됐다는 증거로 사용하지 않는다.

{table(metrics[metrics.split.eq('test')][['model','n','log_loss','brier']])}

공통 시험 분모는 M/X 제외 후 {int(metrics[(metrics.model=='A')&(metrics.split=='test')]['n'].iloc[0]):,}타구다. 원 PR24의7,164와 다른 종료 라벨 분모를
명시하고 같은 표에서 직접 비교하지 않는다.

{table(paired[paired.split.isin(['validation','test'])][['model','split','difference_vs_A','low95','high95','adopted']])}

{table(profiles[['variant','parameter','near_optimal_min','near_optimal_max','near_optimal_candidates']])}

이 범위는 격자 허용집합이며 생리학적 신뢰구간이 아니다. τ=30~300초가 계속 허용되며,
장기 연결 C의 E0 전 범위가 남는다. 고정 단기 용량에서 E0/τ는 구조적으로 작용하지 않는다.
선택된 후보의 성공 수신 오판율은 아래와 같다.

{table(timing[timing.split.eq('test')][['model','n_success','false_infeasible','n_terminal_U']])}

단기 용량을 매우 크게 해서 과거 성공을 모두 허용하는 평탄한 해가 존재한다.
이것은 실패 시점을 설명한 성공 사례가 아니라 **운동 한계 식별 실패**다.
ShuttleSet의 확정 실패 요구량이 없으므로 실제 종료 시점 정확 일치/±1/±2는 NA다.
BFMD bounce proxy 결과는 별도 파일·보고 범위로 둔다.

{table(external)}

조별리그 3경기1,249개 공통 타구에서도 C의 추가 예측력은 없다. 이 표의 B는 동결
기존 자연 종료 F1_M0 예측 대조군이다. 과거 고정 Q 종료타구 전용 회귀와 동일한 모델이라고
바꾸어 부르지 않는다. D의 검증 β 후보는 `{D['beta']}`였으나 채택 기준을 통과하지 못했다.
''')
    text('MODEL_COMPARISON.md',f'''
# 모형·정책 비교의 범위

| 이름 | 실제 정의 | 실증 해석 |
|---|---|---|
| A | 기존 F0 자연 종료 예측 | 현 자료 기준 대조군 |
| B_existing_F1_M0 | 기존 누적 M0 특징의 동결 자연 종료 예측 | 예측 비교; 과거 종료 조건부 binary 모형과 분모 다름 |
| C_empirical 후보 | 성공 제약 + 잠재 donor W/L/C 우도 | 추가 회복 효과 미채택 |
| C_raw/C_scenario | 기존 평균 환경에 수신 제한 추가 | 중복 위험 있는 구조적 가정 |
| D1 후보 | 동결 C + H의 직접 terminal odds 효과 | 추가 효과 미채택 |
| B_hitter_scenario | β=.3, 수신 제한 없음 | 기존 B 피팅 계수라고 주장하지 않음 |
| D1_scenario | C_scenario + β=.3, γ=0 | 구조적 민감도 |
| D_raw_overlap | β=.3, γ=.3 + C | 리시버 효과 중복 진단 |

{table(pc[pc.depth.eq(1)&pc.environment.isin(['A','C_raw','D1_scenario'])][['environment','policy','value']] if len(pc) else pc)}

전체 세 구획·차례·네 자원 상태 계산:

{table(full)}

동일 비교 안에서는 시작 랠리·첫 세 타구 자원·지지 행동·경험 상대·시간/비용 donor·종료
규칙이 같다. 환경 사이에는 terminal odds와 제한만 바뀐다. common random numbers의
쌍체 차이는 paired_policy_mc.csv에 기록한다. 높은 모의 승률은 실제 전략 효과의 증거가 아니다.
과거 예산 정책/CQL은 의도 목표·보상·소진 규칙 계약이 달라 동일 비교에 억지로 넣지 않았다.
''')
    text('PARAMETER_JUSTIFICATION.md',r'''
# 파라미터 해석과 금지된 환산

E0는 J/kg 부하 대리 척도, S0는 B의 등가 길이 척도다. 두 값을 ATP 또는 별개의 실제
생리 저장소로 보지 않는다. 기존 M0 대사 benchmark와 외부 기계적 CP/W′를 환산 없이 섞지 않는다.
S0/E0를 PCr 에너지 기여율로 설정하지 않는다. f=.25와 D 시나리오β=.3은 명시적 가정이다.

τ 30/60/120/300초는 여러 종목 회복 시간 척도에서 구조적으로 동기를 얻은 넓은 범위다.
Dawson의 6초/반복6초 사이클 PCr 결과는10→30초 잔여결손으로 계산한 국소 지수시간이
약54/71초,30→180초가 약133/122초로 일정하지 않다. 이 계산을 배드민턴 S 회복시간의
직접 측정이라고 부르지 않는다. 지상 간헐 달리기 W′의119/190/336초도 다른 과제다.
τ=120초에서2초 회복은 결손의 약1.65%이며 한두 타구에서 완전 회복을 가정하지 않았다.

부하 전달 B의 dt 계수는 +0.3668이다. 같은 변위에서 더 긴 시간이 더 큰 B_hat를
예측한다는 사실은 이 회귀가 운동량의 조건부 상관을 학습했음을 보여 준다.
빠른 수신을 위한 최소 요구량 법칙으로 검증된 것이 아니다. 단기 정책의 기전 해석을 제한한다.
M3 속도항 βv=0과 가감속/곡률 항의 중복 가능성도 유지한다. 개별 X가 없는 ShuttleSet에서
임의로 B를 네 성분으로 나눠 실제 ablation이라고 제시하지 않는다.
''')
    text('VALIDATION_PROTOCOL.md',f'''
# 사전 검증 및 실행 기록

[초기 protocol](code/configs/protocol_preregistered_v1.json)과 [현 protocol](code/configs/protocol.json)을 보존한다.
원문 `判斷失誤`가 미인식되던 매핑 버그를 수정해 M으로 분류했다. 탐색 범위나 채택
허용오차를 시험 성능에 맞추어 바꾸지 않았다. v1은 폐기한 탐색 결과이며 최종 v2와 섞지 않는다.

수치: 확률합1,0≤V≤1, equality feasible,E/S=0 직접 패배 없음, 미래 회복으로 실패 취소 없음,
축소 해석해, A/B 관점 교환, 단기 제한 해제 시 A 복원, Bellman residual<1e-8,
격자 민감도 및 Monte Carlo4표준오차 검사를 사용한다. 타수 제한은 검열로 보고한다.
실증: 공통 경기 분할, train-only donor, 성공 오판≤1% 후보 제약, 검증 loss≥.001 개선과
경기95%상한<0을 요구한다. 생리 파라미터 식별과 실제 피로 원인 시점 일치는 별도 판정이다.
추가 전체 세 구획 계산은 수치 확장 검사이며 θ를 선택하는 기준으로 사용하지 않았다.

{table(stage)}

로그에는 실행 오류와 수정 이유를 보존한다. 상위 연구의 전체 비용표·학습·bootstrap은 다시 실행하지 않는다.
''')
    text('DATA_LIMITATIONS.md',r'''
# 데이터와 인과 해석의 제한

1. C는 다음 주석 타구 시도이며 라켓 실제 접촉의 신규 전문가 라벨이 아니다.
2. U는 수신 실패 후보이고 피로·불가능한 좋은 타구·판단·기량·반응 원인을 분리하지 못한다.
3. ShuttleSet 실제 실패 비행시간과 최소 요구량은 미관측이다. donor는 조건부 성공 수행량이다.
4. BFMD bounce는 착지 시간을 주지만 모든 가능한 공중 요격 요구량을 주지는 않는다.
5. 2D 자동 box/TrackNet·코트 homography의 오차, bbox 지면 대리값 및 카메라 움직임이 남는다.
6. 초반 서비스 B 외삽, 타구 후 준비 이동 clipping, 이산 소모-회복 순서가 추가 가정이다.
7. S0/kS, E0/상한 감도, S0/τ와 자연 W0/용량 부족의 비식별성이 있다.
8. 실제 선수의 랠리 시작 피로·경기 간 회복·개인 최대 능력을 측정하지 않았다.
9. 시험은 과거 반복 사용됐다. 추가3경기도 같은 공개 release의 조별리그이며 새 측정 자료가 아니다.
10. BFMD는 비용 전달모형 개발에도 쓰였다. 모든 파이프라인의 외부 검증으로 부르지 않는다.
11. 실제 의도 목표가 없어 구종×의도 목표의 인과 제어는 미식별이다. 타깃 조건부 사례를 최적 의도로 제시하지 않는다.
12. 모의 전략 가치는 추정 환경의 조건부 수치이며 실제 선수의 전략 변경 효과가 아니다.

추가 수집의 우선순위: 명시적 라켓 접촉·수신 원인 전문가 분류, 마지막 타격/착지/요격
프레임, 양측 연속 위치와 초기 속도, 셔틀 3D 또는 보정된 다중 시점, 표준화된 민첩성·
반복 이동 능력·회복 시험, 사전에 분리한 새 경기 및 선수별 사전 상태다.
''')
    text('REPORT.md',f'''
# 16. 수신 성공·실패와 회복 가능한 운동 용량

## 1. 원인 / 하는 이유 / 개요

전체 에너지 소진 강제 패배를 없애고 실제 수신 시점의 요구량과 가용 운동 용량을 비교했다.
**현 자료에서는 장기·단기 체력의 생리 파라미터와 피로성 수신 실패 시점을 식별하지 못했다.**
네 용량군의 최선 검증 우도는 기준 A와 같고 소모·회복의 추가 효과는 채택되지 않았다.
이를 성공으로 과장하지 않고, 실제 종료·성공·착지 데이터 구축, 실행한 proxy 피팅,
확률 보존 C/D와 네 자원 Bellman의 구조적 시나리오 결과를 구분해 제공한다.

Issue [#28](https://github.com/lollipop190000/badminton_algorithm/issues/28).
시작 main `{p['base_commit']}`. 기존 연구·비용표·팀원 브랜치를 보존했다.

## 2. 과정

91경기/5,888랠리/63,410타구의 원본 라벨·타구자/승자·FPS를 감사했다.
고정 upstream의 set CSV248개와 BFMD72개 원주석 파일까지 조사했다.
BFMD에서 수동 bounce 시점과 종료 뒤 추적을 새로 읽어 실패 타구 시간의 관측 범위를 넓혔다.
첫 타구부터 양측 부하를 계산하고, M3의 정규화 이전 B_hat를 분리했다.
192개 후보의 성공 모순·잠재 요구량 우도를 비교하고 C 동결 후 D 직접 효과를 따로 평가했다.

최종25질문: [실제 수치와 답변](FINAL_ANSWERS.md). 추가 민감도와 MC는 [복구 검증 run](results/runs/20261202-recovery-verification/RUN.json)에 기록했다.

상세 정의: [모형](MODEL_DEFINITION.md), [데이터](DATA_AUDIT.md), [종료 감사](TERMINAL_EVENT_AUDIT.md),
[요구량](TERMINAL_DEMAND_ESTIMATION.md), [피팅 방법](FITTING_METHOD.md), [피팅 결과](FITTING_RESULTS.md),
[모형 비교](MODEL_COMPARISON.md), [파라미터 근거](PARAMETER_JUSTIFICATION.md), [검증](VALIDATION_PROTOCOL.md),
[한계](DATA_LIMITATIONS.md), [문헌](LITERATURE_REVIEW.md), [registry](PARAMETER_REGISTRY.csv).

재현 예시(새 run ID 사용, 기존 성공 run은 덮어쓰지 않음):

```bash
python -m pip install -r 16_recoverable_movement_capacity/code/requirements-reproduce.txt
python run.py recoverable-capacity --run-id NEW_RUN --stage audit
python run.py recoverable-capacity --run-id NEW_RUN --stage fit
python run.py recoverable-capacity --run-id NEW_RUN --stage policy
python run.py recoverable-capacity --run-id NEW_RUN --stage full-history
python run.py recoverable-capacity --run-id NEW_RUN --stage diagnostics
python run.py recoverable-capacity --run-id NEW_RUN --stage upstream --cache /tmp/rne_raw
python run.py recoverable-capacity --run-id NEW_RUN --stage external --cache /tmp/rne_raw
python 16_recoverable_movement_capacity/code/src/bfmd_terminals.py --out 16_recoverable_movement_capacity/results/runs/NEW_RUN --cache /tmp/rne_bfmd
python run.py recoverable-capacity --run-id NEW_RUN --stage figures
python run.py recoverable-capacity --run-id NEW_RUN --stage report
python run.py recoverable-capacity --run-id NEW_RUN --stage verify
```

## 3. 결과

[전체 그림 및 관측 범위]({rel}/FIGURES.md), [복구 후 수치 검증]({rel}/verification.json), [추가 MC 검증](results/runs/20261202-recovery-verification/mc_verification.csv).

{table(stage)}

### 실제 사건과 피팅

{table(pd.DataFrame(audit['classes'].items(),columns=['사건','n']))}

착지 라벨1,830개 중 승자 일치 후보1,825개. 자연 실책3,847개, 판단 착오183개,
불일치/결측33개다. 후보는 피로 원인 양성이 아니다. BFMD 새 종료 감사:
`{json.dumps(bf,ensure_ascii=False)}`.

{table(metrics[metrics.split.eq('test')][['model','n','log_loss','brier']])}

선택된 C 후보들은 시험 실제 성공 수신9,030건 중 불가능 오판0건이었다.
그러나 큰 용량으로 모든 관측을 허용한 평탄한 해이며 실패 예측 성공을 의미하지 않는다.
E0/S0/τ의 생리학적 점추정·신뢰구간은 NA다. 장기 연결 C의 near-optimal 대리 척도
범위는 E0≈2,253~11,266 J/kg, S0≈131~261 등가m, τ=30~300초이며 **신뢰구간이 아니다**.
ShuttleSet의 확정 요구량이 없으므로 실제 실패 시점 정확/±1/±2 일치는 NA다.

D의 검증 개선은 약0.000257로 채택 기준0.001에 못 미치고 경기 구간도0을 포함한다.
시험에서는 오히려 손실이 커졌다. 새 파라미터를 좋은 Bellman 승률로 골라 내지 않았다.
별도 조별리그3경기1,249타구에서도 C는 A와 동일 예측이었다.

### C/D 최적 전략과 수치 검증

{table(full)}

이 표는 전체 세 구획(4096)·차례와 네 자원을 포함한 **성긴 보간 격자의 시나리오**다.
더 조밀한 자원 격자 및 이력 축소 결과·공통 난수 MC·쌍체 차이·검열·민감도는
[{rel}]({rel})에 있다. `computed_buildup_trace.csv`는 실제 계산한 C 정책의 고정 seed
후보50개 중 가장 긴 사례이며 모든 후보 구종 가치는 별도 표로 보존한다. 사람이 만든
전술을 최적 정책 결과처럼 제시하지 않았다. 이례적 긴 예시를 전형적인 경기라고 부르지 않는다.

회복은 일정 총부하라도 순서별 최종 S를 다르게 할 수 있었다(명시적 설명 시나리오).
실제 경기에서 같은 기전이 수신 실패의 원인이라는 가설, 생리 파라미터 식별,
회복 모형의 실제 추가 예측력이라는 제1가설은 이번 자료에서 입증되지 않았다.
의도 목표 제어와 구 CQL/강제 소진 정책의 완전한 호환 비교는 관측·계약의 차이로 BLOCKED다.
이는 계산 중단이 아니라 현 자료에서 수행할 수 없는 범위다. 초기 S, 비선형 양의 회복 상한,
강도 의존 회복, B 전달오차 가정과 D 직접계수 민감도는 별도 복구 검증 run에서 완료했다.

### 출처·검증·보존

Morton의 순간 최대 능력 구조, Skiba 계열 회복, Dawson의 짧은 반복 스프린트 및
Edel의 간헐적 배드민턴 대사 문헌은 모형 구조의 동기다. PCr 비율을 S0/E0로 환산하지 않았다.
문헌별 전문/초록/이전 감사 범위를 명시했다. Wang2026 보충자료를 다시 내려받았으나
논문24명과 수행표25명 불일치는 그대로라 정량 교정에 쓰지 않았다.

기존 전체 비용표 해시·유효 비용 재현, 작은 해석해·경계·확률 보존 테스트,
전체 연구/저장소 검사 로그 및 CI는 run의 RUN.json·logs·publication.json에서 확인한다.
main에 병합하지 않는다. 원영상·원본 다운로드 cache는 재배포하지 않고 출처·해시·코드를 제공한다.
미게시 복구 파일의 실제 크기·SHA256는 publication/recovery 기록을 따른다.
''')
    # Explicit annotation rules are artifacts, rather than an invented automatic cause classifier.
    (out/'terminal_annotation_protocol.md').write_text('원본 label/winner를 먼저 고정한다. 모델 margin을 보고 라벨을 바꾸지 않는다. U1~U5는 영상 전문가 검수 전 UNREVIEWED이며 피로 원인은 UNIDENTIFIED다. 다음 타구 시도는 현재 C이고 다음 네트/아웃은 다음 사건이다. BFMD bounce는 착지 시간만 확정하며 접촉/피로 원인은 따로 확인한다.\n')
    (out/'terminal_data_limitations.md').write_text('ShuttleSet terminal flight time/needed movement missing. BFMD manual bounce time plus 2D track permits landing-directed proxies, not minimum over every possible interception or fatigue causation.\n')
    pd.DataFrame([dict(dataset='ShuttleSet',label='U',n=1825,expert_cause_confirmed=0,physical_demand_bounds_identified=0),dict(dataset='BFMD',label='U_candidate',n=bf.get('return_failure_candidates',0),expert_cause_confirmed=0,physical_demand_bounds_identified=0)]).to_csv(out/'terminal_annotation_uncertainty.csv',index=False)
    write_json(out/'RUN.json',dict(schema_version=1,run_id=out.name,status='completed',
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command='python run.py recoverable-capacity --run-id NEW_RUN --stage audit/fit/policy/full-history/diagnostics/upstream/external/figures/report/verify (separate invocations; see REPORT)',
        seed=p['seed'],environment=dict(python=platform.python_version(),device='CPU',dependencies={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','pyarrow','matplotlib','numba']}),
        inputs=[dict(path_or_source=str(x.relative_to(ROOT)),sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in [ROOT/'01_data_16zone/results/processed/merged_elite_QF_SF_F.csv',ROOT/'01_data_16zone/results/splits/match_split_manifest.csv']],
        config=dict(path='code/configs/protocol.json',sha256=hashlib.sha256((TOPIC/'code/configs/protocol.json').read_bytes()).hexdigest()),
        split='fixed historical match train/validation/test; extra group-stage matches only after freeze',
        metrics=dict(log_loss='W/L/C common-row negative likelihood; lower better',policy='conditional scenario win probability, not causal match effect',timing='unknown for ShuttleSet physical minimum, BFMD conditional proxy only'),
        outputs=[dict(path=x.name,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in [out/'predictive_metrics.csv',out/'capacity_development_grid.csv',out/'stage_status.csv']],
        limitations='No verified fatigue cause labels; E0/S0/tau physiology unidentified; raw capacity addition may double count baseline; see DATA_LIMITATIONS.md'))
    text('PROJECT_STATUS.md',f'''
# Research16 current status

Base main `{p['base_commit']}`. Issue #28. Branch `research/recoverable-movement-capacity`.
Run [{out.name}]({rel}/RUN.json). Existing M0/M3 tables unchanged.

{table(stage)}

실제 생리 파라미터는 미식별이다. 관측 예측에서는 A를 유지하고 C/D 전략은 명시적 시나리오로 둔다.
재개 시 RUN.json, execution_history, logs, publication.json부터 확인한다.
완료된 비용표와 피팅을 재계산하지 않는다. main에 자동 병합하지 않는다.
''')
