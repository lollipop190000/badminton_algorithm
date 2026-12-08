# 14. 첫 타구부터의 에너지 소모량과 전술 정책

## 1. 원인 / 하는 이유 / 개요

최근 세 타구의 도착 구획이 모인 네 번째 타구부터 전술을 선택한다. 이때까지 소모한 비용을 예산에서 차감하면 같은 구획 이력에서도 선수별 잔여량이 달라진다. 또 소모량이 같더라도 타구자와 상대에게 부여한 총예산에 따라 이어갈 수 있는 전이가 달라진다. 이 연구에서는 관측된 첫 세 타구의 비용을 시작 상태에 연결한 뒤, 이어지는 랠리에서 비용 제약과 체력 의존 종료 모형이 추천과 모형 승리 가치에 미치는 영향을 비교한다.

| 근거 | 이 연구에서의 역할 |
|---|---|
| [01 경기 자료](../01_data_16zone/REPORT.md), [04 Markov 모형](../04_markov_parity/REPORT.md) | 경기 단위 분할, 16개 구획과 최근 세 구획의 순서, 타구 차례 교대 |
| [02 GRU](../02_gru_probability/REPORT.md), [03 CQL](../03_cql_v2_policy/REPORT.md), [07 OPE](../07_policy_ope/REPORT.md) | 관측 승패 예측과 107차원 CQL, 타구 OPE는 배경이다. 직접 비교의 기준은 51차원 예산 CQL이다. |
| [05 예산 전략](../05_energy_budget/REPORT.md), [06 랠리 시뮬레이터](../06_rally_simulator/REPORT.md) | 양측 예산, 지원 제한과 고정 상대, 기존 strict 종료 모형을 사용하는 기준 정책 |
| [08 BFMD](../08_bfmd_kinematics/REPORT.md), [09 비용 전달](../09_cost_transfer_method/REPORT.md), [10 전체 전이 비용](../10_transition_energy/REPORT.md) | 추적 기반 운동학 특징과 경로 길이 보정, 전이 비용과 타구 비용의 구성 근거 |
| [11 통합 비용](../11_integrated_transition_energy/REPORT.md), [12 종료 재적합](../12_integrated_stamina_refit/REPORT.md) | M0_v2 및 M3_v2 비용표, 사건별 타구 직전 누적량, 고정 Q 타구별 종료 계수 |

## 2. 과정

### 비용 및 시작 상태

타구 $t$ 직전의 선수 $p$ 소모량을 $D_p(t)=\sum_{k<t}c_p(k)$, 잔여 예산을 $b_p(t)=B_p-D_p(t)$로 정의한다. 첫 관측 타구 직전 소모량은 0이다. $c_p(k)$에는 $k$번째 타격 비용과 다음 타구까지의 양측 이동 중 선수 $p$의 몫을 넣는다. 자연 종료한 타구에는 타격 비용만 부과한다. 도입부 비용은 사건별 추정 자료에서 가져오고, 이후 실제로 관측된 계속 전이는 같은 구획·타구 키의 정책 평가 비용을 적용한다. 12번의 비용 미확보 플래그와 M3_v2의 미지원 앞 타구에 대한 M0 이동비용 규칙을 보존한다.

주 분석의 분위수는 네 번째 타구에 진입하여 완전한 전이를 구성할 수 있었던 학습 랠리에서, 선수별 양의 전체 소비량으로 계산한다. 첫 세 타구의 사건별 비용과 이후 상태별 비용을 합산하는 정의다. 전체 사건별 비용과 완전한 짧은 랠리를 추가한 정의의 분위수를 함께 계산했다. 두 선수 모두 $b_p(4)>0$인 경우가 평가에 적격이다. 기존 정책과 비교할 때는 두 잔여량이 기존 모델·격자 범위 이내인 공통 시작 상태를 사용한다. 시작 상태를 추출할 때 구획 이력과 첫 세 타구 비용의 짝을 유지한다.

### 종료확률과 전술

| 환경 | 종료 확률 | 비교 목적 |
|---|---|---|
| A | 기존 strict M0 | 기존 평가 환경의 확률 구조 |
| B | 고정 Q와 타구별 절편만 적합한 모형 | 종료확률 구조를 바꾼 경우 |
| C | 고정 Q와 양측 누적 소모량의 타구별 계수 | 비용을 소모한 뒤 달라지는 종료 득점·실점 비율 |
| C0 | C의 절편, 기울기 0 | C와 같은 절편을 기준으로 한 누적 소모량 항의 효과 |

관측 확률질량의 $\pi(u\mid s)$를 제거하여 $p_T=(W_0+L_0)/\pi(u\mid s)$와 $p_C=\sum_j Q_j/\pi(u\mid s)$를 얻었다. 종료했을 때 타구자가 득점할 확률은 $\sigma(\log(W_0/L_0)+a_u-\beta_uD_H/D_*+\gamma_uD_R/D_*)$이다. $W_0$와 $L_0$는 현재 타구자 기준이다. 여기서 실점은 타구자의 패배로 랠리가 끝난 전체 사건을 뜻한다. $p_T$에 조건부 득점확률과 그 여확률을 곱하여 득점·실점 질량을 얻는다. 고정 상대의 타구·구획 분포는 세 환경에서 동일하다. 행동 후보는 기존 학습 자료의 지원 마스크를 사용한다. 행위자가 선택한 구획에 정상적으로 도달하는 조건부 모형이다.

Bellman 계산은 총예산을 각 조건에 고정한다. $D_p=B_p-b_p$이므로 양측 잔여 예산만 격자로 계산한다. 전략 선수는 지원된 타구와 목표 구획 중 즉시 득점 가치와 계속 가치의 합을 최대화하고, 상대 차례에는 경험 분포로 평균한다. CQL은 같은 격자 상태의 공간 및 차례 정보에 잔여량과 누적량을 각각 두 개씩 더한 53차원 입력을 쓴다. 자연 종료의 보상은 관측 승패이며, 계속 전이에서 소진된 뒤의 실제 기록은 잘라낸다. 순차적으로 이어지는 동일 선수의 다음 차례를 연결하고, 종료 목표 구획이 미상인 경우 기존 학습 분포로 분할한다. 후보 alpha는 0.1, 0.25, 0.5이고 최종 seed는 42–46이다.

보상은 전략 선수의 승리 +1, 패배 -1, 동시 소진 0이다. 계속 전이 후 한 선수의 예산만 0 이하가 되면 그 선수가 패배한다. 자연 종료는 소진보다 먼저 판정하며 마지막 타격 비용은 기록한다. 몬테카를로에서는 구획 이력, 첫 세 타구 비용과 시행·타구별 난수를 정책 간에 공유한다. 모형 승리 가치는 승리에 1, 동시 소진에 0.5를 부여한 평균이다. 신뢰구간은 동일한 난수에서 얻은 차이의 표본 오차를 나타내며 학습 seed 간 변동은 별도로 집계한다.

### 실행 명령

```powershell
python run.py prepare
python run.py stamina-ledger --run-id OPENING_RUN
python run.py stamina-refit-audit --run-id REFIT_AUDIT
python run.py stamina-historical --run-id HISTORICAL_RUN
python run.py stamina-policy-compare --run-id FROZEN_RUN --historical-run HISTORICAL_RUN
python run.py stamina-bellman-validate --run-id GRID_RUN --ledger-run OPENING_RUN --pair 25 25
python run.py stamina-cql build --model M0_v2 --ledger-id OPENING_RUN --run-id REPLAY_M0
python run.py stamina-cql train --dataset-id REPLAY_M0 --run-id FIT_M0
python run.py stamina-cql build --model M3_v2 --ledger-id OPENING_RUN --run-id REPLAY_M3
python run.py stamina-cql train --dataset-id REPLAY_M3 --run-id FIT_M3
python run.py stamina-policy-compare --stage updated --historical-run HISTORICAL_RUN --cql-training M0_v2=FIT_M0 --cql-training M3_v2=FIT_M3 --run-id CQL_RUN
python run.py stamina-policy-compare --stage bellman --historical-run HISTORICAL_RUN --bellman-run GRID_RUN --pair 25:25 --environments C --run-id BELLMAN_RUN
python run.py stamina-tactics --run-id TACTICS_RUN --bellman-run GRID_RUN
python run.py exec -m src.stamina_figures --run-id FIGURE_RUN --evaluation-run FROZEN_RUN --evaluation-run CQL_RUN --evaluation-run BELLMAN_RUN
```

동결 평가와 재현에는 03의 학습 체크포인트 및 완전 격자가 필요하다. 게시 폴더의 [M0 보관 명세](../03_cql_v2_policy/results/runs/20261105-complete-grid-storage-codex/RESTORE.md), [M3 보관 명세](../03_cql_v2_policy/results/runs/20261105-grid-storage-recovery-codex/RESTORE.md)와 [기존 실행 방법](../03_cql_v2_policy/REPORT.md)을 참조한다. 각 명령의 새 ID는 이전 실행과 겹치지 않게 지정한다. 14번의 검증 로그와 결과는 해당 주제의 `results/runs/`에 기록된다.

## 3. 결과

### 시작 상태와 예산

| 비용 회계 | p25 | p50 | p75 | p90 |
|---|---:|---:|---:|---:|
| M0_v2 기존 네 번째 이후 | 102.45 | 251.52 | 479.51 | 806.40 |
| M0_v2 첫 타구부터 | 195.32 | 348.26 | 582.96 | 906.06 |
| M3_v2 기존 네 번째 이후 | 103.51 | 255.61 | 488.32 | 826.13 |
| M3_v2 첫 타구부터 | 197.53 | 353.97 | 591.27 | 923.47 |

단위는 J/kg이다. 같은 학습 모집단에서 첫 타구부터의 비용을 두 가지 방식으로 기록했을 때 선수별 랠리 합계의 평균 절대 차이는 M0_v2에서 20.50 J/kg, M3_v2에서 22.43 J/kg이다. 학습/검증/시험의 네 번째 타구 후보는 각각 3,392/753/816개다. 양측 p25 조건에서 두 선수 모두 양의 잔량을 가진 학습 후보는 M0_v2 3,332개, M3_v2 3,310개다. 타구 시점별 누적량 그림의 모집단은 해당 타구 시점에 도달한 랠리다. [비용과 적격 기준 실행](results/runs/20261125-opening-cost-ledger-codex/RUN.json)

세 타구 안에 끝난 학습 랠리 539개는 전략 적용 범위 밖에 있다. 이들의 사건별 전체 비용을 분위수 모집단에 추가하는 민감도에서 p50은 M0_v2 300.14 J/kg, M3_v2 303.79 J/kg이었다. 이 정의와 모든 주석 랠리에 사건별 비용만 쓴 정의의 차이는 [비용 정의 비교](results/runs/20261125-opening-cost-ledger-codex/ledger_budget_table.csv) 및 [짧은 랠리 민감도](results/runs/20261125-opening-cost-ledger-codex/ledger_short_rally_sensitivity.csv)에 기록했다.

![타구별 선수 누적 소모량의 중앙값과 사분위 범위](results/runs/20261125-opening-cost-ledger-codex/ledger_cumulative_load.png)

![같은 학습 랠리에서 비용 집계 범위별 분포](results/runs/20261125-opening-cost-ledger-codex/ledger_budget_distributions.png)

### 기준 정책 검증

기존 기본 32조건과 8개 정책의 모형 승리 가치를 M0_v2와 M3_v2 시행 자료에서 재집계하였다. 두 비용의 총 512개 정책·조건 집계가 기존 표와 일치했다. 각 비용에서 시작 타구자가 다른 기본 두 조건을 선택하여 정책별 20,000회씩 재실행했다. 비교한 640,000개 시행의 승패, 길이, 비용이 보존 결과와 일치했다. [기준 재현 실행](results/runs/20261125-historical-reproduction-codex/RUN.json)

### 고정 Q 종료확률 연결

12번의 검증·시험 자연 종료 1,569건을 새 정책 환경의 확률 함수로 다시 계산했다. 조건부 득점확률의 최대 절대 차이는 두 비용에서 $5.6\times10^{-16}$ 이하였고, 선수 A의 종료 승패 확률질량 차이는 $2.1\times10^{-17}$ 이하였다. 시험 816건의 조건부 로그손실은 B가 0.56122, C가 M0_v2 0.56530 및 M3_v2 0.56595였다. [종료확률 재현 실행](results/runs/20261125-stamina-refit-integration-audit-codex/RUN.json)

### 53차원 CQL 학습

| 비용 | 학습 전이 행 | 검증 전이 행 | 시험 전이 행 | 선택 alpha | 5개 seed의 최저 검증 TD 손실 범위 |
|---|---:|---:|---:|---:|---:|
| M0_v2 | 334,999 | 75,134 | 82,101 | 0.1 | 0.30332–0.31174 |
| M3_v2 | 333,769 | 74,953 | 82,212 | 0.1 | 0.30663–0.31104 |

전이 행 수에 총예산 조합별 반복 행과 종료 목표에 따른 가중 분할 행이 포함된다. 같은 선수의 다음 차례를 연결하는 모든 계속 전이와 관측 자연 종료 라벨을 대조했고, 두 모델의 체크포인트를 seed별로 저장했다. 검증 TD 손실을 낮추는 설정을 고정한 뒤 정책 롤아웃을 수행했다. [M0_v2 replay](results/runs/20261125-stamina-cql-m0-replay/RUN.json) · [M3_v2 replay](results/runs/20261125-stamina-cql-m3-replay/RUN.json) · [M0_v2 학습](results/runs/20261125-stamina-cql-m0-training/RUN.json) · [M3_v2 학습](results/runs/20261125-stamina-cql-m3-training/RUN.json)

### 동결 정책과 새 CQL의 평가

각 비용에서 4×4 예산 조합과 두 시작 차례를 합한 32조건을 동일하게 가중했다. 정책과 조건별로 20,000회를 시행했다. p90이 포함된 14조건에서는 양측 잔여 예산이 양수인 시작 상태·조건 쌍 가운데 M0_v2 8,075/23,684개(34.1%), M3_v2 7,377/23,660개(31.2%)가 기존 정책 입력 범위를 초과했다. 구간 내에서만 동결 정책을 비교했다. p90을 쓰지 않은 18조건의 시작 상태와 53차원 CQL 결과는 범위 제한을 풀어도 같았다. [동결 정책 평가](results/runs/20261125-frozen-stamina-paired-full-codex/RUN.json) · [53차원 CQL의 공통 범위](results/runs/20261125-updated-stamina-cql-paired-codex/RUN.json) · [53차원 CQL의 양의 잔량 전체](results/runs/20261125-updated-stamina-cql-all-codex/RUN.json)

| 비용 | 기존 Bellman A | 기존 Bellman B | 기존 Bellman C | 기존 Bellman C0 |
|---|---:|---:|---:|---:|
| M0_v2 | 66.00% | 68.40% | 68.06% | 68.40% |
| M3_v2 | 66.46% | 68.83% | 68.55% | 68.88% |

기존 Bellman에서 A와 B 사이의 평균 변화는 두 비용에서 각각 +2.40, +2.37%p였다. 체력 항만 달리한 C와 C0의 차이는 −0.34, −0.33%p였다. 두 비용 모두 이 조건의 동결 전략에서 종료확률 구조 변경이 기울기 추가보다 큰 차이를 냈다. C 환경에서 53차원과 51차원 CQL의 차이는 M0_v2 +0.102%p(쌍체 95% 몬테카를로 구간 [0.064, 0.139]), M3_v2 −0.169%p([−0.209, −0.129])였다. 53차원 CQL의 다섯 학습 seed 간 표준편차는 0.052, 0.081%p로 따로 계산했다.

### 새 Bellman의 수치 검증

| 비용 | 통과 조건 | 최대 독립 표본 잔차 | 선정 질의의 최대 격자 차이 | 정확 비용 MC와 격자의 최대 차이 |
|---|---:|---:|---:|---:|
| M0_v2 | 32/32 | $1.23\times10^{-15}$ | 0.01514 | 0.00729 |
| M3_v2 | 32/32 | $1.00\times10^{-15}$ | 0.01800 | 0.00680 |

잔차 기준은 $10^{-10}$, 격자와 정확 비용 MC의 차이 및 선정 질의의 세분화 차이 기준은 0.02였다. 독립 MC는 양측 잔량이 양수인 학습 진입 상태에서 조건별 20,000회를 시행했다. A/B 교환으로 고정 총예산 배열을 재사용할 때 확률과 비용 텐서의 대칭을 검사했다. 전체 격자의 크기와 SHA256 및 생성 명령은 실행 기록에 있다. [중간 예산 검사](results/runs/20261125-stamina-bellman-tier2-codex/RUN.json) · [큰 예산 검사](results/runs/20261125-stamina-bellman-tier3-codex/RUN.json)

처음에는 비용을 격자 간격으로 나누는 과정에 단정밀도 연산이 남아 독립 잔차 기준을 넘었다. 배정밀도로 다시 계산했으며, M3_v2의 8조건에는 양의 소액 잔량에서 다음 타구가 자연 종료할 수 있는 경계를 명시적으로 계산했다. 세분화 검사에 실패한 방식과 통과한 방식의 수치를 모두 기록했다. [초기 잔차 검사](results/runs/20261125-stamina-bellman-pilot-codex/RUN.json) · [M3_v2 경계 처리 검증](results/runs/20261125-stamina-bellman-m3-p25-boundary-codex/RUN.json) · [비대칭 예산 경계 재검증](results/runs/20261125-stamina-bellman-tier1-boundary-codex/RUN.json)

### 환경 C에서 다시 계산한 전략과 CQL

| 비용 | 동결 Bellman | 새 Bellman | 53차원 CQL 5개 seed 평균 | 새 Bellman − 53차원 CQL, 쌍체 95% MC 구간 |
|---|---:|---:|---:|---:|
| M0_v2 | 68.06% | 69.28% | 56.17% | +13.11%p [13.01, 13.20] |
| M3_v2 | 68.55% | 69.78% | 56.52% | +13.25%p [13.16, 13.35] |

동결 정책의 입력 범위 안에서는 새 Bellman의 가치가 각 비용에서 1.22%p씩 높아졌다. 자연 종료 승리가 M0_v2에서 30.85%에서 33.31%로, M3_v2에서 30.44%에서 32.97%로 늘었다. 상대만 예산을 소진한 비율은 각각 36.00%에서 34.79%로, 37.04%에서 35.77%로 낮아졌다. 따라서 동결 Bellman에서 새 Bellman으로 바꿀 때 자연 종료 승리가 늘자 가치가 높아졌다. 53차원 CQL과 비교할 때는 상대만 소진한 비율의 차이가 가장 컸다. CQL의 상대만 소진 비율은 각각 20.11%와 21.19%였다. [모형 승리 가치와 쌍체 구간](results/runs/20261125-stamina-domain-figures-codex/stamina_bellman_matched_summary.csv) · [종료 원인·비용·길이 통계](results/runs/20261125-stamina-domain-figures-codex/stamina_summary.csv)

동결 정책의 입력 범위를 적용하지 않고 양의 잔량을 가진 전체 시작 상태로 비교한 결과, 새 Bellman과 53차원 CQL의 가치는 M0_v2에서 69.83%와 56.45%, M3_v2에서 70.26%와 56.77%였다. 쌍체 차이는 각각 +13.38%p([13.29, 13.48])와 +13.49%p([13.40, 13.59])였다. 각 예산·차례별 동일 가중과 조건당 20,000회 기준은 유지했다. [전체 적격 상태의 정책 비교 및 그림](results/runs/20261125-stamina-all-eligible-figures-codex/RUN.json)

![M3_v2 환경 C의 정책별 종료 원인](results/runs/20261125-stamina-domain-figures-codex/stamina_end_causes_M3_v2_domain_C.png)

| 비교 자료 | M0_v2 | M3_v2 |
|---|---|---|
| 소모량에 따른 타구별 종료 조건부 득점확률 | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_conditional_win_M0_v2.png) | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_conditional_win_M3_v2.png) |
| 환경별 모형 승리 가치 | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_win_value_M0_v2_domain.png) | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_win_value_M3_v2_domain.png) |
| 양측 예산 조합별 새 Bellman과 새 CQL의 가치 차이 | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_heatmap_M0_v2_domain_bellman53_updated_mean.png) | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_heatmap_M3_v2_domain_bellman53_updated_mean.png) |
| 추천 타구, 목표 구획과 관측 지원 | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_recommendations_M0_v2_domain.png) | [그림](results/runs/20261125-stamina-domain-figures-codex/stamina_recommendations_M3_v2_domain.png) |

### 첫 세 타구 비용과 소진 판정의 민감도

동등 예산 p25, p50, p90과 각 시작 차례를 합해 비용 모형별 6조건을 비교했다. 공통 적격 학습 시작 상태에서 조건·정책별 20,000회를 시행했다. strict 환경 A에서 총예산을 고정하고 첫 세 타구 비용을 차감하니 지원 제한 경험 정책의 평균 가치가 M0_v2에서 50.68%에서 43.73%로, M3_v2에서 50.99%에서 44.65%로 낮아졌다. 이는 같은 출발 구획의 잔여 예산이 줄어든 효과다.

고정 Q와 양측 소모량을 사용한 C에서는 소진 즉시 패배를 적용할 때 예산 미고려 전략이 M0_v2 51.07%, M3_v2 51.60%였다. 소진 판정을 제거하고 비용 누적을 계속하니 각각 69.19%, 69.34%로 높아졌다. 이 비교에는 두 환경 모두에서 행동을 정의할 수 있는 예산 미고려 전략과 지원 제한 경험 정책을 사용했다. [공통 시작 상태 민감도 실행](results/runs/20261125-opening-and-exhaustion-sensitivity-codex/RUN.json)

### 대표 전술 변화

M0_v2 p25 동등 예산에서 구획 이력 2–7–10, 타구자와 상대의 첫 세 타구 소모량 156.57 및 98.94 J/kg을 사용했다. strict 종료 모형으로 계산한 기존 전략은 수비 타구 Z16을, 체력 의존 종료 모형으로 다시 계산한 전략은 스매시 Z7을 골랐다. 같은 C 환경에서 두 행동의 가치 차이는 0.289였다. 이 비교에는 두 종료 모형의 구조와 전략 재계산이 함께 반영된다.

M3_v2에서 구획 이력 10–3–10을 고정하고 상대 소모량을 123.71 J/kg으로 유지했다. 같은 이력의 관측 범위에서 타구자 소모량을 94.34에서 105.53 J/kg으로 바꾸니, 타구자 잔량은 103.19에서 92.00 J/kg으로 줄었고 추천이 헤어핀 Z10에서 스매시 Z7로 바뀌었다. 각 행이 동일한 총예산을 지킨다. [상황별 행동 가치와 실행 기록](results/runs/20261125-stamina-tactical-cases-codex/RUN.json)

C0에서도 위의 헤어핀에서 스매시로의 변화가 나타났다. C와 C0의 격자 간격과 질의 방법을 맞추고 양측 소모량을 고정한 p25 진입 상태 전수 비교에서는 M0_v2의 67/3,332개와 M3_v2의 62/3,310개에서 추천이 달랐다. 초기 비교에서 M3_v2 일부에 서로 다른 격자와 보간 방식을 사용한 표는 검증 실패로 표시했다. [같은 격자에서의 기울기 비교](results/runs/20261125-stamina-tactical-fixed-load-matched-codex/RUN.json) · [초기 비교 감사](results/runs/20261125-stamina-tactical-fixed-load-codex/RUN.json)

![대표 랠리의 첫 세 타구 비용과 네 번째 타구의 두 정책 추천](results/runs/20261125-stamina-tactical-cases-codex/representative_rally.png)

### 해석 범위

종료 재적합에서 소모량을 넣은 모형은 보존된 시험 자료에서 조건부 종료 예측을 개선하지 못했다. 여기서 에너지의 단위는 이동 및 타격 비용 대리량에 적용한다. 정책 평가의 분모는 지정한 예산으로 네 번째 타구에 진입한 시작 상태다. 결과는 이 추정 환경과 고정 상대에서의 전술 비교에 적용된다. 동일 경기 안의 회복, 선수를 바꾸었을 때의 대응, 종료 계수를 다시 적합했을 때의 안정성은 별도의 검증 과제로 남는다.

### 분석 모집단과 관측 반응 검증

원자료 91경기의 5,888랠리·63,410타구에서 승자 미기록 11랠리·146타구를 제외하면 분할표의 5,877랠리·63,264타구가 된다. 사건 비용 원장에는 이 11랠리의 비용 기록이 남아 있으며, 모두 네 번째 타구 평가 후보에서 제외된다. 두 비용에서 학습 3,392랠리, 검증 753랠리, 시험 816랠리가 완전한 네 번째 타구 후보를 구성했다. 개별 예산 조건에서는 이 후보에 양측 잔량 및 정책 입력 범위를 적용한다. 공통 입력 범위 C의 비교표를 다시 집계하니 새 Bellman과 53차원 CQL의 차이는 +13.108 및 +13.252%p, 새 Bellman과 기존 Bellman의 차이는 +1.218 및 +1.226%p였다. 동시 소진에 절반을 부여한 종료 원인 합계가 각 정책의 승리 가치와 일치했다. [모집단](results/runs/20261130-confirmed-validation-codex/populations.csv) · [제외 랠리](results/runs/20261130-confirmed-validation-codex/split_excluded_rallies.csv) · [원장 집계](results/runs/20261130-confirmed-validation-codex/ledger_membership.csv) · [정책 표 검산](results/runs/20261130-confirmed-validation-codex/comparison_recheck.csv)

훈련 경기에서 빈도 기준과 Markov 확률을 추정했다. 보존 시험 경기의 6,967건에서 관측 샷의 즉시 종료를 예측하고, 이어진 6,149건에서 관측 도착 구획을 입력해 상대의 다음 샷을 예측했다. 그중 상대 샷도 랠리를 이어 간 5,420건에서는 상대 샷 종류가 주어진 조건의 도착 구획 분포를 평가했다. 종료 818건 중 프레임 순서가 불확실한 2건은 소모량을 사용하는 득점 예측에서 제외했다. 같은 기준으로 학습 종료 3,392건에서 타구별 득점 빈도를 계산했다.

| 시험 항목 | 관측 수 | 빈도 기준 로그 손실 | Markov 또는 타구 절편 | 소모량 추가 |
|---|---:|---:|---:|---:|
| 랠리 종료 | 6,967 | 0.3485 | 0.3425 | — |
| 상대의 다음 타구 종류 | 6,149 | 1.9761 | 1.2707 | — |
| 계속된 상대 타구의 도착 구획 | 5,420 | 2.0128 | 1.8641 | — |
| 종료 조건부 타구자 득점 | 816 | 0.5514 | 0.5612 | M0 0.5653, M3 0.5660 |

최근 구획 이력은 상대 타구와 도착 예측의 로그 손실을 줄였다. 조건부 득점에서는 타구별 빈도의 손실이 가장 작았다. 시험 분할은 기존 연구에서도 평가에 사용했다. [시험 점수 및 Brier 점수](results/runs/20261130-confirmed-validation-codex/heldout_scores.csv) · [보정표](results/runs/20261130-confirmed-validation-codex/calibration.csv) · [실행 기록](results/runs/20261130-confirmed-validation-codex/RUN.json)

### 경기 단위 환경 재추정

학습 62경기 전체를 단위로 100회 복원추출했다. 재표집마다 3구획 조건부 전이와 행동 분포를 기존 평활 모수로 다시 계산했다. 자연 종료의 조건부 득점 모형에는 기존 5개 경기 폴드를 유지한 교차적합 오프셋을 사용했다. 한 경기가 여러 번 뽑혀도 그 경기의 행은 모두 같은 폴드에 속한다. 모든 경기의 가중치를 1로 두었을 때 원래 전이 질량, 오프셋 및 소모량 계수가 재현되는지 확인했다. 비용표, 행동 지원 집합, Bellman 정책과 CQL 체크포인트 5개는 고정했다. 두 비용의 양측 P25 및 P50 예산에서 첫 타구 차례별 2,048개 공통 시작 상태와 시행별 공통 난수로 평가했다.

```powershell
python run.py exec -m src.research_validation --run-id VALIDATION_RUN
python run.py exec -m src.research_bootstrap --run-id RESAMPLING_RUN --repeats 100 --trials 2048 --seed 20261130
```

기본 격자의 크기와 해시는 [M0 P25](results/runs/20261125-stamina-bellman-m0-p25-codex/stamina_bellman_grid_artifacts.json), [M3 P25](results/runs/20261125-stamina-bellman-m3-p25-boundary-codex/stamina_bellman_grid_artifacts.json), [P50](results/runs/20261125-stamina-bellman-tier1-codex/stamina_bellman_grid_artifacts.json)에 있다. 격자가 없는 체크아웃은 새 실행 ID로 아래 세 명령을 실행하고 대체 ID를 `--bellman-run MODEL:PERCENTILE=RUN`으로 넘긴다. P50 명령은 두 비용을 모두 생성한다. 이전 전체 묶음에서 일부 다른 예산 방향이 미통과했더라도 이 검증은 P50 동등 예산의 통과한 두 차례만 읽는다.

```powershell
python run.py stamina-bellman-validate --run-id GRID_M0_P25 --cost M0_v2 --pair 25 25
python run.py stamina-bellman-validate --run-id GRID_M3_P25 --cost M3_v2 --pair 25 25 --coarse-step 2.5 --fine-step 1.25 --query-mode exact-boundary
python run.py stamina-bellman-validate --run-id GRID_P50 --pair 50 50 --coarse-step 10 --fine-step 5 --max-refinements 2
# 재생성한 격자 사용 시 두 실행 명령에 추가하는 인수
# --bellman-run M0_v2:25=GRID_M0_P25 --bellman-run M3_v2:25=GRID_M3_P25
# --bellman-run M0_v2:50=GRID_P50 --bellman-run M3_v2:50=GRID_P50
```

| 비용 | 동등 예산 | 기준 환경 격차 | 재추정 중앙값 | 재추정 2.5–97.5 백분위수 | 순위 역전 |
|---|---:|---:|---:|---:|---:|
| M0_v2 | P25 | +30.24%p | +30.10%p | [28.83, 31.12]%p | 0/100 |
| M0_v2 | P50 | +32.17%p | +31.85%p | [29.11, 34.11]%p | 0/100 |
| M3_v2 | P25 | +30.39%p | +30.60%p | [29.36, 31.77]%p | 0/100 |
| M3_v2 | P50 | +31.36%p | +31.36%p | [28.78, 33.56]%p | 0/100 |

격차는 Bellman에서 CQL 5개 시드 평균을 뺀 값이다. 두 최초 차례에서의 값을 동일 가중으로 평균했다. 이 표는 낮거나 중간인 동등 예산만 포함한다. 앞의 32개 조건 평균과 적용 범위가 다르다. 구간은 지정한 경기 표본에서 환경을 다시 추정한 변동을 나타내며 각 평가에는 유한한 시행 오차가 남아 있다. [요약](results/runs/20261130-cluster-refits-codex/bootstrap_summary.csv) · [시행별 격차](results/runs/20261130-cluster-refits-codex/bootstrap_cases.csv) · [재표집과 폴드](results/runs/20261130-cluster-refits-codex/match_folds.csv) · [실행 기록](results/runs/20261130-cluster-refits-codex/RUN.json)

### 직전 이동 및 이전 부하의 관측 예측

동일한 종료 타구 816개에서 종료 승패 로그손실은 타구별 경험 빈도 0.5514, 같은 전술 변수의 A 0.5455, 직전 이동을 추가한 B 0.5449였다. B−A는 −0.00059이고 경기 단위 95% 구간은 [−0.00243, +0.00151]이다. 기존 연구와 같은 학습 경기 62개만 사용하면 A 0.5460, B 0.5454였다. 5·10·20초의 앞선 이동을 더한 모형 D는 전체 타구 시험에서 B의 손실을 낮추지 못했다. 스매시 실책에서는 5초 창의 탐색적 개선이 남았다. [종료 조건부 평가](results/terminal_movement_comparison.csv) · [부하 후보 비교](stroke_fatigue.md) · [직전·이전 부하 비교](prior_movement.md)

### 양측 정책, 스매시 특화 상대 및 착지 오차

공통 지원 집합을 사용하는 경험 정책, 동결 Bellman, 53차원 CQL을 양쪽 타구 차례에서 각각 실행했다. 동등 P25와 P50, 첫 타구자 A/B, 비용 모형 두 가지에서 조건·조합당 4,096회 시행했다. CQL 양측 조합에서는 각각의 5개 시드를 모두 짝짓고, 같은 시드 대결과 다른 시드 대결을 별도로 집계했다. 양쪽의 이름, 도입부 비용, 첫 타구 차례를 함께 바꾼 검사에서 동일 정책의 시행별 값이 일치했다.

| 비용 모형 | Bellman 대 지원 제한 경험 | Bellman 대 CQL | CQL 대 Bellman | Bellman 대 Bellman |
|---|---:|---:|---:|---:|
| M0_v2 | 73.39% | 71.30% | 24.79% | 49.25% |
| M3_v2 | 75.58% | 73.47% | 26.28% | 51.88% |

행렬의 행에 놓인 정책을 적용하는 선수가 네 번째 타구를 친다. 이 조건에서는 전치 항을 비교할 때 네 번째 타구를 먼저 치는 정책도 바뀐다. 경험 정책에는 공통 마스크를 적용했다. [교차 대전](results/runs/20261130-tactics-comparison-codex/cross_play.csv) · [시드 조합](results/runs/20261130-tactics-comparison-codex/cross_play_seed_groups.csv)

동등 P25에서 가상 상대의 스매시 선택 가중치와 종료 시 타구자 득점 오즈를 각각 1.5배로 높였다. 이 상대에 맞춰 다시 계산한 Bellman은 일반 상대에서 계산한 동결 Bellman보다 M0_v2에서 +0.62%p, M3_v2에서 +0.15%p 높았다. 새 격자의 독립 잔차와 평균 진입 가치의 세분화 차이 및 비용을 반올림하지 않은 모의실험 차이를 함께 기록했다. 개별 상태의 격자 차이가 더 클 수 있어 평균과 최대를 함께 제공한다. 기존 51차원 CQL 비교와는 시작 상태, 정책 입력이 다른 실험이다. [스매시 특화 비교](results/runs/20261130-tactics-comparison-codex/smash_specialist.csv)

네 방향 인접 구획으로 균등하게 벗어나는 타구를 가정했다. 타구 종류와 자연 종료 확률은 유지하고, 계속 전이에서는 실제 도착 구획으로 양측 이동 비용과 다음 상태를 갱신했다. 목표 정확도가 80%일 때 완전 도착 조건 대비 Bellman의 모형 승리 가치는 -3.52%p 및 -3.95%p, CQL은 -0.08%p 및 -0.24%p 변했다. 이동 후 계속 전이의 실행 구획 중 학습에서 해당 이력·행동을 한 번도 보지 못한 비율은 Bellman 5.76% 및 5.31%, CQL 6.34% 및 6.22%였다. 추천 행동의 지원 건수와 실행 구획의 지원 건수는 별도로 집계했다. 예시의 한 타구 오차 계산에서는 후속 정책을 고정하고, 관측이 10건 이상인 추천 중 변동이 있는 경우와 없는 경우를 보여 준다. [착지 오차](results/runs/20261130-tactics-comparison-codex/shot_placement.csv) · [관측 지원](results/runs/20261130-tactics-comparison-codex/action_support.csv) · [대표 추천](results/runs/20261130-tactics-comparison-codex/examples.csv)

### 자연 득점과 기대 소비량

고정 상대와 시간에 따라 변하지 않는 strict 종료확률을 사용했다. 정책의 목적은 자연 득점 확률에서 자기의 기대 비용에 가중치를 곱한 값을 뺀 것으로 정의했다. 종료 타구에는 타격비용, 계속 타구에는 관측된 전이 구조에 대응하는 타격·이동 비용을 적용했다. 공통 학습 도입부의 첫 세 타구 비용을 최종 기대비용에 포함했다. 각 비용 모형에서 가중치 14개가 생성한 결정론적 후보를 평가했다. 득점률은 자연 종료에서 얻은 득점으로 계산했다.

| 비용 모형 | 비용을 가장 중시한 후보 | 자연 득점을 최대화한 후보 |
|---|---:|---:|
| M0_v2 | 246.37 J/kg, 65.20% | 324.43 J/kg, 67.84% |
| M3_v2 | 249.21 J/kg, 65.19% | 328.37 J/kg, 67.84% |

각 후보의 득점과 소비량은 고정 정책 방정식으로 평가했다. 조건마다 4,096회의 독립 시행에서 양측 비용과 승리 가치 오차가 표준오차의 1.78배 이내였다. 비용 축은 타격·이동 비용 대리량이며, 기대 비용 기준에서는 개별 랠리의 소비량이 평균보다 클 수 있다. [정책별 득점·자기와 상대의 비용·길이](results/runs/20261130-tactics-comparison-codex/cost_win_frontier.csv)

```powershell
python run.py exec -m src.research_tactics --run-id TACTICS_RUN --trials 4096 --seed 20261130
```

[실행 기록](results/runs/20261130-tactics-comparison-codex/RUN.json)

#### 같은 비용 가중치에서의 정책 비교

학습 전이와 고정 상대에서 각 비용 모형의 무가중 정책을 기준으로, 자기 비용 가중치 0.0002를 적용한 정책의 차이를 계산했다.

| 비용 모형 | 자연 승리 가치 변화 | 자기 비용 변화 | 상대 비용 변화 |
| --- | ---: | ---: | ---: |
| M0_v2 | −0.209%p | −24.59 J/kg | −33.31 J/kg |
| M3_v2 | −0.207%p | −25.58 J/kg | −36.01 J/kg |

이 표는 기존 교차 대전·착지 오차 시험과 함께 학습 전이에서 수행한 보완 분석이다. 시험 전이로 재평가한 후속 Bellman 실험은 동결 정책과 평가 시작점이 따로 정의되어 있으므로 각 실행의 비교 범위에 맞추어 해석한다. [기존 가중치별 결과](results/runs/20261130-tactics-comparison-codex/cost_win_frontier.csv)

### 제출용 시각 자료

[제출용 그림과 표](manuscript_figures.md)에 반코트와 상태 전이, 거리 검증, 비용 집계, 예산별 정책 차이, 대표 4타 사례를 포함한 본문 그림 8개와 상세 비교 그림 6개를 정리했다. 재표집 그림은 0%p 기준을 두고 물결 표시로 관측값이 없는 축 구간을 줄였다. [실행 기록](results/runs/20261130-manuscript-layout-codex/RUN.json)에 재생성 명령과 입력·출력 해시를 남겼다.

후속 본문 그림에는 종료 승패 816타구의 로그손실, 강제 소진 규칙 제거에 따른 첫 타구 추천과 자연 승리 가치, 학습·시험 전이에서의 자기 비용과 승리 가치를 넣었다. [후속 그림 실행](results/runs/20261201-followup-figures-codex/RUN.json)에서 각 그림의 입력 표를 확인할 수 있다.


### M0에서 직전 상대 구종을 반영한 벨만 추천

같은 수신 구획에서도 직전 상대 구종에 따라 응답을 달리하면 선수의 실제 선택과 더 잘 맞는지, 이때 예산 소진을 포함한 기존 승패 보상이 얼마나 달라지는지 조사했다. 고정 학습 전이·상대 분포와 M0 운동비용을 사용했다. 학습 62경기에서 상대와 타구자가 교대한 연속 수신 38,603건을 한 번씩 세었다. 종료된 응답도 집계했다. 구획별 구종 분포는 가까운 네 구획의 주변 분포로 평활했다. 직전 구종을 포함한 셀에는 같은 구획의 응답 분포와 같은 구역·직전 구종의 분포를 함께 사용했다. 각 단계의 가상 관측 수는 8이다.

수신 상황을 $c$, 응답을 $a$로 두고 추천할 때마다 $\lambda\log[\max_b p(b|c)/p(a|c)]$를 가치에서 차감했다. 목표 구획을 포함한 기존 행동 지원을 유지했다. 검증 14경기의 중앙 예산에서 현재 최선 구종과 더 자주 관측된 구종의 순위가 처음 뒤집히는 양을 계산했다. 적격 3,371타구 중 유한한 임계값을 가진 2,663타구에서 경기별 중앙값을 구한 뒤 경기 간 중앙값 **0.02738787**을 공통 강도로 정했다. 두 보정 정책 모두 이후 자신의 차례에 받을 감점까지 포함해 벨만 방정식을 다시 풀었다. 상대는 기존 경험 분포로 응답한다. 모의 성적은 원래 승패 보상(승리 1, 패배 0, 동시 소진 0.5)으로 계산했다. [학습 셀별 분자·분모와 평활 확률](results/runs/20261209-m0-incoming-v1/calibration/response_counts.csv) · [강도 결정 기록](results/runs/20261209-m0-incoming-v1/calibration/calibration.json)

#### 실제 응답과의 일치

양측 예산 p50에서 시험 15경기의 네 번째 이후 타구 중 양측 잔량이 양수인 같은 3,631타구를 비교했다. 한 타구는 한 번만 포함했다. 구획만 반영한 정책에 직전 구종을 더했을 때 적중률 차이는 **+10.44%p [+9.10, +11.70]**였다. 괄호 구간은 경기 단위 쌍체 재표집 2,000회의 95% 구간이다. 16가지 예산 조합에서도 각 타구의 총가중치를 1로 맞춘 결과는 **+11.77%p [+10.59, +12.93]**였다.

| 실제 시험 타구 | 관측 | 기존 벨만 | 구획 | 구획과 직전 구종 |
|---|---:|---:|---:|---:|
| 구종 적중 | — | 19.66% (714/3,631) | 30.71% (1,115/3,631) | 41.15% (1,494/3,631) |
| 스매시 뒤 맞스매시 | 0.00% (0/479) | 8.35% (40/479) | 14.20% (68/479) | 0.21% (1/479) |
| 스매시 뒤 수비 | 94.15% (451/479) | 9.60% (46/479) | 33.19% (159/479) | 90.81% (435/479) |
| 드롭 뒤 하이클리어 | 0.00% (0/339) | 2.36% (8/339) | 1.18% (4/339) | 0.00% (0/339) |
| 드롭 뒤 언더클리어 | 13.86% (47/339) | 12.98% (44/339) | 7.37% (25/339) | 2.36% (8/339) |
| 헤어핀 뒤 하이클리어 | 0.00% (0/895) | 0.11% (1/895) | 0.11% (1/895) | 0.00% (0/895) |
| 헤어핀 뒤 언더클리어 | 45.70% (409/895) | 43.46% (389/895) | 54.41% (487/895) | 63.24% (566/895) |

스매시를 받은 뒤 수비 타구의 추천 비율은 실제 빈도에 가까워졌다. 반면 드롭 뒤 언더클리어의 추천은 관측 빈도보다 낮아졌고 헤어핀 뒤 언더클리어의 추천은 관측 빈도보다 높아졌다. 전체 적중률의 개선과 구종별 응답 빈도의 일치는 서로 다른 측정값이다. 학습과 평가 모두 4타 이후 비서브 수신으로 제한한 별도 빈도 예측에서 시험 7,197타구의 적중률은 45.46%에서 53.38%로 높아졌다. 이 분석은 빈도 분포 자체를 평가했다. [쌍체 구간](results/runs/20261209-m0-incoming-v1/logged_paired_differences.csv) · [전체 수신·응답·구획 조합](results/runs/20261209-m0-incoming-v1/logged_all_combinations.csv) · [비서브 수신 민감도](results/runs/20261209-m0-incoming-v1/calibration/nonservice_frequency_sensitivity.csv)

문제 발견 당시 제시된 맞스매시 추천 38.6%, 실제 0/391의 표본 선정 조건은 확인되지 않았다. 표 16과 이번 실험에서 사용하는 정책·예산과 PR #39의 일반·악셀센 상대 모형은 실행과 표본이 다르다. 이번 주 비교의 분모는 479건이다. [분모 대조](results/runs/20261209-m0-incoming-v1/calibration/discovery_denominator_audit.csv) · [타구별 실제·추천 행동](results/runs/20261209-m0-incoming-v1/logged_predictions.parquet)

#### 같은 시작 표본에서의 모의 성적

네 번째 타구가 시작되는 표 16의 공통 범위에서 기존과 같은 학습 경기 시작 이력, 양측 잔량, 실제 세 번째 구종과 난수를 사용했다. 16개 예산 조합에 두 시작 차례를 적용해 정책별 32조건에서 각각 20,000회를 종료까지 진행했다. 기존 벨만의 640,000회에서 첫 행동, 종료 원인, 보상이 모든 시행에서 보관본과 일치했다. [기준선 재현](results/runs/20261209-m0-incoming-v1/rollout_baseline_reproduction.csv)

| 정책 | 평균 보상 × 100 | 상대만 소진 | 자신만 소진 | 동시 소진 | 자연 득점 | 자연 실점 |
|---|---:|---:|---:|---:|---:|---:|
| 기존 벨만 | 69.28 | 34.79% | 13.11% | 2.37% | 33.31% | 16.42% |
| 수신 구획 | 67.71 | 35.47% | 13.16% | 2.52% | 30.98% | 17.87% |
| 수신 구획과 직전 구종 | 65.72 | 35.83% | 13.98% | 2.58% | 28.60% | 19.01% |

직전 구종 보정과 기존 벨만의 평균 보상 차이는 **-3.56%p [-3.63, -3.48]**, 상대만 소진한 비율의 차이는 **+1.05%p [+0.98, +1.11]**였다. 구획 보정에 직전 구종을 더한 평균 보상 차이는 -1.99%p [-2.05, -1.93]였다. 자연 득점으로 끝난 비율이 33.31%에서 28.60%로 4.71%p 줄어, 상대 소진이 늘어난 효과보다 컸다. 구간은 학습한 모형을 고정하고 같은 시행의 차이를 32개 조건에 동일 가중하여 계산한 몬테카를로 95% 구간이다. 표 16의 고정 53차원 CQL 평균 56.17에 대한 단순 산술 차이는 기존 13.11%p에서 보정 후 9.55%p가 된다. CQL에는 새 정보를 제공하거나 재학습하지 않았다. 실제 경기에서 이 정책을 따를 때의 승률과 대사 비용은 별도 측정이 필요하다. [조건별 기대보상과 종료](results/runs/20261209-m0-incoming-v1/rollout_conditions.csv) · [쌍체 차이](results/runs/20261209-m0-incoming-v1/rollout_paired.csv)

감점 0에서 기존 p25/p25 격자와 확장 격자의 235,929,600개 값이 일치했다. 두 보정 정책의 독립 표본 잔차 최댓값은 1.3e-15였고, 선정 질의의 최대 세분화 차이 0.01401과 격자와 정확 비용 모의실험에서 감점을 포함한 가치의 최대 차이 0.00968은 사전에 정한 허용값 0.02 이내였다. 총 1,920,000회, 모의 타구 7,111,864건의 전체 원자료로 집계를 검증했다. [수치 검증](results/runs/20261209-m0-incoming-v1/numerical_validation.csv) · [재현·다운로드 안내](INCOMING_M0_REPRODUCTION.md) · [실행 기록](results/runs/20261209-m0-incoming-v1/RUN.json)

![시험 타구의 구종 적중률과 맞스매시 추천율 및 모의 랠리의 보상과 상대 소진율](results/runs/20261209-m0-incoming-v1/m0_response_comparison.png)

왼쪽 두 패널의 막대는 시험 경기 단위 95% 재표집 구간이다. 오른쪽의 채운 점은 평균 보상의 백분율 환산값, 빈 점은 상대만 소진한 비율이다.

모의 랠리에서 추천자에게 상대 스매시가 온 차례만 다시 세면 맞스매시 추천은 기존 80,602/185,622건(43.42%), 구획 보정 95,320/170,636건(55.86%), 직전 구종 보정 8,666/161,626건(5.36%)이었다. 정책에 따라 랠리 전개가 달라지므로 세 분모는 서로 다르다. [모의 수신 구획·직전 구종별 전체 추천](results/runs/20261209-m0-incoming-v1/rollout_response_all.csv)

#### 계산 자원

최근 세 구획과 잔량이 같은 상대 차례에서는 고정 경험 정책의 선택 확률이 동일하다. 이 성질을 이용해 추천자 차례에는 직전 구종 8개, 상대 차례에는 공통 가치 하나를 저장했다. 가장 큰 새 격자는 **9.88GB**였다. 두 보정 정책의 격자 풀이 시간을 합치면 38.81분이며 병렬로 진행한 구간을 포함한다. 기존 정책의 첫 조건 파일을 저장한 때부터 마지막 새 격자의 검증 완료까지는 24.69분이었다. 코드 작성, 원자료 업로드 및 사후 검증 시간은 이 구간 밖에 있다. 세 정책의 타구·랠리 원자료 ZIP 합계는 288,443,896바이트다. 전력량은 실측하지 않았다. [자원 기록](results/runs/20261209-m0-incoming-v1/resources.json) · [공개 파일별 크기·SHA-256·다운로드](results/runs/20261209-m0-incoming-v1/release_assets.csv)
