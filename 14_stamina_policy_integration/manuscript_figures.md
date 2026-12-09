# 제출용 그림과 표

M0와 M3는 각각 M0_v2와 M3_v2 통합 비용 모형이다. 비용은 이동·타격 대리량이며, 모형 승리 가치는 지정한 종료 및 예산 판정에 따른 평균이다.

### Z8에서 수신 구종과 스매시 응답 감점

방법 §6.3에서 직전 구종을 상태에 포함하는 이유를 설명할 때 배치한다. Z8 수신 뒤 스매시로 응답한 횟수와 추천 감점. 왼쪽의 분모는 해당 구종을 Z8에서 받은 학습 타구 수다. 스매시 수신 뒤에는 0/925건, 하이클리어 수신 뒤에는 138/394건, 구종을 합치면 363/2,244건이었다. 오른쪽은 같은 스매시 후보에 약·중·강 계수를 적용한 감점이다. 회색은 수신 구획만으로 계산했다. 두 패널의 기호는 같은 조건을 가리킨다.

[벡터 PDF](results/figures/z8_response_penalty/z8_response_penalty.pdf) · [320 dpi PNG](results/figures/z8_response_penalty/z8_response_penalty.png)

### 중앙값 예산에서 모의 랠리의 보상과 종료 원인

결과 §7.12의 마지막에 상대 모형을 교체한 p50/p50 실험으로 배치한다. 양측 초기 예산이 중앙값인 환경 C에서 일반 상대의 응답 분포를 고정했다. 모형마다 같은 A/B 시작 표본 4만 회에 강 보정 벨만과 기존 53차원 CQL의 다섯 체크포인트를 적용했다. (a) 승리 1, 패배 0, 동시 소진 0.5의 평균을 100배 한 값. (b) 시작 표본과 난수를 짝지어 계산한 벨만과 CQL의 차이 및 95% 몬테카를로 구간. (c) 전체 모의 랠리에서 다섯 종료 원인이 차지한 비율. 타구 득실과 예산 소진을 각각 표시했다.

[벡터 PDF](results/figures/paired_policy_outcomes/paired_policy_outcomes.pdf) · [320 dpi PNG](results/figures/paired_policy_outcomes/paired_policy_outcomes.png)

## 본문 권장 순서

| 그림 | 배치와 캡션 | 파일 |
|---|---|---|
| Rally State and Transitions | 3장. 수신자 기준의 단식 반코트와 세 도착 구획의 상태 갱신. A가 타구한 예로 계속 시 차례 교대와 종료 시 A 기준 득실점을 표시한다. 구획 밖이나 네트로 종료하면 Z0을 기록한다. | [PNG](results/runs/20261130-manuscript-layout-codex/rally_state.png) · [PDF](results/runs/20261130-manuscript-layout-codex/rally_state.pdf) |
| Path Length and Prediction Error | 4장 또는 7.1절. 왼쪽은 직선거리와 이동 경로의 개념도다. 오른쪽은 BFMD 시험 2경기의 선수 구간 946개에서 영상 추적 경로에 대한 직선거리 기준과 선택한 Gamma 초과거리 모형의 MAE·RMSE를 비교한다. | [PNG](results/runs/20261130-manuscript-layout-codex/path_error.png) · [PDF](results/runs/20261130-manuscript-layout-codex/path_error.pdf) |
| Rally Cost Accounting | 4.8절. 첫 세 타구마다 타구자에게 타격 비용을 배정하고, 다음 타구까지 양측 이동 비용을 배정한다. 네 번째 타구 직전 잔여 예산부터 전략을 적용한다. | [PNG](results/runs/20261130-manuscript-layout-codex/cost_accounting.png) · [PDF](results/runs/20261130-manuscript-layout-codex/cost_accounting.pdf) |
| Rally Outcomes | 7.6절. 공통 시작 범위의 환경 C에서 정책별 종료 원인을 나눈다. 32조건을 동일 가중하고 조건당 20,000회를 시행했다. CQL은 5개 학습 시드를 평균했다. | [PNG](results/runs/20261130-manuscript-layout-codex/rally_outcomes.png) · [PDF](results/runs/20261130-manuscript-layout-codex/rally_outcomes.pdf) |
| Policy Gap by Budget | 7.6절. 환경 C의 공통 시작 범위에서 상대·자기 예산별 Bellman–CQL 차이(%p). 각 칸은 전략 선수가 A인 경우와 B인 경우를 동일 가중하고 CQL은 5개 시드를 평균했다. 테두리는 양측 예산이 같은 조건이다. | [PNG](results/runs/20261130-manuscript-layout-codex/budget_gap.png) · [PDF](results/runs/20261130-manuscript-layout-codex/budget_gap.pdf) |
| Fourth-Shot Options | 7.7절. M0의 실제 시작 이력 2–7–10과 동등 P25 예산에서 기존 Bellman의 수비 Z16과 새 Bellman의 스매시 Z7을 표시한다. 두 막대는 각각 해당 타구를 고른 뒤 Bellman을 따를 때의 환경 C 가치다. 구획은 추천 목표를 나타낸다. | [PNG](results/runs/20261130-manuscript-layout-codex/rally_example.png) · [PDF](results/runs/20261130-manuscript-layout-codex/rally_example.pdf) |
| Policy Gap after Match Resampling | 7.8절. P25·P50의 각 점은 62개 학습 경기를 한 번 재표집한 환경의 정책 격차다. 선은 100회 결과의 2.5–97.5 백분위수, 큰 점은 중앙값이다. 물결은 0%p 기준과 관측값 사이의 빈 구간을 생략한 표시이며 모든 재표집 점과 구간을 보존한다. | [PNG](results/runs/20261130-manuscript-layout-codex/match_resampling.png) · [PDF](results/runs/20261130-manuscript-layout-codex/match_resampling.pdf) |
| Scoring and Rally Cost | 7장 말미. 자연 종료 시 득점 확률과 첫 타구부터 센 평균 비용. 각 비용 모형에서 가중치 14개로 계산한 비지배 정책을 표시한다. 선은 점의 순서를 나타낸다. | [PNG](results/runs/20261130-manuscript-layout-codex/scoring_and_cost.png) · [PDF](results/runs/20261130-manuscript-layout-codex/scoring_and_cost.pdf) |

[본문용 표 4개](results/runs/20261130-manuscript-layout-codex/manuscript_tables.md)는 표본 수, 예산 분위수, 시험 예측 로그 손실, 정책 승리 가치를 담는다.

### 후속 검증을 반영한 본문 그림

| 그림 | 배치와 캡션 | 파일 |
|---|---|---|
| First-shot Recommendations and Natural Scoring | 기존 예산 규칙과 자연 종료 정책의 첫 타구를 비교한다. 시험 15경기에서 추정한 전이, 누적 부하 계수를 끈 조건, 64구간 기존 정책을 사용했다. 자연 종료 가치의 구간은 시험 시작 경기 단위 재표집 결과다. 이전 에너지 전략 그림과 평가 기준이 달라 본문에 두 기준을 명시한다. | [PNG](results/runs/20261201-followup-figures-codex/natural_end_budget.png) · [PDF](results/runs/20261201-followup-figures-codex/natural_end_budget.pdf) |
| Natural Scoring and Own Cost | 각 점은 학습 전이에서 계산한 가중치별 정책이다. 왼쪽과 오른쪽은 학습 및 시험 전이에서 각각 평가했다. 마름모는 비용 가중치 0.0002다. 두 평가 모두에서 자기 비용이 감소했고 승리 가치 변화는 서로 다른 방향이었다. | [PNG](results/runs/20261201-followup-figures-codex/natural_end_cost.png) · [PDF](results/runs/20261201-followup-figures-codex/natural_end_cost.pdf) |
| Conditional Win/Loss Prediction | 종료 타구 816개의 동일한 승패 로그손실이다. 오른쪽은 같은 전술 정보를 사용한 A에 직전 이동을 추가한 B의 차이와 경기 단위 95% 구간이다. | [PNG](results/runs/20261201-followup-figures-codex/conditional_movement.png) · [PDF](results/runs/20261201-followup-figures-codex/conditional_movement.pdf) |

[후속 그림 실행 기록](results/runs/20261201-followup-figures-codex/RUN.json)에 입력 스냅샷과 해시를 기록했다.

## 분석 근거로 함께 제공하는 그림

| 그림 | 배치와 캡션 | 파일 |
|---|---|---|
| Head-to-Head Policy Comparison | 지원 제한 경험, Bellman, CQL의 교차 대전. 행 정책이 적용되는 선수가 네 번째 타구를 친다. P25·P50과 두 타구 차례를 평균했고 조건·시드 조합당 4,096회를 시행했다. | [PNG](results/runs/20261130-manuscript-layout-codex/policy_matchups.png) · [PDF](results/runs/20261130-manuscript-layout-codex/policy_matchups.pdf) |
| Forecast Calibration | 시험 자료의 랠리 종료 6,967건과 종료 조건부 득점 816건에서 관측 빈도와 비교한다. 그래프에는 관측 10건 이상인 확률 구간을 표시한다. | [PNG](results/runs/20261130-manuscript-layout-codex/forecast_calibration.png) · [PDF](results/runs/20261130-manuscript-layout-codex/forecast_calibration.pdf) |
| Target Accuracy | 가정한 목표 도달률 100·90·80%에서 완전 도달 대비 모형 승리 가치 변화. 두 동등 예산과 첫 타구 차례를 평균한다. | [PNG](results/runs/20261130-manuscript-layout-codex/placement_sensitivity.png) · [PDF](results/runs/20261130-manuscript-layout-codex/placement_sensitivity.pdf) |
| Cost by Shot | 학습 경기의 비용 원장에서 1–20타에 도달한 사례의 타구 직전 누적량 중앙값과 사분위 범위. 점선은 4타 전략 시작이다. | [PNG](results/runs/20261130-manuscript-layout-codex/cost_by_shot.png) · [PDF](results/runs/20261130-manuscript-layout-codex/cost_by_shot.pdf) |
| Hitter and Opponent Load | 고정 Q 적합 결과의 M0 예시. 타구별로 지원 표본이 가장 많은 상태와 타구 차례를 고정한다. 한 선수의 누적량은 해당 타구의 전체 학습 지원 표본에서 구한 5–95백분위 범위에서 바꾸고, 다른 선수의 누적량은 같은 모집단의 중앙값으로 둔다. | [PNG](results/runs/20261130-manuscript-layout-codex/conditional_response.png) · [PDF](results/runs/20261130-manuscript-layout-codex/conditional_response.pdf) |
| Recommended Targets | M0의 환경 C 공통 범위에서 각 정책이 고른 목표 구획의 비율. 타구 종류를 합하고 CQL은 5개 시드의 평균 분포를 사용한다. | [PNG](results/runs/20261130-manuscript-layout-codex/recommended_zones.png) · [PDF](results/runs/20261130-manuscript-layout-codex/recommended_zones.pdf) |

## 영상 사진 자료

[기존 코트·선수 위치 검토 패널](../08_bfmd_kinematics/results/bfmd_zago/calibration/hit_alignment_overlay.png)은 BFMD 주석과 실제 경기 영상 프레임을 대조한 자료다. 전체 코트가 보이는 패널에서 코트 모서리, 선수 검출 범위, bbox 하단 중심으로 정의한 위치를 설명할 수 있다. 자료 출처는 [BFMD](https://github.com/Ning-D/BFMD)와 [원 경기 영상](https://www.youtube.com/watch?v=PSEgVtdtLJ0)이다. 사진 재수록은 원 영상 사용 조건을 확인한 뒤 결정한다.

## 재생성

```powershell
python run.py exec -m src.research_paper_figures --run-id FIGURES_RUN --validation 20261130-confirmed-validation-codex --bootstrap 20261130-cluster-refits-codex --tactics 20261130-tactics-comparison-codex
```

[최신 실행 기록](results/runs/20261130-manuscript-layout-codex/RUN.json)에 입력과 출력 SHA256이 있다. [이전 그림 실행](results/runs/20261130-paper-figures-codex/RUN.json)도 보존한다. 공통 색상·패널 표기·출력 형식은 [AgentFigureGallery 논문용 예시](https://github.com/Dsadd4/AgentFigureGallery/tree/main/examples/plot_type_examples)를 참고했다.


## 드물게 관측된 응답의 정책별 비교

| 그림 | 캡션 | 파일 |
|---|---|---|
| 시험 경기 네 사례 | 시험 15경기에서 중앙 예산(p50/p50)에 적격인 동일 수신 상태(M0 3,631타, M3 3,615타)에서의 구종별 추천률. 막대마다 해당 직전 구종을 받은 타구 수가 분모다. CQL 값은 시드 42–46의 평균이다. 채운 막대는 M0, 테두리만 표시한 막대는 M3다. 점은 0%다. 패널마다 비율 축의 범위가 다르다. | [PDF](results/runs/20261209-cql-response-comparison-v1/test_receipts_examples.pdf) · [PNG](results/runs/20261209-cql-response-comparison-v1/test_receipts_examples.png) |
| 모의 랠리의 첫 추천 | 환경 C의 네 번째 타구에서 직전 구종별 추천률. 비용 모형마다 공통 32조건, 조건당 2만 개 시작 상태를 사용하였다. 같은 직전 구종에 해당하는 시작 상태 수가 분모다. CQL은 5개 고정 정책의 평균이다. 채운 막대는 M0, 테두리 막대는 M3이며 점은 0%다. | [PDF](results/runs/20261209-cql-response-comparison-v1/simulation_fourth_examples.pdf) · [PNG](results/runs/20261209-cql-response-comparison-v1/simulation_fourth_examples.png) |

[희귀 11개 조합의 도판, 전체 빈도표, 논문 반영 문안](RARE_RESPONSE_COMPARISON.md)


## 직전 상대 구종을 추가한 CQL

| 그림 | 캡션 | 파일 |
|---|---|---|
| CQL의 직전 구종 입력 | 시험 경기의 스매시 수신, 같은 모의 랠리의 첫 추천과 전체 추천 차례에서의 맞스매시 비율, 원래 모의 기대보상. 채운 막대는 M0, 테두리 막대는 M3이다. CQL은 5개 학습 시드의 평균이다. Incoming은 수신 구획과 직전 구종으로 감점한 벨만이다. 점은 0%이다. | [PDF](results/runs/20261209-cql-incoming-v1/cql_incoming_comparison.pdf) · [PNG](results/runs/20261209-cql-incoming-v1/cql_incoming_comparison.png) |
