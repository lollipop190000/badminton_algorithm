# 16. 수신 성공·실패와 회복 가능한 운동 용량

## 1. 원인 / 하는 이유 / 개요

전체 에너지 소진 강제 패배를 없애고 실제 수신 시점의 요구량과 가용 운동 용량을 비교했다.
**현 자료에서는 장기·단기 체력의 생리 파라미터와 피로성 수신 실패 시점을 식별하지 못했다.**
네 용량군의 최선 검증 우도는 기준 A와 같고 소모·회복의 추가 효과는 채택되지 않았다.
이를 성공으로 과장하지 않고, 실제 종료·성공·착지 데이터 구축, 실행한 proxy 피팅,
확률 보존 C/D와 네 자원 Bellman의 구조적 시나리오 결과를 구분해 제공한다.

Issue [#28](https://github.com/lollipop190000/badminton_algorithm/issues/28).
시작 main `2ec5c059b3108a6a1e6992086fb2885a0efa04a7`. 기존 연구·비용표·팀원 브랜치를 보존했다.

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

[전체 그림 및 관측 범위](results/runs/20261202-capacity-v2/FIGURES.md), [복구 후 수치 검증](results/runs/20261202-capacity-v2/verification.json), [추가 MC 검증](results/runs/20261202-recovery-verification/mc_verification.csv).

| stage | status | reason |
| --- | --- | --- |
| 0 | PASS_WITH_LIMITATIONS | main/PR·分할·시계·비용 재현. 과거 시험 재사용. |
| 1 | PASS_WITH_LIMITATIONS | 실제 종료 라벨·원본 CSV·BFMD 착지 주석 감사. 피로 원인 확정 라벨 없음. |
| 2 | PASS_WITH_LIMITATIONS | 거리 부하와 원 B_hat 분리. ShuttleSet 개별 X 항은 미식별. |
| 3 | SCENARIO_ONLY | 양의 회복 상한 하한·소모·회복 및 경계 구현. 생리 상태 실측 아님. |
| 4 | BLOCKED | 성공 제약 및 후보 피팅 실행. 실제 운동 한계·피로 원인·최소 요구량 식별 기준 불충족. |
| 5 | PASS_WITH_LIMITATIONS | W/L/C 전체 우도·확률 보존·대조군 비교 완료. C 추가 예측력 미확인. |
| 6 | SCENARIO_ONLY | E_A/E_B/S_A/S_B 격자 Bellman. 전체 세 구획은 성긴 자원 격자, 더 조밀한 격자는 축소 이력. |
| 7 | SCENARIO_ONLY | D1 타구자 직접 효과, D_raw 리시버 중복 민감도 분리. |
| 8 | PASS_WITH_LIMITATIONS | 동결 C 하에서 D 검증. 추가 효과 채택 기준 미통과. |
| 9 | SCENARIO_ONLY | 동일 환경 교차 평가·공통 난수 Monte Carlo. 실제 인과적 승률 아님. |
| 10 | PASS_WITH_LIMITATIONS | 자료 제외 3경기 동결 예측, 파라미터·격자·순서 민감도. 새 생리학 독립 검증 없음. |
| 11 | PASS_WITH_LIMITATIONS | 코드·결과·검증·게시 기록. 원영상/원본 cache 재배포 안 함; PR/CI는 publication.json 확인. |

### 실제 사건과 피팅

| 사건 | n |
| --- | --- |
| C | 57522 |
| L | 3847 |
| U | 1825 |
| M | 183 |
| X | 33 |

착지 라벨1,830개 중 승자 일치 후보1,825개. 자연 실책3,847개, 판단 착오183개,
불일치/결측33개다. 후보는 피로 원인 양성이 아니다. BFMD 새 종료 감사:
`{"matches": 12, "rallies": 1053, "manual_bounce_times": 964, "landing_position_proxies": 898, "return_failure_candidates": 27, "classes": {"other_or_ambiguous": 1019, "U_candidate": 27, "net_actor_loss": 7}, "verified_fatigue_causes": 0, "demand_scope": "landing-directed conditional proxies; earlier interception/initial velocity/reaction/reach not identified", "independence": "all BFMD matches previously used for cost transfer development/evaluation; not independent end-to-end validation"}`.

| model | n | log_loss | brier |
| --- | --- | --- | --- |
| A | 7143 | 0.39023528 | 0.19658014 |
| B_existing_F1_M0 | 7143 | 0.39047401 | 0.19676455 |
| C_static | 7143 | 0.39023528 | 0.19658014 |
| C_no_recovery | 7143 | 0.39023528 | 0.19658014 |
| C_recovery | 7143 | 0.39023528 | 0.19658014 |
| C_long_short | 7143 | 0.39023528 | 0.19658014 |
| D1 | 7143 | 0.39099131 | 0.19668435 |

선택된 C 후보들은 시험 실제 성공 수신9,030건 중 불가능 오판0건이었다.
그러나 큰 용량으로 모든 관측을 허용한 평탄한 해이며 실패 예측 성공을 의미하지 않는다.
E0/S0/τ의 생리학적 점추정·신뢰구간은 NA다. 장기 연결 C의 near-optimal 대리 척도
범위는 E0≈2,253~11,266 J/kg, S0≈131~261 등가m, τ=30~300초이며 **신뢰구간이 아니다**.
ShuttleSet의 확정 요구량이 없으므로 실제 실패 시점 정확/±1/±2 일치는 NA다.

D의 검증 개선은 약0.000257로 채택 기준0.001에 못 미치고 경기 구간도0을 포함한다.
시험에서는 오히려 손실이 커졌다. 새 파라미터를 좋은 Bellman 승률로 골라 내지 않았다.
별도 조별리그3경기1,249타구에서도 C는 A와 동일 예측이었다.

### C/D 최적 전략과 수치 검증

| environment | policy | value | start_rallies | energy_points | short_points | residual | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | A | 0.62327508 | 830 | 2 | 3 | 8.508376e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| A | C_raw | 0.60712992 | 830 | 2 | 3 | 8.7573796e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| A | D1_scenario | 0.6069367 | 830 | 2 | 3 | 8.5416738e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| A | empirical | 0.50047288 | 830 | 2 | 3 | 8.3890901e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| A | immediate_W | 0.6088458 | 830 | 2 | 3 | 7.418289e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| C_raw | A | 0.59445987 | 830 | 2 | 3 | 7.5399156e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| C_raw | C_raw | 0.60017681 | 830 | 2 | 3 | 6.0523024e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| C_raw | D1_scenario | 0.60016637 | 830 | 2 | 3 | 7.3198615e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| C_raw | empirical | 0.49932463 | 830 | 2 | 3 | 6.6559249e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| C_raw | immediate_W | 0.58560336 | 830 | 2 | 3 | 6.3868385e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| D1_scenario | A | 0.5937935 | 830 | 2 | 3 | 7.4865537e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| D1_scenario | C_raw | 0.59939913 | 830 | 2 | 3 | 7.0152453e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| D1_scenario | D1_scenario | 0.59941017 | 830 | 2 | 3 | 6.0334743e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| D1_scenario | empirical | 0.49932028 | 830 | 2 | 3 | 6.6033241e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |
| D1_scenario | immediate_W | 0.58482628 | 830 | 2 | 3 | 6.4139843e-09 | SCENARIO_ONLY_COARSE_FULL_HISTORY_GRID |

이 표는 전체 세 구획(4096)·차례와 네 자원을 포함한 **성긴 보간 격자의 시나리오**다.
더 조밀한 자원 격자 및 이력 축소 결과·공통 난수 MC·쌍체 차이·검열·민감도는
[results/runs/20261202-capacity-v2](results/runs/20261202-capacity-v2)에 있다. `computed_buildup_trace.csv`는 실제 계산한 C 정책의 고정 seed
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
