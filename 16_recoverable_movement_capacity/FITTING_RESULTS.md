# 실제 실행한 피팅 결과

선택된 C 대조군: **static**. 모든 용량군의 검증 최소 NLL은 기준 A와 같다.
체력 소모·회복의 추가 효과 채택 기준을 통과하지 못했다. 유한한 한 최적점이 있다는
사실을 E0/S0/τ가 식별됐다는 증거로 사용하지 않는다.

| model | n | log_loss | brier |
| --- | --- | --- | --- |
| A | 7143 | 0.39023528 | 0.19658014 |
| B_existing_F1_M0 | 7143 | 0.39047401 | 0.19676455 |
| C_static | 7143 | 0.39023528 | 0.19658014 |
| C_no_recovery | 7143 | 0.39023528 | 0.19658014 |
| C_recovery | 7143 | 0.39023528 | 0.19658014 |
| C_long_short | 7143 | 0.39023528 | 0.19658014 |
| D1 | 7143 | 0.39099131 | 0.19668435 |

공통 시험 분모는 M/X 제외 후 7,143타구다. 원 PR24의7,164와 다른 종료 라벨 분모를
명시하고 같은 표에서 직접 비교하지 않는다.

| model | split | difference_vs_A | low95 | high95 | adopted |
| --- | --- | --- | --- | --- | --- |
| A | test | 0 | 0 | 0 | False |
| A | validation | 0 | 0 | 0 | False |
| B_existing_F1_M0 | test | 0.00023872189 | -0.00056982131 | 0.001230954 | False |
| B_existing_F1_M0 | validation | 0.00042450466 | -0.0011655505 | 0.0021821507 | False |
| C_static | test | 1.124231e-17 | -2.2827622e-19 | 2.5956966e-17 | False |
| C_static | validation | 3.3657495e-18 | -4.8270211e-18 | 1.0352764e-17 | False |
| C_no_recovery | test | 1.124231e-17 | -1.51426e-18 | 2.7186975e-17 | False |
| C_no_recovery | validation | 3.3657495e-18 | -5.3108948e-18 | 1.0463883e-17 | False |
| C_recovery | test | 1.124231e-17 | -4.0534925e-19 | 2.5100666e-17 | False |
| C_recovery | validation | 3.3657495e-18 | -6.8263493e-18 | 1.1182281e-17 | False |
| C_long_short | test | 1.124231e-17 | -1.2284742e-18 | 2.5979289e-17 | False |
| C_long_short | validation | 3.3657495e-18 | -5.3055969e-18 | 1.0383677e-17 | False |
| D1 | test | 0.00075602418 | -8.1181297e-06 | 0.0016361905 | False |
| D1 | validation | -0.00025714127 | -0.00091605664 | 0.00033423369 | False |

| variant | parameter | near_optimal_min | near_optimal_max | near_optimal_candidates |
| --- | --- | --- | --- | --- |
| long_short | E0 | 2253.1932 | 11265.966 | 13 |
| long_short | S0 | 130.59753 | 261.19507 | 13 |
| long_short | tau | 30 | 300 | 13 |
| no_recovery | E0 | 2253.1932 | 11265.966 | 12 |
| no_recovery | S0 | 261.19507 | 261.19507 | 12 |
| no_recovery | tau | 30 | 300 | 12 |
| recovery | E0 | 2253.1932 | 11265.966 | 18 |
| recovery | S0 | 130.59753 | 261.19507 | 18 |
| recovery | tau | 30 | 300 | 18 |
| static | E0 | 2253.1932 | 11265.966 | 48 |
| static | S0 | 32.649383 | 261.19507 | 48 |
| static | tau | 30 | 300 | 48 |

이 범위는 격자 허용집합이며 생리학적 신뢰구간이 아니다. τ=30~300초가 계속 허용되며,
장기 연결 C의 E0 전 범위가 남는다. 고정 단기 용량에서 E0/τ는 구조적으로 작용하지 않는다.
선택된 후보의 성공 수신 오판율은 아래와 같다.

| model | n_success | false_infeasible | n_terminal_U |
| --- | --- | --- | --- |
| C_static | 9030 | 0 | 327 |
| C_no_recovery | 9030 | 0 | 327 |
| C_recovery | 9030 | 0 | 327 |
| C_long_short | 9030 | 0 | 327 |
| D1 | 9030 | 0 | 327 |

단기 용량을 매우 크게 해서 과거 성공을 모두 허용하는 평탄한 해가 존재한다.
이것은 실패 시점을 설명한 성공 사례가 아니라 **운동 한계 식별 실패**다.
ShuttleSet의 확정 실패 요구량이 없으므로 실제 종료 시점 정확 일치/±1/±2는 NA다.
BFMD bounce proxy 결과는 별도 파일·보고 범위로 둔다.

| model | n | log_loss | brier | zero_probabilities | scope |
| --- | --- | --- | --- | --- | --- |
| A | 1249 | 0.36935111 | 0.18383907 | 0 | three source-release group-stage matches, no coefficient tuning |
| B_existing_F1_M0 | 1249 | 0.36860645 | 0.1838189 | 0 | three source-release group-stage matches, no coefficient tuning |
| C_static | 1249 | 0.36935111 | 0.18383907 | 0 | three source-release group-stage matches, no coefficient tuning |
| C_no_recovery | 1249 | 0.36935111 | 0.18383907 | 0 | three source-release group-stage matches, no coefficient tuning |
| C_recovery | 1249 | 0.36935111 | 0.18383907 | 0 | three source-release group-stage matches, no coefficient tuning |
| C_long_short | 1249 | 0.36935111 | 0.18383907 | 0 | three source-release group-stage matches, no coefficient tuning |
| D1 | 1249 | 0.36984659 | 0.18397852 | 0 | three source-release group-stage matches, no coefficient tuning |

조별리그 3경기1,249개 공통 타구에서도 C의 추가 예측력은 없다. 이 표의 B는 동결
기존 자연 종료 F1_M0 예측 대조군이다. 과거 고정 Q 종료타구 전용 회귀와 동일한 모델이라고
바꾸어 부르지 않는다. D의 검증 β 후보는 `1`였으나 채택 기준을 통과하지 못했다.
