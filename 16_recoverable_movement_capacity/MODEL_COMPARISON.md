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

| environment | policy | value |
| --- | --- | --- |
| A | empirical | 0.50046536 |
| A | A_Bellman | 0.69974458 |
| A | B_hitter_scenario_Bellman | 0.69969814 |
| A | C_raw_Bellman | 0.69772034 |
| A | D1_scenario_Bellman | 0.69760269 |
| A | D_raw_overlap_Bellman | 0.69801903 |
| A | immediate_W | 0.69748075 |
| A | own_cost_min | 0.59346643 |
| A | opponent_B_max | 0.44588865 |
| C_raw | empirical | 0.49997489 |
| C_raw | A_Bellman | 0.6962414 |
| C_raw | B_hitter_scenario_Bellman | 0.69601452 |
| C_raw | C_raw_Bellman | 0.69702336 |
| C_raw | D1_scenario_Bellman | 0.69700507 |
| C_raw | D_raw_overlap_Bellman | 0.69699331 |
| C_raw | immediate_W | 0.69427801 |
| C_raw | own_cost_min | 0.58560487 |
| C_raw | opponent_B_max | 0.47131734 |
| D1_scenario | empirical | 0.49996819 |
| D1_scenario | A_Bellman | 0.69487632 |
| D1_scenario | B_hitter_scenario_Bellman | 0.69472892 |
| D1_scenario | C_raw_Bellman | 0.69565425 |
| D1_scenario | D1_scenario_Bellman | 0.69566796 |
| D1_scenario | D_raw_overlap_Bellman | 0.69562262 |
| D1_scenario | immediate_W | 0.69287125 |
| D1_scenario | own_cost_min | 0.58467338 |
| D1_scenario | opponent_B_max | 0.47276411 |

전체 세 구획·차례·네 자원 상태 계산:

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

동일 비교 안에서는 시작 랠리·첫 세 타구 자원·지지 행동·경험 상대·시간/비용 donor·종료
규칙이 같다. 환경 사이에는 terminal odds와 제한만 바뀐다. common random numbers의
쌍체 차이는 paired_policy_mc.csv에 기록한다. 높은 모의 승률은 실제 전략 효과의 증거가 아니다.
과거 예산 정책/CQL은 의도 목표·보상·소진 규칙 계약이 달라 동일 비교에 억지로 넣지 않았다.
