# 최종 연구 질문과 복구 결과

| 번호 | 질문 | 실제 결과와 범위 |
| --- | --- | --- |
| 1 | 종료 라벨 | C57,522 / L3,847 / U1,825 / M183 / X33. U는 피로 원인 양성이 아니다. |
| 2 | 실패 후보 | ShuttleSet U1,825개; BFMD 수신 후보27개. 전문가 확인 피로 양성0개. |
| 3 | 사건 구분 | 네트·아웃·반칙과 승자 일치 L, 착지 득점 U, 판단 착오 M 및 결측·불일치 X를 구별했다. no-contact/forced/unforced는 확정하지 못했다. |
| 4 | 실패 요구량 복원 | BFMD12경기1,053랠리의 수동 bounce964개, 착지 위치 proxy898개. 27후보의 reach0/.5/1m 가정81개 proxy를 계산했다. 모든 가능한 공중 요격 최소량은 NA다. |
| 5 | 수행량과 요구량 | ShuttleSet B_hat는 성공 구간 수행량 전달 예측이다. 실패의 물리적 요구량과 동일하지 않다. BFMD actual_net_displacement와 landing_directed_distance를 별도 저장했다. |
| 6 | 성공 오판 | 동결 후보들의 시험 실제 성공9,030건에서 false infeasible0%. 큰 용량의 평탄한 해이며 실패 원인 예측의 증거가 아니다. |
| 7 | 실패 후보 부족 비율 | 물리적 요구량이 없으므로 실제 부족 비율은 식별 불가. 성공 donor 적분의 결과를 실제 실패율로 바꾸어 부르지 않는다. |
| 8 | 실패 시점 일치 | 정확/±1/±2타구 모두 NA. 실제 필요량과 피로 원인이 확인되지 않았다. |
| 9 | 너무 이른 부족 | 동결 후보에서 보존된 조기 성공 모순 사례0개. 한계 밖 실패를 잘 잡았다는 뜻은 아니다. |
| 10 | 일정 용량 대비 설명력 | 192후보 네 용량군의 최선 검증 NLL은 모두0.35883556. 일정 용량보다 우수하지 않았다. |
| 11 | 회복 효과 | 회복 없는 모형 대비 추가 예측력 채택 실패. 모의 자원 회복은 구현됐지만 실제 기전은 입증되지 않았다. |
| 12 | 장기 체력과 상한 | Smax(E) 감소는 구조적 가정이다. 현재 경기 자료의 독립 효과는 미식별이다. |
| 13 | 파라미터 식별 | E0/S0/tau 생리 추정 및 신뢰구간은 NA. long_short 격자 호환 범위 E0 약2253–11266 J/kg, S0 약131–261 등가m, tau30–300초는 신뢰구간이 아니다. |
| 14 | 문헌과 단위 | Morton/Skiba/Dawson/Edel을 구조 참고로 사용했다. kL19.985는 Pugliese 두 값의 평균 파생값. 다른 종목 W′/PCr를 S나 E로 직접 환산하지 않았다. |
| 15 | 자연 승리와 부족 분리 | baseline_capacity_nonidentification.csv의 관측 동등 보정군으로 비식별성을 보였다. C_raw의 원인 효과를 확정하지 않았다. |
| 16 | A/B/C/D 예측 | 공통 시험7,143타구에서 A와 C가 동일. B 기존F1_M0와 D1은 A보다 시험손실이 크다. 아래 실제 지표를 참조한다. |
| 17 | C 빌드업 | 고정 seed50개 시작 중 가장 긴 계산 사례를 별도 저장했다. 임의 수작업 전술이나 전형적인 실제 랠리로 부르지 않는다. |
| 18 | 동일 비용의 순서 효과 | 설명 시나리오의 최종 S: [{'sequence': 'clustered', 'S_after': 4.769660115192187}, {'sequence': 'interleaved', 'S_after': 4.185829339921679}]. 실제 인과 승리 차이는 미검증이다. |
| 19 | 연속 고강도 유도 | C 조건부 최적 정책과 타구별 B/여유량을 계산했다. 성공 B 회귀의 dt 탄성이 양수라 더 짧은 시간이 더 큰 최소 요구량이라는 가설은 이 전달모형에서 확인할 수 없다. |
| 20 | 자기 회복 전술 | opening_resource_recommendations.csv에서 초기 S 분율별 추천 분포를 질의했다. 인과적 회복 의도나 최적 의도 구획은 식별되지 않는다. |
| 21 | D의 추천 변화 | 축소 이력1의 동일 격자 노드에서 C와 D1 추천 차이는 3.316327%. 모든 노드의 비가중 차이이며 실제 경기 빈도는 아니다. D의 실증 추가 효과는 채택되지 않았다. |
| 22 | 동일 환경 비교 | 전체 세 구획 C환경: C정책 0.60017681, A정책 0.59445987, 경험정책 0.49932463. 성긴 자원 격자의 구조적 시나리오다. |
| 23 | 즉각 득점 대비 | C환경 C정책과 immediate_W의 가치 차이 0.01457346 (1.4573%p). 실제 승률 개선을 입증한 값이 아니다. |
| 24 | 임의 파라미터 의존 | E0/S0/tau/회복 제거/상한 형태/강도 회복/B0.75–1.25/D beta/초기 S를 비교했다. 관측에서 허용된 생리 최적점을 정책승률로 고르지 않았다. 성분별 가감속 ablation은 ShuttleSet 개별 X 미식별로 차단했다. |
| 25 | 추가 자료 | 접촉·수신 원인의 전문가 라벨, 마지막 타격·착지·요격 프레임, 연속 위치·초기 속도·셔틀3D, 반복 이동·회복 실험, 사전 분리 새 경기와 개인 초기 상태가 필요하다. |

## 실제 타구 예측

| model | n | log_loss | brier |
| --- | --- | --- | --- |
| A | 7143 | 0.39023528 | 0.19658014 |
| B_existing_F1_M0 | 7143 | 0.39047401 | 0.19676455 |
| C_static | 7143 | 0.39023528 | 0.19658014 |
| C_no_recovery | 7143 | 0.39023528 | 0.19658014 |
| C_recovery | 7143 | 0.39023528 | 0.19658014 |
| C_long_short | 7143 | 0.39023528 | 0.19658014 |
| D1 | 7143 | 0.39099131 | 0.19668435 |

## 동일 환경 정책 비교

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

## 추가 구조적 민감도

| variable | setting | value | policy_changed_fraction | residual | status | history_depth |
| --- | --- | --- | --- | --- | --- | --- |
| ceiling_power | 0.5 | 0.69698044 | 0.035147392 | 5.0984459e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| ceiling_power | 2 | 0.69692852 | 0.058956916 | 5.1225583e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| intensity_scale | 1.6352357 | 0.69656032 | 0.013180272 | 5.6823143e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| intensity_scale | 3.2704713 | 0.69668558 | 0.008361678 | 6.6071685e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| intensity_scale | 6.5409427 | 0.69680245 | 0.0056689342 | 7.5466958e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| B_scale_assumption | 0.75 | 0.6987028 | 0.087868481 | 6.5345502e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| B_scale_assumption | 1.25 | 0.69447233 | 0.080073696 | 5.0975333e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| D_beta | 0 | 0.69702336 | 0 | 5.8972941e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| D_beta | 0.1 | 0.6965819 | 0.011904762 | 5.8338383e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| D_beta | 0.3 | 0.69566796 | 0.033163265 | 5.7940365e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| D_beta | 1 | 0.69220506 | 0.12174036 | 5.6822169e-09 | STRUCTURAL_SENSITIVITY_NOT_FITTED | 1 |
| initial_short_fraction | 0.4 | 0.64881961 | NA | NA | STATE_QUERY_SAME_POLICY; changed opening resource | 1 |
| initial_short_fraction | 0.7 | 0.68838566 | NA | NA | STATE_QUERY_SAME_POLICY; changed opening resource | 1 |
| initial_short_fraction | 1 | 0.69702336 | NA | NA | STATE_QUERY_SAME_POLICY; changed opening resource | 1 |

## Monte Carlo 검증

120비교 × 각20,000회. 두 seed, 축소 이력1 및 전체 세 구획. 모두 4표준오차 기준 통과. 검열0개. 최대 오차 1.9374SE. 생리학 및 인과 검증과 구별한다.

원래192후보·3경기 평가·전체 세 구획 Bellman 산출물을 보존했다. 누락된 이력2 비교, 그림, 보고서와 검증을 완료했다. 원 MC는 보존하고 독립 난수 stream·전체 세 구획 검증은 별도 run에 저장했다.
