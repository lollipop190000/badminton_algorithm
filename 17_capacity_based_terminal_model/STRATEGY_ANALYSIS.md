# 전략과 빌드업

| environment | A | C_additive | C_replace | empirical | immediate_W | opponent_B_max | own_cost_min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.586575 | 0.547025 | 0.48795 | 0.499975 | 0.44945 | 0.44905 | 0.543025 |
| C_additive | 0.52335 | 0.58985 | 0.57415 | 0.498125 | 0.545025 | 0.54275 | 0.4391 |
| C_replace | 0.43405 | 0.5922 | 0.6189 | 0.4979 | 0.6 | 0.598675 | 0.379025 |

공통 시작830개에서 뽑은 동일 시작/난수로 7정책×3환경×2seed를 비교했습니다. 표는 연속 자원 모의 승률입니다. 양측 최적화 minimax가 아니며 고정 A만 제어합니다.

실제 계산 정책에서100개 랠리를 생성하고 용량 종료 사례 중 가장 긴 사례를 선택했습니다. generated_policy_traces.parquet는 모든100개, representative_buildup.csv는 선택 사례, buildup_action_alternatives.csv는 대안 전체입니다. 경로 선택 편향이 있어 전형적 실제 경기라고 부르지 않습니다.

후보 가치가 즉각 W와 달라질 수 있으나 타구자 준비 이동 clipping과 성공 기반 전달계수의 양의 dt 탄성 때문에 회복 시간을 줄인다는 생리 인과 의도는 확정하지 못합니다. 고정 총비용의 순서 효과와 회복 효과는 모형 가정입니다. 예측 성능이 A보다 나쁘므로 실전 우월 전략을 추천하지 않습니다.

## 계산된 대표 경로 일부

| stroke | hitter | shot | S_A | S_B | B_R | receiver_failure |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | A | drop | 6.692954 | 7.11224 | 3.143065 | False |
| 2 | B | defensive_shot | 6.804979 | 5.965282 | 3.684199 | False |
| 3 | A | under_clear | 5.819 | 6.73 | 4.716042 | False |
| 4 | B | drop | 6.363743 | 6.261576 | 1.87984 | False |
| 5 | A | under_clear | 6.295428 | 6.388011 | 5.336416 | False |
| 6 | B | high_clear | 6.429393 | 5.955134 | 4.927607 | False |
| 21 | A | under_clear | 5.239543 | 6.45744 | 5.814976 | False |
| 22 | B | drop | 6.026467 | 5.472727 | 2.922112 | False |
| 23 | A | under_clear | 5.635402 | 5.700686 | 6.486309 | True |

선택 경로의 전체 타구와 후보 가치는 run CSV를 확인합니다. 교차 평가는4×9 정책, 추가 수치 검증은5×11로 구분합니다.

## 원 지시의 전략12질문에 대한 수치 답변

| 번호 | 질문 | 계산 결과 및 범위 |
| --- | --- | --- |
| 1 | 상대 체력이 충분할 때의 구종 | own_s=1, opponent_s=1의 구종별 수를 아래 표에 제시합니다. 513개 state/own_s 조합을 사용했습니다. |
| 2 | 상대 체력 감소 시 구종 변화 | opponent_s 1→0.25에서 정책 변경 비율 14.2300%. 같은 이력/자기체력에서 비교했습니다. |
| 3 | 즉각 W보다 미래 가치 선택 | 생성100경로의 A 의사결정 384개 중 즉각 W 최대보다 작은 선택 96개. 모든 대안은 all_buildup_action_alternatives.parquet에 있습니다. |
| 4 | 자기 부족 시 시간 확보 | own_s 1→0.4에서 선택 타구의 평균 dt 차이 +0.035228s. 부호는 모형 내 행동 변화이며 의도 또는 생리 기전을 입증하지 않습니다. |
| 5 | 상대 회복시간 단축 | opponent_s 1→0.25에서 선택 타구 평균 dt 차이 +0.0473282s. 시간이 짧아져도 요구량 전달모형의 dt 의존성과 함께 해석해야 합니다. |
| 6 | 자기 보존과 상대 부하의 절충 | own_s 1→0.4에서 평균 자기 장기비용 변화 +1.12282J/kg, 상대 B 변화 +0.132614등가m. 상태별 값도 보존했습니다. |
| 7 | 여러 타구 뒤 고요구량 마무리 | 100개 생성 경로 중 4타구 이상, 상대 S가 시작보다 낮아진 뒤 A 타구에서 용량 종료된 경로 16개. 선택 경로의 전형성이나 실제 인과성은 주장하지 않습니다. |
| 8 | A와 차이가 큰 상태 | 같은 새 C 행동 가치에서 A의 선택 대비 이득 순 상위20개를 largest_policy_differences.csv에 저장했습니다. 최대 차이 0.47226. |
| 9 | 일정 S와 회복 모형 정책 | 동일 E0/S0/tau, 동일3×5 격자의 constant_capacity_3x5 최적정책을 재선택 없이 계산했습니다. 동적 모형과의 선택 일치율 88.7500%. |
| 10 | 같은 총비용의 순서 효과 | 실제 공동 donor 평균에서 만든 반대 순서의 최종 S 차이 -0.186573. 이는 자원 산술 시나리오로 실제 전략 근거와 구별합니다. |
| 11 | 장기 E 연결의 필요성 | 같은 파라미터·격자의 uncoupled_recovery_3x5 정책 일치율 99.7500%. 시험 E=0 빈도 및 예측력과 함께 검토하며 생리학적 필요성은 미확인입니다. |
| 12 | 해상도 증가 후 결론 유지 | 실제 시험 방문 상태 중 가치격차>0.001인 A 상태의4×9/5×11 선택 일치율 100.0000%. donor 수렴표와 연속 MC 오차를 함께 제시하며 실전 개선의 강건성은 미확인입니다. |

동일 파라미터·격자에서 기전을 바꾼 최적정책 비교입니다. 서로 다른 환경에서 계산한 평균 가치를 직접적인 정책 우열로 해석하지 않습니다.

| model | value | mean_abs_value_vs_dynamic | action_agreement | material_action_agreement | residual | iterations | states | scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant_capacity_3x5 | 0.5817818 | 0.03249712 | 0.8875 | 0.8931298 | 8.482368e-09 | 194 | 1843200 | controlled same-parameter same-grid optimal-policy comparison; physical starts retained; no refit |
| uncoupled_recovery_3x5 | 0.6121941 | 0.001595813 | 0.9975 | 1 | 8.303577e-09 | 140 | 1843200 | controlled same-parameter same-grid optimal-policy comparison; physical starts retained; no refit |

체력이 충분한 경우의 구종 분포:

| own_s | opponent_s | shot | n |
| --- | --- | --- | --- |
| 1 | 1 | defensive_shot | 16 |
| 1 | 1 | drive | 3 |
| 1 | 1 | drop | 35 |
| 1 | 1 | hairpin | 6 |
| 1 | 1 | high_clear | 12 |
| 1 | 1 | push | 2 |
| 1 | 1 | smash | 16 |
| 1 | 1 | under_clear | 81 |

같은 C_replace 환경에서 Bellman 정책과 즉각 W 정책의 paired 비교:

| environment | policy | reference | seed | difference | se | low95 | high95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C_replace | C_replace | immediate_W | 20261202 | 0.02025 | 0.002462174 | 0.01542414 | 0.02507586 |
| C_replace | C_replace | immediate_W | 20261203 | 0.01755 | 0.002446916 | 0.01275404 | 0.02234596 |

전체 생성100경로·대안 가치·상태별 기대비용·시간은 각각 generated_policy_traces.parquet, all_buildup_action_alternatives.parquet, policy_mechanism_map.csv로 보존했습니다.
