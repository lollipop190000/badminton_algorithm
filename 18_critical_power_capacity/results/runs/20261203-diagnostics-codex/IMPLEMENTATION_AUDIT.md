# 구현 감사

기존 수치 core는 변경하지 않았다. 독립 solver는 기존 advance/scalar를
복사하지 않고 DOP853 이벤트 및 전구간 장애물 최적화를 사용한다.

{
  "cases": 230,
  "invariant_failures": 0,
  "max_E_error": 0.0,
  "max_scalar_error": 1.7763568394002506e-16,
  "max_S_error_32": 1.1588678609728813e-05,
  "null_max_error": 8.326672684688674e-17,
  "demand_disagreements": 7
}

{
  "rows": 63410,
  "eligible": 44461,
  "state_shift_errors": 0,
  "excluded_incomplete_history_shift_aliases": 51,
  "scalar_cap_roundoff_max": 7.275957614183426e-12,
  "repeated_hitter_errors": 0,
  "prefix_rows": 16224,
  "prefix_cost_error": 0.0,
  "current_future_perturb_prestate_error": 0.0,
  "description": "pre-event S is stored before current cost/time or event; every interval updates A and B once",
  "prefix_limit": "Archived first-three cost proxy retained; fixed A/B coordinates verified in upstream merge_datasets.py lines 134-166.",
  "prefix_source_sha256": "200c9631fc7add644056f8fd59ee31a0f8f02fe3c1f4d1132ea66266523a7493"
}

## 실제 지표의 적분 민감도 (8..256)

| model        |   stroke_nll |   crps |   winner_brier |
|:-------------|-------------:|-------:|---------------:|
| M-Additional |            0 |      0 |              0 |
| M-Calibrated |            0 |      0 |              0 |
| M-Logistic   |            0 |      0 |              0 |
| M-Natural    |            0 |      0 |              0 |

실제 reference 추적 오차는 A_actual_reference_trace.csv. 32-step의 일반
국소오차와 실제 동결 확률·지표 오차를 혼동하지 않는다. S0가 매우 큰
경우 floating-point 곱셈 순서 차이로 core의 절대 1e-12 tolerance가
scalar가 만든 상태를 거부할 수 있다. 이는 실제 stage1/2가 사용하는
scalar 계산의 성능 부진을 설명하지 못한다.

수행 가능성 불일치 원자료는 A_feasibility_disagreements.csv. frozen
물리 모형·stage1 Logistic·active control의 결과를 혼합하여 원인 영향도를
과장하지 않는다. 단기 자원 shortage 후 clipping은 상태 범위를 유지하지만
원래 가능한 운동을 보장하지 않는다.
