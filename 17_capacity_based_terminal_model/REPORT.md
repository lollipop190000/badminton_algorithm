# 연구17: 요구량에 기반한 종료와 비균일 자원 격자

## 1. 원인 / 하는 이유 / 개요

기존 W0 추가 종료를 제거하고 성공·실패 공통 비용으로 용량 가설을 검증했습니다.
실패 1825건 중 1768건을 추정했지만, 새 C의 예측 손실은 기존 A보다 컸고, 실제 종료 시점 재현율도 낮았습니다.
이 결과를 숨기지 않고 정책의 모형 조건부 수치 결과와 구별합니다. 등가 길이 m의 운동학적 대리 요구량이며 최소 공중 요격이나 생리적 피로 원인의 직접 측정이 아닙니다.

## 2. 과정

의존: 연구11 frozen 비용표/전달모형, 연구15 자연 kernel, 연구16 PR #29 commit b92d041a0809e6608c83b6a4ba76036d32759604.
기존 연구01~16 및 M0/M3 전체표를 변경하지 않았습니다. PR #29 게시 commit에 의존하며 main에 직접 병합하지 않습니다.
새 연구는 [원 지시](REQUEST.md)의 Stage 순서를 따릅니다. [모형](MODEL_DEFINITION.md), [실패 요구량](TERMINAL_DEMAND_ESTIMATION.md), [피팅](FITTING_METHOD.md), [격자](NONUNIFORM_GRID_METHOD.md).

재현: `python run.py capacity-terminal --run-id NEW_UNIQUE_RUN_ID --stage all`.
기존 결과 검사: `python run.py capacity-terminal --run-id 20261202-replace-recovery-v1 --stage verify`.
준비 실행기가 각 code 원본을 조립하며 결과는 해당 topic의 고유 run에 저장합니다.

## 3. 결과

| model | split | n | log_loss | brier | zero_probabilities |
| --- | --- | --- | --- | --- | --- |
| A | test | 7143 | 0.3902353 | 0.1965801 | 0 |
| C_replace_long_short | test | 7143 | 0.655165 | 0.2251329 | 0 |
| C_replace_no_recovery | test | 7143 | 3.823484 | 0.2071563 | 0 |
| C_replace_recovery | test | 7143 | 0.6601749 | 0.2213007 | 0 |
| C_replace_static | test | 7143 | 0.6491131 | 0.2393165 | 0 |
| C_additive | test | 7143 | 0.4313672 | 0.2168859 | 0 |


주 동결 common 재생: 시험 U 327개, 추정 가능 315개, 정확 종료 일치 0.000%, 성공 오판 1.879%.
실패를 체력 부족으로 만드는 사후 조정은 없었습니다. 실패 B가 성공 B보다 낮은 경향이 있어 사용한 요구량 proxy가 실패 원인을 설명하지 못했습니다.

| grid | kind | ne | ns | states | value | mean_abs_initial_change | policy_agreement | material_policy_agreement | action_value_difference | residual | iterations | seconds | peak_RSS_MiB | donors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_2x3 | uniform | 2 | 3 | 294912 | 0.6066532 | NA | NA | NA | NA | 7.437978e-09 | 77 | 11.52582 | 1154.789 | NA |
| uniform_3x5 | uniform | 3 | 5 | 1843200 | 0.6093954 | 0.0130752 | 0.81 | 0.821883 | 0.004056308 | 7.947053e-09 | 98 | 42.20628 | 1154.789 | NA |
| occupancy_3x5 | occupancy | 3 | 5 | 1843200 | 0.6124695 | 0.003580734 | 0.9825 | 0.9948718 | 0.001058929 | 7.860197e-09 | 88 | 38.06852 | 1154.789 | NA |
| threshold_3x5 | threshold | 3 | 5 | 1843200 | 0.6153695 | 0.006987155 | 0.9075 | 0.9097938 | 0.001938628 | 7.553395e-09 | 86 | 34.90172 | 1154.789 | NA |
| combined_3x5 | combined | 3 | 5 | 1843200 | 0.6137408 | 0.005703312 | 0.915 | 0.9211196 | 0.001607664 | 7.252614e-09 | 107 | 58.42244 | 752.1523 | NA |
| combined_3x7 | combined | 3 | 7 | 3612672 | 0.6130021 | 0.00134196 | 0.995 | 0.9974555 | 0.0004030975 | 7.857068e-09 | 82 | 65.8154 | 1154.789 | NA |
| combined_4x9 | combined | 4 | 9 | 10616832 | 0.612298 | 0.001138899 | 0.995 | 1 | 0.0004014003 | 8.326304e-09 | 71 | 169.227 | 1979.434 | NA |
| adaptive_3x7 | adaptive | 3 | 7 | 3612672 | 0.613363 | NA | NA | NA | NA | 8.100932e-09 | 69 | 55.83038 | 1979.434 | 3 |
| combined_5x11 | combined | 5 | 11 | 24780800 | 0.613277 | NA | NA | NA | NA | 7.368327e-09 | 71 | 424.7042 | 3655.84 | 3 |
| combined_3x5_d1 | combined | 3 | 5 | 1843200 | 0.6131346 | NA | NA | NA | NA | 8.367177e-09 | 76 | 27.41267 | 3655.84 | 1 |
| combined_3x5_d5 | combined | 3 | 5 | 1843200 | 0.6137889 | NA | NA | NA | NA | 8.28247e-09 | 61 | 34.96737 | 3655.84 | 5 |
| combined_3x5_d9 | combined | 3 | 5 | 1843200 | 0.6137716 | NA | NA | NA | NA | 7.389713e-09 | 67 | 50.50786 | 3655.84 | 9 |


| grid | seed | n | Bellman | grid_MC | continuous_MC | se | censored | grid_MC_pass | continuous_minus_Bellman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined_4x9 | 20261202 | 20000 | 0.6120464 | 0.6121 | 0.61665 | 0.003445617 | 0 | True | 0.004603637 |
| combined_4x9 | 20261203 | 20000 | 0.6120464 | 0.61645 | 0.62115 | 0.003438395 | 0 | True | 0.009103637 |


[실행 결과](results/runs/20261202-replace-recovery-v1/RUN.json), [실제 종료 검증](FAILURE_TIMING_VALIDATION.md), [예측 비교](BASELINE_COMPARISON.md),
[격자 수렴](GRID_CONVERGENCE.md), [전략](STRATEGY_ANALYSIS.md), [민감도](SENSITIVITY_ANALYSIS.md),
[33질문](FINAL_ANSWERS.md), [제한](DATA_LIMITATIONS.md), [재개](RESUME.md).
44필수 결과 항목은 [그림 목록](results/runs/20261202-replace-recovery-v1/figure_coverage.csv)과11개 PNG/PDF의44패널로 제공합니다.
전체 가치·정책·행동 가치는 이력 구간별 npz로 보존하며 대표 표본만으로 대체하지 않았습니다.

원본 실패 타구의 착지 좌표는1825건 전부 존재하며, 좌표 기반 별도 proxy도1825건에 계산했습니다. 주 패턴 추정은1768건입니다. 5×11 자원 격자24780800상태와 donor1/3/5/9 수치 비교를 추가했지만 연속 가치의0.001 정확도는 별도 미확인으로 남겼습니다.

Work 환경 중단의 원 checkpoint는 results/runs/20261202-replace-v1/RUN.json에 보존했습니다. 복구는 새 run ID이며 416후보 탐색을 반복하지 않았습니다. GitHub Actions에서 누락된 큰 배열/궤적만 재구성했습니다.

복구 과정에서 과거 관측 보조 재생의 공유 이동시간 입력 변경을 정확히 재현했습니다. 416후보와 선택 파라미터는 유지했고, 회복 모형 및 C_additive의 수정 common 재생 지표를 원 지표와 구분합니다. 주 long_short 지표와 정책 연산자는 변하지 않았습니다. [복구 감사](results/runs/20261202-replace-recovery-v1/recovery_metric_audit.json), [전체 비교](results/runs/20261202-replace-recovery-v1/recovered_metrics_comparison.csv), [복구 경위](RECOVERY_EXECUTION.md).

원 지시의 전략12질문에 대한 수치 답변, 동일 격자·파라미터의 일정용량/장기연결제거 최적정책 비교, 타구별 전체 Q 및 생성100경로의 모든 대안 가치도 추가했습니다. [전략 상세](STRATEGY_ANALYSIS.md), [donor 수렴](GRID_CONVERGENCE.md).

직접 입력·설정 40개의 크기와 SHA256는 [입력 manifest](results/runs/20261202-replace-recovery-v1/dependency_input_manifest.json)에 있습니다. 전체 재현의 --stage all은 보완 정책 비교와 전체 Q 저장까지 포함하며, 완료된 보완 항목 검사는 --stage request-audit로 수행합니다.

실제 실행한 [전체 연구 테스트 로그](results/runs/20261202-replace-recovery-v1/research_tests.log)와 [저장소 규칙 테스트 로그](results/runs/20261202-replace-recovery-v1/rule_tests.log)를 RUN.json의 원 SHA256와 대조해 게시했습니다. 이 단계에서는 계산과 테스트를 재실행하지 않았습니다.

게시 PR: [연구17 PR #32](https://github.com/lollipop190000/badminton_algorithm/pull/32). PR #29 기반이며 최신 HEAD의 필수 검사 상태는 [PR checks](https://github.com/lollipop190000/badminton_algorithm/pull/32/checks)에서 확인합니다.
