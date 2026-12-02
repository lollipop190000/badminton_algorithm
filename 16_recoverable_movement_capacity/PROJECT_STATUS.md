# Research16 current status

Base main `2ec5c059b3108a6a1e6992086fb2885a0efa04a7`. Issue #28. Branch `research/recoverable-movement-capacity`.
Run [20261202-capacity-v2](results/runs/20261202-capacity-v2/RUN.json). Existing M0/M3 tables unchanged.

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

실제 생리 파라미터는 미식별이다. 관측 예측에서는 A를 유지하고 C/D 전략은 명시적 시나리오로 둔다.
재개 시 RUN.json, execution_history, logs, publication.json부터 확인한다.
완료된 비용표와 피팅을 재계산하지 않는다. main에 자동 병합하지 않는다.
