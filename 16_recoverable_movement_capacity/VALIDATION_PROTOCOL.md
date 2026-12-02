# 사전 검증 및 실행 기록

[초기 protocol](code/configs/protocol_preregistered_v1.json)과 [현 protocol](code/configs/protocol.json)을 보존한다.
원문 `判斷失誤`가 미인식되던 매핑 버그를 수정해 M으로 분류했다. 탐색 범위나 채택
허용오차를 시험 성능에 맞추어 바꾸지 않았다. v1은 폐기한 탐색 결과이며 최종 v2와 섞지 않는다.

수치: 확률합1,0≤V≤1, equality feasible,E/S=0 직접 패배 없음, 미래 회복으로 실패 취소 없음,
축소 해석해, A/B 관점 교환, 단기 제한 해제 시 A 복원, Bellman residual<1e-8,
격자 민감도 및 Monte Carlo4표준오차 검사를 사용한다. 타수 제한은 검열로 보고한다.
실증: 공통 경기 분할, train-only donor, 성공 오판≤1% 후보 제약, 검증 loss≥.001 개선과
경기95%상한<0을 요구한다. 생리 파라미터 식별과 실제 피로 원인 시점 일치는 별도 판정이다.
추가 전체 세 구획 계산은 수치 확장 검사이며 θ를 선택하는 기준으로 사용하지 않았다.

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

로그에는 실행 오류와 수정 이유를 보존한다. 상위 연구의 전체 비용표·학습·bootstrap은 다시 실행하지 않는다.
