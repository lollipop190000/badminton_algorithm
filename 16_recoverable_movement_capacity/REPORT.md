# 16. 회복 가능한 운동 용량 연구 — 실행 환경 중단 체크포인트

## 1. 원인 / 하는 이유 / 개요

전체 체력 소진 강제 패배를 제거하고 실제 수신 성공·실패 시점으로 E/S를 피팅하려는 연구다.
**회복 모형의 추가 예측력은 확인되지 않았고 연구 전체는 완료되지 않았다.**
실행 환경이 연결 해제 후 unavailable이 되어 남은 계산·전체 검사·전체 파일 게시를 확인하지 못했다.
이 Draft는 확인된 출력과 복구 정보를 보존한다. 로컬 전체 파이프라인·Parquet·정책 격자를 최소 core로 대체한 것이 아니다.

Issue #28. 기준 main 2ec5c059b3108a6a1e6992086fb2885a0efa04a7.
일반 push 인증 실패 후 연결된 GitHub 앱으로 체크포인트를 게시했다. main은 병합하지 않는다.

## 2. 과정

PR #5/#8/#12/#13/#15/#17/#19/#20/#22/#24의 상태·기존 코드·결과를 조사했다.
#24까지 병합됐고 #22는 미병합이었다. 기존 연구와 팀원 브랜치를 보존했다.
91경기·5,888랠리·63,410타구를 감사했다.
FPS는25fps17경기/약29.97fps1경기/30fps73경기다.
원본 set CSV248개를 조사하고 기존 분석에서 제외된 조별리그3경기를 계수 동결 후 평가했다.

M0와 M3 원 보정항 B를 분리하고192개 후보를 비교했다.
C 선택 후 D 직접 타구자 효과를 별도로 비교했다. Bellman 승률로 파라미터를 고르지 않았다.
세 구획4096·차례·네 자원 상태의 성긴 격자 C/D 수렴을 확인했다.

BFMD 원주석의 bounce 착지 프레임/2D 추적을 직접 읽었다.
원본72파일 다운로드·terminal 감사 실행 뒤 최종 retry 출력 확인 전에 환경이 끊겼다.
최종 착지/실패 후보 수를 추정해 적지 않는다.
착지 지향 거리, 실제 수행 변위, 가능한 더 이른 공중 요격 요구량은 서로 다르다.

[모형](MODEL_DEFINITION.md) · [재개 순서](RESUME.md) · [복구 정보](results/checkpoints/20261202-environment-interruption/recovery.json)

## 3. 결과

| 사건 | 수 |
|---|---:|
| C 다음 기록 타구 시도 | 57,522 |
| L 승자와 일치하는 네트·아웃·반칙 | 3,847 |
| U 착지 득점과 승자가 일치하는 실패 후보 | 1,825 |
| M 판단 착오 | 183 |
| X 불일치·결측 | 33 |

원 착지 라벨1,830개 중5개는 승자 방향 불일치다. U를 피로 정답으로 쓰지 않았다.
판단 착오 원문 매핑을 수정한 v2만 최종 결과로 취급한다.
[원본 집계](results/checkpoints/20261202-environment-interruption/observed_data_audit.json)

네 용량군의 최소 검증 NLL은 모두0.35883556083659673으로 A와 같다.
선택된 큰 용량은 성공 제약을 허용하지만 운동 한계나 피로 실패 시점을 식별하지 못한다.
E0/S0/τ의 생리학적 추정·신뢰구간은 미식별이다.
장기 연결 후보의 near-optimal 격자 범위 E0≈2253~11266 J/kg, S0≈131~261 등가m, τ30~300초는 **신뢰구간이 아니다**.

| 모형 | A 대비 검증 log loss 차이 | A 대비 재사용 시험 차이 |
|---|---:|---:|
| C 용량·회복 후보 | 약0 | 약0 |
| 기존 F1_M0 예측 대조군 B | +0.00042450 | +0.00023872 |
| 직접 타구자 효과 D1 | −0.00025714 | +0.00075602 |

D의 검증 개선은 기준0.001에 못 미치고 경기95% 구간도0을 포함한다.
절대 시험 손실·최종 공통 분모는 실제 v2 CSV에서 다시 읽어야 하므로 추정해 적지 않는다.
[확인된 차이·구간](results/checkpoints/20261202-environment-interruption/paired_prediction_differences.csv)
· [선택·척도](results/checkpoints/20261202-environment-interruption/verified_development_results.json)

조별리그3경기1,249타구: A log loss0.36935111, B0.36860645, C0.36935111, D0.36984659.
같은 공개 release의 별도 경기이며 새로운 생리학 측정/전략 인과효과 검증은 아니다.
[별도 경기 표](results/checkpoints/20261202-environment-interruption/external_metrics.csv)

전체 세 구획 C/D Bellman 잔차는6.0523e-9/6.0335e-9였다.
성긴 자원 격자의 구조적 시나리오 수렴이며 실제 체력 모형 검증이 아니다.
[수렴 기록](results/checkpoints/20261202-environment-interruption/verified_full_history_convergence.csv)

정책 가치·교차 평가·MC·민감도·대표 빌드업의 최종 숫자는 파일 복구 후 확인·게시해야 한다.
실제 실패 시점의 정확/±1/±2 일치율은 요구량/원인 식별 부족으로 아직 검증되지 않았다.
최종 그림·전체 보고서·전체 테스트·Git bundle도 미완료다.
[Stage 상태](results/checkpoints/20261202-environment-interruption/stage_status.csv)
· [기존 비용표 해시](results/checkpoints/20261202-environment-interruption/preserved_original_cost_tables.json)

장애 전 새 core/작은 해석해8개 로컬 테스트는 통과했다.
이 PR의 최소 core는 별도 테스트를 포함하며 CI 상태는 GitHub에서 확인한다.
전체 연구 테스트는 실행 중이었으나 종료 상태를 확인하지 못했다.
이 체크포인트를 전체 자료 또는 연구 완료로 표현하지 않는다.
