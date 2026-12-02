# 자연 종료 전이·부하·전략 검증 보고서

## 1. 원인 / 하는 이유 / 개요

강제 체력 소진 패배를 제거한 상태에서 실제 자료가 피로 의존 전이를 뒷받침하는지 검사했다.
결과는 **생리적 피로 효과를 채택할 근거가 부족하여 체력 비의존 F0를 유지**하는 것이다.
의도와 실행·실패 요격 시간은 식별되지 않아 전체 물리·생리 결합은 BLOCKED다.
그 요소를 제외한 구종 제어 자연 종료 Bellman을 실제 계산·검증했다.

관련 Issue #23. 기준 main ba8ee6c5429f1fa45ca5d107865196bdb08e086d.
기존01~14 자료 1888개, 1,794,916,814 bytes의 해시를 보존했다.
새 폴더15에 작업했으며 미병합 PR19/20/22 브랜치를 바꾸거나 main에 병합하지 않았다.

## 2. 과정

자료는 91경기/5,888랠리/63,410타구다.
시간은25fps17경기, 약29.97fps1경기,30fps73경기로 감사됐다.30fps 고정 계산을 재현한 뒤
새 타구별 비용 특징만 시간 보정했다. 전체 M0/M3 각각2,097,152행의 기존 표는 변경하지 않았다.
원누적 비용 재현 최대 차이는4.55e-13 J/kg다.

공통 예측 표본은 train30,459/validation7,482/reused-test7,164타구다.
전체 계속·종료 사건을 함께 사용하며, 최근3구획이 있는4타 이후 범위다.
승자·시간·순서·좌표 감사로46랠리를 제외했다. 초기3타 비용은 타구 직전 부하에 들어 있다.
시험 경기는 이미 기존 연구에서 사용됐으므로 새로운 봉인 시험으로 부르지 않는다.

11개 후보군의 정규화·필터·계층 설정은 개발 자료에서만 선택했다.
F0 대비 log loss0.001 이상 개선 및 경기 부트스트랩95%상한<0를 요구했다.
F3/F4는 F2에 대해서도 같은 기준을 요구했다. 어느 확장도 채택 기준을 통과하지 못했다.
선택을 동결한 다음 시험 지표를 계산했다. 수렴 실패와 후처리 오류는 [실행 이력](results/runs/20261201-natural-v3/execution_stages.json)에 보존했다.

[수학적 정의](MODEL_DEFINITION.md), [검증 계획](VALIDATION_PROTOCOL.md),
[문헌 조사](LITERATURE_REVIEW.md), [파라미터 표](PARAMETER_REGISTRY.csv),
[파라미터 해석](PARAMETER_JUSTIFICATION.md), [자료 한계](DATA_LIMITATIONS.md)를 함께 읽는다.

재현은 저장소 루트에서 다음과 같이 실행한다. NEW_RUN_ID는 사용하지 않은 고유값이다.

```bash
python run.py natural-transition --run-id NEW_RUN_ID --stage audit
python 15_fatigue_natural_transition/code/src/natural_external.py --cache /tmp/rne_lab --out 15_fatigue_natural_transition/results/runs/NEW_RUN_ID/external
python run.py natural-transition --run-id NEW_RUN_ID --stage fit
python run.py natural-transition --run-id NEW_RUN_ID --stage policy
python run.py natural-transition --run-id NEW_RUN_ID --stage figures
python 15_fatigue_natural_transition/code/src/verify_natural_results.py --run-id NEW_RUN_ID
```

ROOT 실행기는 각 주제 code 원본을 조립한다. 기존 비용 전달 계수를 재학습하거나 전체 비용표를
다시 만들지 않는다. 두 번째 명령은 공개 실험 보충표만 받는다. BFMD 원영상은 재배포하지 않는다.
통계 예측 이후에는 의도 목표를 제어하지 않고, 관측 지원이 있는8구종과 확률적 수신 구획을 사용한다.
이 축소 정책은 생리 상태·예산 격자가 없으므로 사용하지 않은 생리 격자 세분화 검증을 주장하지 않는다.

## 3. 결과

### Stage 판정

| stage | status | reason |
|---|---|---|
| 0 | PASS_WITH_LIMITATIONS | 91경기 자료·분할·시계 감사, 기존63410행 비용 재현. 목표/생리/실패요격 관측 부족을 확인. |
| 1 | PASS_WITH_LIMITATIONS | 전체 유효 계속/종료 타구의 W/L/C 비교; 사전 기준에 따라 F0 채택. 과거 시험 재사용·4타 이후 범위. |
| 2 | BLOCKED | 실패한 타구의 가용시간·3D 궤적·최대 이동능력 정답이 없어 물리 수신 확률 실증 피팅 불가. 계산기·단조성 테스트는 통과. |
| 3 | BLOCKED | 의도 목표와 비간섭 착지 미관측. 경기 위치분산을 실행 오차로 대체하지 않음. Gaussian/Student-t 적분은 시나리오 구현. |
| 4 | PASS_WITH_LIMITATIONS | 단기·장기 부하 필터 실제 피팅·검증. F0/F2 대비 추가 채택 기준 불통과. 생리 회복시간과 피로 효과는 식별 불가. |
| 5 | PASS_WITH_LIMITATIONS | 확률보존 자연종료 F0+수신구획 K 축소 모형 채택. 피로-실행-요격의 전체 기전 결합은 BLOCKED. |
| 6 | PASS_WITH_LIMITATIONS | 2x4096 이력·차례 Bellman 수렴, 역할대칭·해석해·Monte Carlo 검증. 제어는 구종만, 의도목표·생리격자 제외. |
| 7 | PASS_WITH_LIMITATIONS | 4정책 동일환경 120만 Monte Carlo와 고정정책 재추정환경 평가. 구예산 CQL/체력기전 정책의 동일계약 비교는 BLOCKED. |
| 8 | BLOCKED | 새 독립 완전경기 W/L/Q 검증 없음. 독립 실험 보충자료는 표본 불일치로 파라미터 교정 중지. 실전 인과효과 미검증. |

PASS_WITH_LIMITATIONS는 표의 축소·대체 모형에 대한 판정이다. 생리·의도 요소를 포함한
전체 연구가 모두 실증 검증됐다는 뜻이 아니다. [기전 ablation 상태](results/runs/20261201-natural-v3/mechanism_ablation_status.csv)를 참조한다.

### 실제 타구 예측

| model | n | log_loss | brier |
|---|---|---|---|
| shot_frequency | 7164 | 0.407033 | 0.203966 |
| markov_backoff | 7164 | 0.402091 | 0.201611 |
| F0 | 7164 | 0.401809 | 0.201236 |
| F1_M0 | 7164 | 0.402055 | 0.201417 |
| F1_M3 | 7164 | 0.402020 | 0.201403 |
| F2 | 7164 | 0.401771 | 0.200776 |
| F3_M0 | 7164 | 0.401887 | 0.200749 |
| F4_M0 | 7164 | 0.401923 | 0.200746 |
| F3_M3 | 7164 | 0.401876 | 0.200733 |
| F4_M3 | 7164 | 0.401942 | 0.200744 |
| sequential_F0 | 7164 | 0.401818 | 0.201266 |

채택 F0: 시험 log loss 0.401809, Brier 0.201236.
F4_M3의 F0 대비 개발 차이는 -0.001181, 경기95%구간[-0.003980,+0.001239]다.
F2 대비로는 -0.000367, [-0.000948,+0.000200]로 추가 근거가 부족하다.
시험에서 F4_M3는 F0보다 +0.000133 높았으며 구간은0을 포함한다.
L/W/C의 시험 ECE는 각각0.00225/0.00362/0.00572다. 희소 고확률 bin에는 별도 경기 재표집 불확실성을 제공한다.

[지표](results/runs/20261201-natural-v3/metrics.csv), [경기별 차이 구간](results/runs/20261201-natural-v3/paired_match_intervals.csv),
[검증 그리드](results/runs/20261201-natural-v3/development_grid.csv), [동결 선택](results/runs/20261201-natural-v3/selection_frozen.json),
[계수](results/runs/20261201-natural-v3/fitted_coefficients.json), [보정 구간](results/runs/20261201-natural-v3/calibration_match_uncertainty.csv),
[타구별](results/runs/20261201-natural-v3/shot_metrics.csv), [선수별](results/runs/20261201-natural-v3/player_metrics.csv).
이3사건 손실은 기존816종료 타구의 조건부 binary 손실0.561224와 직접 비교할 수 없다.

### 자연 종료 정책

| environment | policy | n_start_rallies | value |
|---|---|---|---|
| train_F0 | empirical | 817 | 49.999% |
| train_F0 | F0_natural_Bellman | 817 | 58.860% |
| train_F0 | hierarchical_natural_Bellman | 817 | 58.213% |
| train_F0 | immediate_W | 817 | 58.564% |
| reused_test_reestimated | empirical | 817 | 50.116% |
| reused_test_reestimated | F0_natural_Bellman | 817 | 57.682% |
| reused_test_reestimated | hierarchical_natural_Bellman | 817 | 57.938% |
| reused_test_reestimated | immediate_W | 817 | 57.614% |

서로 같은817개 시작 랠리 상태를 사용한다.4타 이후 처음 유효한3구획 이력이 있는 시점이며,
초기 구획 누락이 있으면 시작이 더 늦을 수 있다. 해당 정책 부분집합에서
미관측 연속 도착구획이 있는61랠리를 제외했다.
F0 Bellman의 학습 환경 가치는58.860%, 경험 정책49.999%다. 차이는8.861%p이며
**피로 효과가 아닌 구종 선택의 모형 내 차이**다. 기존 시험에서 재추정한 환경에서는
57.682%와50.116%다. 해당 환경 추정에도 과거 시험 자료가 쓰였으므로 외부 검증이 아니다.
장기 Bellman과 즉시 W 최대화의 학습 환경 차이는 약0.296%p다.

초기 상태의18.85%는 더 낮은 문맥 계층으로 backoff한다. F0 추천의6.36%는 정확한
3구획 문맥에서는 미관측인 행동이다. 낮은 계층 지원과 정확 문맥 지원을 구별해야 한다.
이 비율은 초기 상태 기준이며 전체 방문 이력의 비율이라고 표현하지 않는다.

각4정책100,000회×3seed, 총 1,200,000회 Monte Carlo를 수행했다.
Bellman 잔차 7.96e-11, 최대 C=0.972320,
매 타구 최소 종료질량 하한 0.027680,
동일 정책 A/B 보완 오차 1.21e-09다.
모든 MC가4SE+1e-5 이내였고 미종결은 0회였다.
F0 정책의 기대 추가 타수는 7.060타다.

M0의 미래 기대 비용은 경험 정책 A/B=354.12/353.06에서 F0 Bellman=250.64/227.76 J/kg로
줄었다. 이는 전달 비용·계속 타구 이동·마지막 스윙을 포함한4타 이후 회계이며,
미관측 종료 후 추격 비용과 초기3타의 이미 지출한 비용은 포함하지 않는다.
생리 연결이 채택되지 않아 M0/M3 정책은 동일하고 예상 비용만 달라진다.

[정책 표](results/runs/20261201-natural-v3/policy_summary.csv), [MC](results/runs/20261201-natural-v3/policy_mc.csv),
[쌍체 MC](results/runs/20261201-natural-v3/policy_paired_mc.csv), [비용](results/runs/20261201-natural-v3/policy_energy.csv),
[정책4096상태](results/runs/20261201-natural-v3/natural_policy_grid.csv), [수렴 검사](results/runs/20261201-natural-v3/policy_validation.json).

### 독립 기전 자료와 그림

Wang의 실험 본문은24명, 피로표는24명, 수행표는25명/100행이다. 속도 평균도 완전히
재현되지 않는다. 참가자 한 명을 임의 제거하지 않고 모든 자료를 재계산했다.
[자료 감사](results/runs/20261201-natural-v3/external/laboratory_audit.json)와 [본문 대조](results/runs/20261201-natural-v3/external/laboratory_paper_discrepancies.csv)에 기록했다.
이 자료로 생리·실행 오차를 교정하지 않았고 독립 경기 전이 검증으로 대신하지 않았다.

요구된22개 그림 항목 중19개를 PNG+벡터PDF로 만들었다.
의도별 실행분포·실제 수신 대 잠재 착지·피로별 목표 추천의3항목은 자료 부족으로 BLOCKED다.
시나리오 그림은 제목과 원자료 표에서 SCENARIO_ASSUMPTION으로 표시한다.
[그림 목록](results/runs/20261201-natural-v3/figure_ledger.csv)을 통해 실제 결과·개념도·가정 계산을 구분할 수 있다.

### 최종 질문15개

| 질문 | 결과와 해석 |
|---|---|
| 1. 피로 의존 Q가 실제 예측을 개선했는가? | 확인하지 못했다. 모든 부하 확장 후보가 사전 추가 채택 기준을 통과하지 못해 F0를 유지했다. C는 구종·이력에 의존하나 검증된 생리적 피로에는 의존하지 않는다. |
| 2. 실행 오차 분포가 위치·실책을 더 잘 설명했는가? | BLOCKED. 지정 의도·비간섭 착지가 없어 위치분산과 실행분산을 분리하지 못한다. 계산 가능한 Gaussian/Student-t 적분을 실증 적합으로 표현하지 않는다. |
| 3. 피로–정확도/속도 관계를 검증했는가? | 경기에서 식별하지 못했다. 독립 실험의 방향성은 확인할 수 있지만 S1/S2 표본 수 불일치로 수치 교정을 중단했다. 점수를 표준편차로 변환하지 않았다. |
| 4. 거리·시간·순간능력으로 수신 실패를 설명했는가? | 물리 계산기는 구현·검증했다. 실패 타구의 가용시간과 수행능력 관측이 없으므로 실증 수신 예측의 개선은 미검증이다. |
| 5. 직전 강도가 누적 에너지보다 중요한가? | F2/필터는 개발 점추정에서 더 낮은 손실을 보였지만 신뢰구간은0을 포함한다. 변수집합·선수 통제도 달라 독립적인 피로 원인으로 해석하지 않는다. |
| 6. 이중 시간척도 모형은 개선했는가? | F4의 F2 대비 개발 손실 차이는 약-0.00036이며 사전0.001 기준과95%상한<0를 통과하지 못했다. 느린 필터의 공선성도 크다. |
| 7. M0/M3가 피로·수신을 설명했는가? | 누적량 F1_M0/M3 시험손실은0.402055/0.402020으로 F0보다 높았다. 비용 전달·회계는 가능하나 생리/수신 효과는 입증하지 못했다. |
| 8. 체력 소모를 유도하는 빌드업이 확인됐는가? | 현재 주 모형에서는 확인할 수 없다. 자연 Bellman의 양측 예상 비용은 오히려 더 짧은 모형 랠리와 함께 감소한다. 피로 연결을 끈 상태에서 체력 빌드업 효과를 주장할 수 없다. |
| 9. 피로 의존 정책이 더 높은 자연 승률인가? | 그 비교를 성립시킬 생리적 연결이 채택되지 않았다. 계산한 우위는 체력 비의존 구종 선택의 조건부 모형 값이며 피로 정책의 우위가 아니다. |
| 10. 승률 차이가 피로 때문인가 모형 때문인가? | 모형 구조·구종 선택에 의한 차이다. 주 전술 모형에 검증된 피로 계수가 없으므로 피로의 효과라고 해석하지 않는다. |
| 11. 독립 자료에서 예측력이 유지되는가? | 새 독립 완전경기 W/L/Q 시험은 BLOCKED다. 기존 시험 재사용, BFMD 비용 전달, 별도 실험 자료의 역할을 구분했다. |
| 12. 기존 Bellman 우위가 유지되는가? | 축소 자연 환경에서 경험 정책 대비 Bellman 값이 높다. 기존 강제소진 Bellman/CQL의 우위가 유지됐다는 뜻은 아니다. 그 정책들은 상태·행동·보상 계약이 달라 동일환경 비교를 하지 않았다. |
| 13. 확실한 파라미터와 불확실한 것은? | 경기 시계·관측 W/L/C 계수·통계적 K는 추정/검증했다. 목표별 오차, 최대속도·가속도, 실패 가용시간, CP/W′, 생리 회복·피로 민감도는 UNIDENTIFIED다. |
| 14. 어떤 추가 실험이 필요한가? | 지정 목표 전후 타구 좌표·속도·네트·아웃, 양 선수 연속운동과 셔틀3D 궤적·접촉, 별도 생리 피로·회복을 동시에 측정해야 한다. 양측 부하를 독립적으로 조작하면 식별에 도움이 된다. |
| 15. 실제 전략으로 제안할 범위는? | 현재는 관측 지원과 문맥 backoff를 표시한 구종 수준의 가설 생성·분석 도구다. 실제 승률 개선이나 피로를 이용한 코너 공략을 검증된 경기 처방으로 제안하지 않는다. |

### 검증과 보존

기존 연구 및 새 단위검사를 포함한183개 연구 테스트와6개 저장소 규칙 테스트가 통과했다.
미병합 PR22의 소규모3테스트도 별도로 재현했다. 기존1888파일의 해시가 일치한다.
동결 F0 계수 재로딩 차이는 2.22e-16,
전체 예측 확률합 최대 오차는 4.44e-16다.
[검증 결과](results/runs/20261201-natural-v3/verification.json), [기존 연구 무결성](results/runs/20261201-natural-v3/existing_research_integrity.json),
[실행 기록](results/runs/20261201-natural-v3/RUN.json), [테스트 로그](results/runs/20261201-natural-v3/validation/research_tests.log)를 제공한다.
최종 저장소 검사·CI·게시 상태는 PROJECT_STATUS.md에 갱신한다.

대용량 파생 결과는 원본을 보존하고 크기·SHA256·정확 생성 명령을 별도 기록한다.
전송 제약으로 게시하지 못한 완전 파일을 표본으로 대체해 전체 결과라고 부르지 않는다.

### 체력 소진 규칙을 대신하는 타구별 종료 확률

같은 타구에서 타구자 실점, 타구자 득점, 랠리 계속의 세 확률을 예측했다. 예전 규칙에서는 누적 비용이 예산에 도달하면 패배가 확정됐다. 기존 자연 종료 모형 F0는 최근 세 구획과 구종으로 세 사건의 확률을 추정한다. 여기에 준비 시간과 이동 요구를 더해 관측된 사건에 부여하는 확률이 평균적으로 높아지는지 확인했다. 세 사건의 로그손실은 낮을수록 좋고 단위는 타구당 nat이다.

| 실험과 개발 단계 1위 | 평가 자료 | 비교 모형 | 비교 모형 → 선정 후보의 로그손실 | 후보 − 비교 모형의 경기별 짝 재표집 95% 구간 |
|---|---|---|---:|---:|
| 1차, 타구 간격과 코트 위치 | 기존 Shuttle 시험 15경기, 7,143타 | 기존 F0 | 0.39024 → 0.38070 | −0.01305 ~ −0.00537 |
| 같은 후보 | 독립 BFMD 12경기, 4,848타 | 구종·시간·양 선수 위치와 직전 움직임을 사용한 B | 0.34382 → 0.33858 | −0.01278 ~ +0.00188 |
| 2차, 추정한 앞뒤 이동 방향의 반전 | Shuttle 검증 14경기, 7,482타 | 구종별 준비 시간 대조군 Bp | 0.35520 → 0.35436 | −0.00143 ~ −0.00023 |

1차에서 타구 간격 모형은 기존 시험 15경기 중 13경기에서 F0보다 낮은 로그손실을 보였다. 외부 BFMD에서도 평균 손실이 감소했지만 경기별 차이가 컸다. 현재 타구 간격만 남겼을 때 BFMD 손실은 0.33389로 더 낮았다. [후보 10개와 운동학적 가정](code/experiments/movement_end/PROTOCOL.md), [후보별 개발 지표](results/runs/20261202-movement-end-comparison/development_metrics.csv), [외부 비교와 이력 제거 결과](results/runs/20261202-movement-end-comparison/confirmation/paired_intervals.csv), [실행 기록](results/runs/20261202-movement-end-comparison/RUN.json).

2차에서는 선수 좌표가 없는 경기에서도 쓸 수 있도록 학습 경기에서 구종 조합별 전형적인 이동량을 구했다. 방향 반전 후보가 타구당 0.00085 개선됐고, 대조군과의 차이는 14경기 중 10경기에서 유리했다. 개발 단계에 정한 최소 개선폭 0.001에 못 미쳐 별도로 준비한 Ginting–Momota 9경기의 예측 점수는 열지 않았다. [후보 10개와 비교 기준](code/experiments/portable_end/PROTOCOL.md), [전체 개발 순위](results/runs/20261202-portable-end-comparison/development_metrics.csv), [경기 단위 불확실성](results/runs/20261202-portable-end-comparison/development_paired_intervals.csv), [실행 기록](results/runs/20261202-portable-end-comparison/RUN.json).

3차에서는 FineBadminton 저자들이 공개한 단식 영상 70개에서 타구자의 타격 구획과 시각을 읽었다. 득실은 자료가 마지막 타구에 명시한 판정을 사용했다. 같은 선수 조합의 영상은 함께 묶어 30개 대진을 학습에, 13개를 후보 선택에, 과거 자료에 없던 24개를 최종 확인에 배정했다. 선택 자료 3,054타에서 10개 중 가장 낮은 손실을 보인 후보는 타구자 실점 확률과 실점하지 않았을 때의 수신 확률을 나누고, 두 선수의 이전 부하를 각 확률에 넣은 모형이었다. 로그손실은 0.47175였고 부하 이력을 뺀 대응 모형은 0.47171이었다. 구종과 최근 세 접촉 구획만 쓰는 빈도 모형 C9는 0.46185, 같은 정보를 쓰는 규제 회귀는 0.45043이었다. 확인 대진을 열기 전 단계에서 3차 실험을 종료했다. [사전등록과 생리·운동학적 근거](code/experiments/contact_zone/PROTOCOL.md), [후보 순위와 대조군](results/runs/20261202-contact-zone-comparison/development_metrics.csv), [실행 기록](results/runs/20261202-contact-zone-comparison/RUN.json), [FineBadminton 자료 논문](https://doi.org/10.1145/3746027.3758218).

같은 양측 부하 모형을 Shuttle 학습 62경기에서 다시 적합했다. 원래 16구획 F0와 타격 위치가 확인된 시험 15경기 6,304타에서 비교한 손실은 F0가 0.39440, 양측 부하 모형이 0.39905였다. FineBadminton에서 적합한 계수를 그대로 옮긴 경우에는 0.45573이었다. 두 자료에서 모형의 식과 계수가 각각 얼마나 재현되는지 구분해 기록했다. [타구당 지표](results/runs/20261202-contact-zone-shuttle/metrics.csv), [같은 경기에서의 차이](results/runs/20261202-contact-zone-shuttle/paired_intervals.csv), [원래 F0와의 비교 실행](results/runs/20261202-contact-zone-shuttle/RUN.json).

4차에서는 최근 세 구획과 구종으로 구한 규제 회귀의 예측값을 보존하고, 이동이나 타구 간격에 따라 달라지는 부분만 추정했다. 학습 대진을 5개 묶음으로 나누고 각 묶음의 기준 확률을 다른 네 묶음에서 추정했다. 두 번의 짧은 준비 간격이 연이어 나타날 때의 상호작용을 추가한 후보가 10개 중 1위였다. FineBadminton 선택 3,054타에서 구획 회귀의 손실은 0.45043, 후보는 0.44876으로 상대 감소율은 0.37%였다. 대진별 짝 재표집에서 차이의 95% 구간은 −0.00461~+0.00119였다. 상호작용을 뺀 대조 모형은 0.44757로 더 낮았다. 이 단계에서도 확인 대진은 열지 않았다. [후보와 선택 기준](code/experiments/contact_offset/PROTOCOL.md), [후보 및 대조군](results/runs/20261202-contact-offset-comparison/development_metrics.csv), [실행 기록](results/runs/20261202-contact-offset-comparison/RUN.json).

원래 16구획 F0 확률에 같은 보정을 붙이고 Shuttle에서 계수를 다시 적합했을 때, 과거 시험 6,304타의 로그손실은 0.39440에서 0.39336으로 0.26% 감소했다. 경기 단위 95% 구간은 −0.00220~+0.00001이었다. FineBadminton의 보정 계수를 그대로 붙이면 손실은 0.39465였다. [원래 F0 비교 지표](results/runs/20261202-contact-offset-shuttle/metrics.csv), [경기별 불확실성](results/runs/20261202-contact-offset-shuttle/paired_intervals.csv), [실행 기록](results/runs/20261202-contact-offset-shuttle/RUN.json).

5차에서는 현재 타구자가 점프·슬라이스·짧은 스윙·네트 공격 중 어떤 동작을 했는지, 상대의 직전 타구가 어떤 구종으로 어디까지 얼마나 빨리 왔는지를 기록했다. 이 정보를 결합한 후보를 선택 대진에서 고정한 뒤, 앞선 실험에서 점수를 한 번도 구하지 않은 24대진 4,457타에서 확인했다. 구종과 접촉 구획을 쓴 기준의 로그손실 0.43240이 0.40298로 **6.80%** 줄었다. 24대진 중 23대진에서 후보의 손실이 더 낮았다. Brier 점수는 0.21789에서 0.20355로 줄었다. 이 모형에는 누적 운동 부하나 회복 상태가 들어가지 않는다. [후보 10개의 관측 시점과 기전](code/experiments/stroke_mechanics/PROTOCOL.md) · [새 대진 결과](results/runs/20261202-stroke-mechanics-comparison/confirmation/metrics.csv) · [대진별 차이](results/runs/20261202-stroke-mechanics-comparison/confirmation/paired_dyads.csv)

같은 새 대진에서 기록 여부만 반영한 대조의 손실은 0.41996, 세부 동작과 직전 비행의 범주까지 반영한 대조는 0.40973이었다. 후보에서 마지막 일곱 상호작용을 뺀 모형은 0.40389였다. 이들 상호작용으로 생긴 추가 감소 0.00091은 사전 기준에 미달했다. 과거 Shuttle 15경기 6,304타에서 그 자료가 기록한 동작에 맞춰 계수를 다시 적합하면 16구획 F0의 로그손실은 0.39440에서 0.38492로 2.40% 줄었다. Shuttle에는 일부 동작 표지가 없어 FineBadminton의 전체 계수를 검증할 수 없다. [확인구간과 기전별 대조](results/runs/20261202-stroke-mechanics-comparison/confirmation/paired_intervals.csv) · [Shuttle 원래 F0와의 비교](results/runs/20261202-stroke-mechanics-shuttle/metrics.csv) · [실행 기록](results/runs/20261202-stroke-mechanics-comparison/RUN.json)

### 실제 랠리가 모형의 체력 예산을 넘긴 경우

학습 자료의 중앙값으로 두 선수의 예산을 정하고 과거 시험 15경기의 실제 타구 순서에 기존 규칙을 적용했다. 비교 조건 중 가장 작은 25분위 예산으로도 네 번째 타구를 시작할 수 있었던 랠리를 대상으로 삼았다. 중간에 한쪽 예산만 먼저 바닥난 경우에도 그 선수가 실제로 랠리를 이긴 비율은 M0에서 135/277, M3에서 143/300이었다. 조기 종료로 잘린 랠리에서는 이후 실제로 타구가 중앙값 6번 더 오갔다.

| 모형 | 양쪽의 시작 예산 | 예산이 실제 종료를 앞당긴 랠리 | 경기 단위 95% 구간 |
|---|---:|---:|---:|
| M0_v2 | 348.26 J/kg | 402/816 (49.3%) | 45.9–52.4% |
| M3_v2 | 353.97 J/kg | 403/813 (49.6%) | 46.5–52.7% |

원래 순서에 따라 타구에서 실제 득실이 먼저 정해지면 이를 우선하고, 계속된 타구에서 이동 비용을 낸 뒤 처음 0에 닿은 시점만 셌다. 25분위 예산으로는 약 77~78%, 90분위 예산으로는 약 10~11%의 랠리가 일찍 끝났다. 이는 정해 놓은 예산이 실제 경기 경로와 얼마나 자주 충돌하는지를 나타낸다. [재생 기준과 출처](code/experiments/budget_replay/PROTOCOL.md) · [두 비용 모형의 전체 결과](results/runs/20261202-fixed-budget-replay/summary.csv) · [랠리별 최초 소진 시점과 실제 승자](results/runs/20261202-fixed-budget-replay/rallies.parquet) · [1~5차의 예측 변화 그림](results/runs/20261202-tactical-comparison-figures/round_comparison.png)

### 이전 운동 부하가 같은 타구 상황의 실패 확률을 바꾸는가

6차에서는 학습 62경기의 선수별 위치에서 이동량을 구해, 좌표가 없는 자료에서도 적용할 수 있는 구종·역할별 전형적인 부하를 추정했다. 검증 경기에서는 각 타구까지의 운동량과 확인 가능한 랠리 사이 시간을 사용했다. 누적만 하는 예산, 운동 중·휴식 중 회복률이 다른 예산, 빠른·느린 회복을 나눈 예산, 강도가 높은 구간의 초과 부하, 선수별 최근 부하 대비 상대적 소진 등 열 가지 구조를 비교했다. 각 구조에서 과거 타구의 기회와 간격은 동일하게 주고 개별 구간의 운동량 차이만 없앤 대조를 함께 적합했다. 어떤 후보도 완전히 소진된 선수를 자동으로 패배시키지 않는다. [열 가지 식과 판정 기준](code/experiments/fatigue_reserve/PROTOCOL.md)

선택 14경기 7,482타에서 후보 1위는 구간별 운동량 중 경과시간에 비례한 기준을 초과한 몫을 누적하고 45초 시간상수로 줄인 모형이었다. 현재 상황 기준의 로그손실은 0.354827, 초과 부하 모형은 0.354664, 운동량 차이만 지운 대응 모형은 0.354661이었다. 열 후보 모두 해당 대조 모형보다 손실이 높았다. 초과 부하 모형과 대응 모형의 손실 차이는 +0.000003, 경기 단위 95% 구간은 −0.000078~+0.000092였다. 과거 Shuttle 시험에서 같은 차이는 −0.000032, BFMD 12경기에서는 +0.000047이었다. 두 구간 모두 0을 포함했다. 9경기의 새 확인 자료는 사전 기준에 따라 예측 점수를 구하지 않았다. [선택 순위](results/runs/20261202-fatigue-reserve-comparison/development_metrics.csv) · [모든 기전별 대조](results/runs/20261202-fatigue-reserve-comparison/development_paired_intervals.csv) · [기존 두 자료에서의 결과](results/runs/20261202-fatigue-reserve-comparison/confirmation/paired_intervals.csv) · [실행 기록](results/runs/20261202-fatigue-reserve-comparison/RUN.json)

전술 요인과 누적 부하의 기여를 같은 타구에서 비교했다. 기존 F0와 현재 상황, 같은 수의 타구와 회복 기회를 네 모형에 공통으로 주었다. 전술에는 5차에서 선택한 동작·직전 비행의 조합 중 Shuttle이 기록한 변수를, 체력 부하에는 6차에서 선택한 초과 부하를 썼다. 62경기 학습에서 경기 밖 교차 적합을 거친 F0 확률을 사용했다.

| 실제 선수 위치로 과거 이동을 계산한 조건 | 과거 시험 15경기, 같은 6,304타의 로그손실 |
|---|---:|
| 공통 상황만 | 0.390219 |
| 공통 상황 + 전술 | 0.381782 |
| 공통 상황 + 초과 부하 | 0.390113 |
| 공통 상황 + 전술 + 초과 부하 | 0.381668 |

전술을 넣으면 공통 상황 대비 손실이 2.16% 줄었다. 여기에 실제 이동량으로 계산한 초과 부하를 더한 효과는 **0.030%**였다. 타구당 차이는 −0.000114였고, 경기 단위 95% 구간은 −0.000195~−0.000021이었다. 시험 15경기 중 12경기에서 같은 방향이었고, 선택 14경기에서는 0.040% 줄었다. 구종별 전형적인 이동량으로 같은 시험을 되풀이하면 추가 감소는 0.009%였고 구간에 0이 포함됐다. 실제 위치를 사용하면 소폭 개선이 보이지만 사전 기준인 2%에는 미달한다. [네 모형의 동일 조건](code/experiments/fatigue_context/PROTOCOL.md) · [예측 지표](results/runs/20261202-fatigue-context-factorial/metrics.csv) · [짝 비교와 신뢰구간](results/runs/20261202-fatigue-context-factorial/paired_intervals.csv) · [실행 기록](results/runs/20261202-fatigue-context-factorial/RUN.json)

예산을 바꾸어 조기 종료 비율이 얼마나 변하는지, 체력 이력만으로 실제 타구 예측이 얼마나 개선되는지를 한 그림에 나타냈다. [체력 예산과 예측력 그림](results/runs/20261202-fatigue-budget-figures/fatigue_budget_and_prediction.png) · [벡터 PDF](results/runs/20261202-fatigue-budget-figures/fatigue_budget_and_prediction.pdf) · [상대 감소율과 경기별 불확실성](results/runs/20261202-fatigue-budget-figures/history_panel.csv)

### 같은 이동을 한 선수에게 과거 제동 부담이 남는가

7차에서는 양 선수의 실제 코트 위치와 타구 시각을 연결했다. 이전에 얼마만큼 방향을 바꿨는지, 같은 방향으로 반복 이동한 부담이 남는지, 평소와 비교해 중앙 복귀가 느려졌는지를 서로 다른 열 가지 모형으로 표현했다. 구간별 이동 비용은 기존 M0와 M3에서 각각 계산했고 예산에 도달한 뒤에도 랠리가 계속될 수 있게 했다. 각 후보에는 이전 타구 수·시각·동작을 같게 두고 구간별 운동량을 학습 자료의 대표값으로 바꾼 대조가 있다. [모형별 수식과 시점](code/experiments/observed_reserve/PROTOCOL.md)

선택 14경기 7,454타의 1위는 빠르게 움직이던 선수가 반대 방향으로 돌아설 때 쌓인 제동 부담을 이후 90초의 시간상수로 줄인 모형이었다. 과거 시험 15경기 7,138타에서 현재 위치·동작을 아는 기준의 로그손실은 0.384401, 제동 부담을 더하면 0.384751이었다. 타구당 손실이 0.000350 증가했다(경기 단위 95% 구간 +0.000033~+0.000635). 과거 운동량을 대표값으로 바꾼 제동 모형의 손실은 0.384739였다. 어느 한 선수라도 M3 중앙값 예산의 75% 이상을 쓴 뒤 맞은 랠리별 첫 적격 타구 542개 중 481개는 상대의 다음 타구로 이어졌다. 이 타구들에서도 실제 부하를 쓴 제동 모형의 손실(0.385075)은 대표 운동량을 쓴 대조(0.385060)보다 높았다. [선택 단계의 전체 후보](results/runs/20261202-observed-reserve-comparison/development_metrics.csv) · [과거 시험의 동일 타구 비교](results/runs/20261202-observed-reserve-comparison/retrospective/paired_intervals.csv) · [예산 경계의 결과](results/runs/20261202-observed-reserve-comparison/retrospective/p50_stratum_coverage.csv) · [실행 기록](results/runs/20261202-observed-reserve-comparison/RUN.json)

### 체력 저하가 도달 한계에 가까운 공에 집중되는가

8차에서는 피로가 모든 타구에 똑같이 작용한다고 두지 않고, 지금 쳐야 하는 공까지 움직일 시간이 빠듯하거나 상대가 다음 공을 받기 어려운 경우를 구분했다. 현재 타구에서 상대가 실제로 어디로 달려갈지는 아직 알 수 없다. 그래서 다른 학습 경기에서 같은 종류의 타구에 뒤이은 수신 위치와 시간의 결합분포를 구해 여러 가능한 이동을 평균했다. 타구자와 상대의 과거 운동량에 따라 이동 가능 속력·가속도가 달라지는지를 계산했다. 정상적인 도달 난이도와 현재 위치·시간을 모든 모형에 공통으로 두었다. [10개 모형의 수식과 관측 시점](code/experiments/capacity_challenge/PROTOCOL.md)

선택 14경기 7,475타에서 미리 주 모형으로 정한 양측 도달 한계 모형의 로그손실은 0.353285였다. 현재 도달 난이도만 아는 기준은 0.353269, 이전 실제 부하를 대표값으로 바꾼 같은 모형은 0.353284였다. 앞뒤 속력과 좌우 속력에 서로 다른 한계를 둔 후보가 개발 손실 0.353172로 가장 낮았지만, 이 후보도 실제 운동량을 대표값으로 바꾸자 손실 차이가 타구당 0.00000005 미만이었다. 10개 모두 자기 대조 대비 사전 기준에 미달했다. [전체 후보 지표](results/runs/20261202-capacity-challenge-comparison/development_metrics.csv) · [같은 운동 기회와의 비교](results/runs/20261202-capacity-challenge-comparison/development_paired_intervals.csv)

과거 시험 15경기 7,172타에서도 양측 도달 한계 모형의 손실 0.387391은 대표 부하 대조의 0.387384와 가까웠다(차이 +0.000008, 경기 단위 95% 구간 −0.000001~+0.000019). 개발 경기에서 실제 부하와 대표 부하로 추정한 위험항의 상관은 양 역할 모두 약 0.997이었다. 현재까지 확보한 타구 간 위치와 시간에서는 누적 부하를 더 정밀하게 주어도, 같은 난이도의 공을 두 선수가 얼마나 다르게 받아내는지 구별하기 어려웠다. [과거 시험의 짝 비교](results/runs/20261202-capacity-challenge-comparison/retrospective/paired_intervals.csv) · [도달 한계 부근의 결과](results/runs/20261202-capacity-challenge-comparison/development_near_limit_quartile_metrics.csv) · [실행 기록](results/runs/20261202-capacity-challenge-comparison/RUN.json)

7차와 8차의 20개 후보를 같은 검증 경기에서 각자의 대조와 비교했다. 그림의 가로선은 실제 운동량으로 바꿨을 때 로그손실이 얼마나 달라졌는지 보여준다. [후보별 짝 비교 그림](results/runs/20261202-measured-work-figures/measured_work_by_model.png) · [벡터 PDF](results/runs/20261202-measured-work-figures/measured_work_by_model.pdf) · [수치와 경기 단위 구간](results/runs/20261202-measured-work-figures/paired_gains.csv)

### 긴 랠리 뒤 휴식이 다음 랠리의 길이를 예측하는가

Gómez 등이 2015년 대회에서 기록한 남자 867쌍과 여자 822쌍은 긴 랠리와 바로 다음 랠리를 연결한다. 긴 랠리의 실제 타수·지속시간과 다음 서브까지의 휴식시간을 이용해, 다음 랠리에서 k번째 타구까지 도달했을 때 그 타구로 끝날 확률을 예측했다. 각 대회의 남녀 경기를 통째로 제외하고 나머지 13개 대회에서 적합하는 과정을 14번 반복했다. 예측 시점에 알 수 있는 점수 상황과 타구 순번을 공통으로 주었다. [원자료와 변수 정의](https://doi.org/10.1371/journal.pone.0229604) · [부하와 휴식의 식 및 비교 기준](code/experiments/long_rally_recovery/PROTOCOL.md)

1,689개의 다음 랠리에서 관측한 16,193타의 종료·계속 로그손실은 앞선 타수·지속시간·휴식시간을 각각 반영하면 0.326608, 같은 시간 구조에서 대표 부하의 회복까지 넣으면 0.326625였다. 실제 부하가 휴식 중 지수적으로 줄어드는 항을 추가한 모형은 0.326682였다. 대표 부하 대조보다 손실이 0.000057 증가했고 대회 단위 95% 구간은 −0.000042~+0.000211이었다. 긴 랠리 후 실제로 쉬었던 시간까지 알아도, 이 식으로 다음 랠리의 길이 예측을 개선하지 못했다. 이 자료에서 확인한 사건은 랠리의 종료와 계속이다. [예측 오차](results/runs/20261202-long-rally-recovery/metrics.csv) · [대회 단위 짝 비교](results/runs/20261202-long-rally-recovery/paired_intervals.csv) · [실행 기록](results/runs/20261202-long-rally-recovery/RUN.json)

### 같은 대회에서 앞선 날짜에 치른 경기의 부담

10차는 같은 대회에서 직전 7일간 치른 단식 경기시간에 이틀의 반감기를 적용했다. 앞선 각 경기에서 해당 선수가 보통 뛸 것으로 예상된 시간과 실제 시간을 비교해, 평소보다 많이 뛴 선수가 오늘의 어려운 공에서 더 자주 실패하는지 검증했다. 두 모형 모두 선수의 이전 등급과 랭킹, 대진 일정, 현재·이전 구종을 사용했다. 같은 날의 정확한 경기 순서는 확인하기 어려워 같은 날의 경기시간은 제외했다. 두 선수의 이름·날짜·대회를 연결해 학습 62경기, 검증 13경기, 기존 시험 14경기를 확보했다. [대회별 원자료](https://doi.org/10.7910/DVN/RSAYV5) · [식과 검증 기준](code/experiments/tournament_reserve/PROTOCOL.md) · [경기별 연결 근거](results/tournament_reserve_inputs/focal_eligibility.csv)

| 타구별 로그손실 | 검증 13경기 9,003타 | 기존 시험 14경기 9,669타 |
|---|---:|---:|
| 등급·현재 상황 및 시간 | 0.321175 | 0.349391 |
| 일정과 선수별 예상 경기시간까지 | 0.321719 | 0.350791 |
| 실제 경기시간이 예상에서 벗어난 정도까지 | 0.321789 | 0.350858 |

기존 시험에서 실제 경기시간을 추가하면 10개 대회 중 한 대회에서 오차가 줄었다. 전체 타구당 로그손실 차이는 +0.000067(대회 단위 95% 구간 −0.000316~+0.000320)이었다. 두 선수의 이전 경기시간은 서로 달랐지만, 그 차이로 이후 타구의 득점·실점·지속을 더 잘 구분하지 못했다. 이 식으로 측정한 부하는 이전 단식 경기의 출전시간이며, 경기 사이의 훈련과 수면은 원자료에 없다. [검증 결과](results/runs/20261202-tournament-reserve-comparison/development_metrics.csv) · [기존 시험의 대회별 비교](results/runs/20261202-tournament-reserve-comparison/retrospective/paired_intervals.csv) · [실행 기록](results/runs/20261202-tournament-reserve-comparison/RUN.json)

### 이전 타격 뒤 다리를 다시 펴는 시간이 후속 타구의 오류를 예고하는가

11차는 이동량과 함께 선수 몸에서 관찰할 수 있는 수행 변화를 이용했다. 남자 단식 4개 대회 12경기의 영상에서 타격 때 앞선 다리를 정하고, 그 다리가 굽혀진 뒤 타격 전과 비교해 절반만큼 다시 펴지는 데 걸린 시간을 쟀다. 두 발목을 코트에 사영해 선수가 직전에 0.50 m 이상 움직였는지 확인했다. 구종·선수·진영·이동 방향·동작 크기가 비슷한 다른 대회 기록으로 기대 회복 시간을 구했다. 11,301타 중 이 측정이 가능했던 동작은 1,010개였다. 회복 시간의 중앙값은 0.133초였고, 21개는 0.50초까지 문턱에 도달하지 않아 그 시점에서 관측을 마쳤다. [런지와 피로에 관한 실험](https://pubmed.ncbi.nlm.nih.gov/36978693/) · [동작 정의와 시점](code/experiments/pose_recovery/PROTOCOL.md) · [경기별 측정 내역](results/pose_recovery_inputs/coverage.csv)

이전 동작의 관측이 끝난 뒤에만 다음 타구 예측에 사용했다. 한 대회의 준결승·결승 세 경기를 통째로 남기고 다른 세 대회에서 학습하는 과정을 네 번 반복했다. 결과가 확인된 10,594타 중 2,598타에서 두 선수 중 적어도 한 명의 앞선 회복 동작을 이용할 수 있었다. 대조 모형도 실제 이동량, 직전까지의 회복 시간과 현재 자세를 안다. 주 모형은 같은 선수의 회복 지연에 **그 동작 전에 실제로 얼마나 많이 뛰었는지**를 추가로 연결했다.

| 타구별 로그손실 | 4개 대회 12경기, 10,594타 |
|---|---:|
| 현재·직전 구종과 타구 간격·순번 | 0.306045 |
| 이동량·현재 자세·회복 지연까지 공통으로 사용 | 0.316010 |
| 회복 지연과 같은 동작의 대표 운동량을 연결 | 0.315868 |
| 회복 지연과 해당 선수의 실제 운동량 차이까지 연결 | 0.315917 |

실제 운동량 차이를 추가하면 대조 대비 오차가 0.0155% 늘었다(타구당 +0.000049, 대회 단위 95% 구간 −0.000001~+0.000139). 타구자 실점에 대한 부하 계수는 네 번의 학습에서 모두 0이었다. 이 표본에서는 구종과 타구 간격·순번만 사용한 모형이 가장 잘 예측했다. 영상으로 본 다리 펴짐은 한 시야에 투영된 동작이며 측정 기회가 제한적이었다. 네 대회 모두 앞선 연구에서 사용한 기록이다. [타구별 예측 지표](results/runs/20261202-observed-pose-recovery/metrics.csv) · [대회별 짝 비교](results/runs/20261202-observed-pose-recovery/paired_intervals.csv) · [실행 기록](results/runs/20261202-observed-pose-recovery/RUN.json)

동일한 전술·동작 조건에서 체력 정보를 추가한 다섯 비교를 아래 그림에 모았다. 6차 초과 부하에서 1,000타당 로그손실이 0.114 nat 감소했고, 나머지 네 비교에서는 손실이 소폭 증가했다. 표본과 대조 모형은 각 비교 안에서 일치한다. [체력 모형의 추가 예측력 그림](results/runs/20261202-fatigue-evidence-figures/fatigue_evidence.png) · [벡터 PDF](results/runs/20261202-fatigue-evidence-figures/fatigue_evidence.pdf) · [감소율과 95% 구간](results/runs/20261202-fatigue-evidence-figures/fatigue_evidence.csv)

### 운동 중 다음 회차 스매시의 정확도와 속도

Wang 등의 혼합 피로 실험에서 선수 한 명씩을 학습에서 제외하고, 그 선수의 운동 전과 직전 회차 기록으로 다음 20·40·60분 측정값을 예측했다. 수행표는 25명, 75개 예측 시점을 제공한다. 피로 측정표와 수행표에서 같은 번호에 기록된 성별이 네 곳 달라 두 표를 개인별로 연결할 수 없었다. 이 비교에서 운동 시간은 신체 과제와 정신 과제를 함께 수행한 시간이다. [실험 원문](https://doi.org/10.1371/journal.pone.0337467) · [자료 대조와 분석 방법](code/experiments/laboratory_reserve/PROTOCOL.md)

| 알려진 정보와 모형 | 스매시 정확도 오차(점) | 셔틀 속도 오차(km/h) |
|---|---:|---:|
| 선수 자신의 운동 전 기록 | 6.552 | 27.030 |
| 운동 전 기록과 회차별 평균 변화 | 2.471 | 23.194 |
| 회차별 평균 변화와 직전 수행 | 1.918 | 15.172 |
| 시간에 따라 포화되는 감소 곡선과 같은 직전 수행 | 1.948 | 14.864 |
| 회차별 평균 변화와 직전 수행에 개인별 수행 저하 항 추가 | 1.919 | 15.165 |

표의 값은 평균제곱근오차(RMSE)다. 선수마다 회차 평균에 비해 직전 속도와 정확도가 얼마나 낮았는지를 이용해 남은 수행 능력을 추정했다. 이 항을 추가한 뒤 주 지표인 정확도 오차는 0.001점 증가했다(선수 단위 95% 구간 −0.013~+0.018점). 보조 지표인 속도에서는 시간에 따라 감소가 완만해지는 곡선을 사용했을 때 회차별 평균을 쓴 경우보다 오차가 0.308 km/h 줄었다(2.03%, 95% 구간 0.182~0.428 km/h 감소). 두 모형 모두 같은 선수의 직전 수행을 알고 있었다. 이 결과가 설명하는 대상은 해당 운동 과제의 다음 스매시 속도다. [모형별 예측 오차](results/runs/20261202-laboratory-reserve/metrics.csv) · [선수 단위 짝 비교](results/runs/20261202-laboratory-reserve/paired_intervals.csv) · [실행 기록](results/runs/20261202-laboratory-reserve/RUN.json)

**원고 연결 위치.** §7.4 ‘체력 의존 종료 모형의 검증’에는 같은 전술 조건에서 과거 운동량을 더한 비교가 대응한다. §7.12 ‘타구로 정해지는 득실과 이동 비용’ 끝에는 관측 랠리에 예산을 적용한 재생 결과와 실제 타구별 확률 예측을 연결할 수 있다. §7.10~7.11의 정책·첫 타구 모의실험은 별도로 해석한다.
