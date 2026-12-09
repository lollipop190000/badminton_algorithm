# CQL v2: 문맥과 support를 고려한 전술 추천

## 1. 원인 / 하는 이유 / 개요

GRU 확률만으로 다음 행동을 고를 수 없어, 실제 기록으로부터 행동별 return을 학습하는 offline 정책을 추가했다. 이전 CQL v1의 행동·보상·문맥 구성은 v2로 대체되었으므로 v1 checkpoint·추천·지표는 게시하지 않는다.

## 2. 과정

frozen GRU hidden과 사전 관측 변수, 이전 타구/위치 문맥을 결합한 107차원 상태를 구성했다. train support≥50인 84개 (타구,Z1–Z16) 행동과 문맥별 mask를 사용했다. 같은 선수 t→t+2 macro-transition, terminal ±1 보상, gamma=0.99를 사용했고 action-balanced sampling으로 학습했다. alpha 후보와 epoch는 validation 기준으로 선택했다. 게시본 CLI 기본 경로는 configs/cql_config_v2.yaml과 outputs/cql_v2로 맞췄다.

의존 단계: 01 데이터 + 02 GRU/frozen hidden. `code/`에는 이 주제가 소유하는 실행 코드·설정·테스트가 있다. 다른 단계의 공통 코드를 중복 복사하지 않으며 루트 `run.py`가 실행 환경을 조립한다.

저장소 루트에서 실행한다:

```powershell
python run.py cql-build
python run.py cql-train
python run.py cql-evaluate
```

## 3. 결과

| 항목 | 결과 |
| --- | --- |
| 입력 차원 | 107.000000 |
| 파라미터 | 41172.000000 |
| 행동 수 | 84.000000 |
| test 상태 | 10033.000000 |
| 타구 종류 일치율 | 0.540616 |
| 타구·구획 완전 일치율 | 0.206120 |
| top-3 일치율 | 0.389814 |
| 실제 행동 평균 Q-rank | 6.272769 |
| 동일 타구 목표구획 거리(m) | 1.412090 |
| 추천 행동 종류 | 47.000000 |

선택 alpha=0.5, best epoch=5. [test 지표](results/cql_v2/metrics/cql_metrics.json), [추천](results/cql_v2/predictions/cql_test_recommendations.csv), [checkpoint](results/cql_v2/model/best_cql_model.pt). Z0·전역 저지원 추천은 0이며 문맥 backoff가 사용되는 상태가 존재한다. Q는 승률이 아니라 학습된 할인 return이다. 실제 행동과의 일치율은 정책의 우월성 검증이 아니므로 07 OPE를 별도로 수행했다.

결과를 다시 만들면 `.runtime/outputs` 또는 `.runtime/data`에 저장된다. 검토 후 `python run.py sync-results`로 주제별 `results/`를 갱신한다. 대용량 원자료·예산 격자 제외 기준과 완전한 Parquet 보존 여부는 루트 [PUBLICATION_MANIFEST.json](../PUBLICATION_MANIFEST.json)에 기록했다.

### 공통 상태를 사용하는 예산 CQL 확장

11번 통합 비용이 main에 반영된 뒤 M0_v2와 M3_v2 각각의 별도 run에서 replay와 CQL 본 학습을 수행한다. 비교 환경은 학습 경기로 적합한 strict M0 종료확률과 상대 pi*T를 공통 사용하고, 계산된 명시적 예산 전략·예산을 무시한 전략·관측 행동 분포·5개 CQL을 같은 시작 상태와 난수로 평가한다. 자연 종료의 마지막 스윙도 비용에 포함한다. 각 비용에서 수학적 전략을 다시 계산하고 CQL도 따로 학습하며, 기존 전략의 결과를 새 비용의 결과로 대체해 표시하지 않는다. 비용 이름 M0/M3와 종료 모형의 strict M0는 서로 다른 분류다.

우리 예산 전략과 같은 정보로 학습하는 별도 CQL 경로를 추가하였다. 입력은 최근 세 구역의 one-hot 48개, A/B 타구 차례 1개, 학습 비용 p90으로 정규화한 양측 남은 예산 2개로 51차원이다. 기존 107차원 CQL v2와 checkpoint는 보존한다. 행동은 고정된 128개 타구/구역 슬롯이며, 05와 같은 학습 자료 기반 support 마스크를 사용한다. 보상은 승패 +/-1, 동시 소진 0, gamma=1이다.

세 구역이 확보되는 4번째 타구 직전에 예산을 부여하고 이후의 비용을 반영한다. 같은 선수의 다음 차례까지 양측 비용을 차감하며, 자연 종료는 관측 승패와 마지막 스윙만, 계속 전이는 이동과 스윙을 부과한 뒤 예산 소진을 판정한다. 목표가 Z0인 종료 타구에는 관측된 목표 의도가 없으므로 학습 자료의 계속 타구 구역 분포로 가중 분할하고 이를 관측 행동과 구별하였다. 목표가 기록된 마지막 타구는 해당 구역을 보존한다.

9·10 통합 비용은 11번 주제에서 제공한다. 이 확장은 완전한 계속/종료 비용표를 받는 입력 계약, 실제 기록 replay, CQL 학습, 고정 정책 adapter, 보조 FQE 진단을 제공한다. 비용·마스크 해시가 바뀌면 새 replay와 재학습이 필요하다. 입력 형식, 실행 명령, 정책 호출 방법은 [연결 문서](code/BUDGET_CQL_HANDOFF.md)에 정리하였다. 아래의 기존 비용 연결 시험과 통합 비용 본 학습은 서로 다른 실행이다.

기준 비용 연결 실행은 `20261104-budget-cql-reference-v3-codex`이다. 기존 10/M0를 provisional 입력으로 사용하고 alpha=0.5, seed 42..46, 각 2 epoch의 CQL 및 2 epoch의 FQE로 실행 경로를 확인하였다. alpha 탐색이나 충분한 최종 학습을 수행한 결과로 해석하지 않는다. 코드 기준 commit은 `537ff7ddaf4d85e0bcb19b3298bae46f10ad75dd`이며 개발 중의 v1/v2 실행은 게시하지 않았다.

| 연결 시험 항목 | train | validation | test |
|---|---:|---:|---:|
| 원자료 랠리 수 | 4,035 | 876 | 966 |
| 4타구 이후 적격 랠리 수 | 3,392 | 753 | 816 |
| replay 행 수, 목표 가중 분할 포함 | 360,170 | 80,773 | 86,835 |
| 원 결정/예산 조합의 가중치 합 | 234,959 | 53,748 | 56,116 |
| 목표 미상 종료 가중치 비중 | 7.379% | 6.984% | 7.591% |

공통 마스크가 허용하는 전역 타구/구역 조합은 68개다. 5개 seed의 test 추천에서 support 위반은 모두 0이었다. 원자료에 목표가 기록된 표본에서 행동 일치율은 9.796~10.707%였으며, 보조 FQE의 적격 시작 상태 평균 return은 0.2725~0.2931이었다. 짧은 연결 시험의 진단 수치이며 전략의 승률이나 우열을 나타내지 않는다. 전체 test replay의 비용 차감·잔여량과 가중치 합을 대조했고, 저장 모델 5개의 adapter 추천 64개씩 총 320개가 진단 파일과 완전히 일치하였다. 연구 테스트 117개와 저장소 규칙 테스트 6개가 통과하였다.

근거: [데이터 RUN](results/budget_cql/runs/20261104-budget-cql-reference-v3-codex/RUN.json), [공통 계약](results/budget_cql/runs/20261104-budget-cql-reference-v3-codex/dataset_contract.json), [전체 감사표](results/budget_cql/runs/20261104-budget-cql-reference-v3-codex/dataset_audit.json), [학습 RUN](results/budget_cql/runs/20261104-budget-cql-reference-v3-codex/training/20261104-connection-5seeds/RUN.json), [5개 모델과 학습 지표](results/budget_cql/runs/20261104-budget-cql-reference-v3-codex/training/20261104-connection-5seeds/training_summary.json), [보조 진단](results/budget_cql/runs/20261104-budget-cql-reference-v3-codex/diagnostics/20261104-fqe-connection/diagnostics.json).

### M0_v2와 M3_v2의 독립 본 학습

11번의 `20261104-integrated-v2-kinggoddowon` 비용표와 종료 lookup의 입력 12개, 출력 37개의 해시를 확인한 뒤 두 비용을 독립적으로 연결하였다. `cost_status=validated`는 이 비용표의 전수 키·성분·대칭·전달 계산 검사를 통과했다는 뜻이다. 비용 자체의 생리학적 타당성을 입증한 상태 표시는 아니다. 비용 집계표의 최종 적합에는 train+validation 특징이 사용되었고 test는 사용되지 않았다. CQL의 행동 지원, 예산 척도와 평가 환경의 종료확률·상대 분포는 train으로만 정하였다.

| 항목 | M0_v2 | M3_v2 |
|---|---:|---:|
| train replay 행 수 | 359,176 | 358,958 |
| validation replay 행 수 | 80,605 | 80,422 |
| test replay 행 수 | 85,993 | 85,935 |
| train 원 결정/예산 조합 가중치 합 | 233,712 | 233,704 |
| validation 가중치 합 | 53,695 | 53,628 |
| test 가중치 합 | 55,546 | 55,552 |
| 예산 p25 | 102.4528 | 103.5150 |
| 예산 p50 | 251.5154 | 255.6107 |
| 예산 p75 | 479.5064 | 488.3151 |
| 예산 p90 | 806.4014 | 826.1299 |
| 선택 alpha | 0.1 | 0.1 |
| seed 42..46 선택 epoch | 5, 4, 4, 5, 4 | 5, 5, 4, 5, 4 |

예산 단위는 비용 모형의 J/kg 대리량이며, 4번째 타구부터의 학습 선수별 양의 소비량 6,408개에서 분위수를 구하였다(전체 6,784개 중 소비량 0인 376개 제외). M0와 M3는 같은 분위수 규칙을 사용하되 숫자는 각 비용으로 새로 계산한다. 따라서 두 모형의 조건은 같은 분위수 시나리오이지 같은 물리적 자원량이라고 해석하지 않는다.

두 run 모두 128-128 ReLU 망, 학습률 0.0003, 배치 1,024, action-balanced 지수 0.5, 최대 60 epoch와 patience 12를 사용하였다. seed 42에서 alpha 0.1/0.25/0.5를 탐색해 가중 validation TD가 가장 작은 0.1을 선택한 뒤 seed 42..46을 학습하였다. 각 seed는 16~17 epoch에서 조기 종료하였다. test는 설정 선택에 사용하지 않았다. TD 손실은 설정 선택용 대리 지표다.

공통 평가에서는 train으로 적합한 strict M0 종료 모형과 train의 상대 타구/구역 분포를 고정한다. **M0_v2와 M3_v2 각각에서 수학적 전략을 다시 계산하고, 그 비용으로 학습한 CQL과 비교한다.** 각 모형 안에서 16개 예산 조합과 두 초기 타구 차례의 32조건, 조건당 20,000회의 공통 난수를 적용한다. 초기 상태는 적격 train 랠리 3,392개의 4번째 타구 직전 분포에서 추출하고 처음 타구하는 선수를 평가 대상으로 정한다. 계속 전이의 양측 비용과 자연 종료의 마지막 스윙은 모든 정책에서 동일하게 처리한다. 추가로 상대 분포 temperature 0.75/1.25, 전체 비용 배수 0.9/1.1의 24조건을 평가한다.

이 비교는 수학적 전략을 계산한 동일한 추정 환경 안의 비교다. CQL 학습 seed 변동과 조건부 Monte Carlo 오차를 구분하고, 환경·비용 추정의 불확실성이 Monte Carlo 구간에 포함되지 않음을 명시한다. 목표 구역에 도착한다는 가정과 마지막 타구의 미상 구역 가중 분할 가정을 공유한다. 새 보조 FQE는 이 상태·보상·종료 규칙으로 계산하며 기존 07 OPE와 연결하지 않는다.
| 비용 | 데이터 실행 | 본 학습 | 보조 진단 |
|---|---|---|---|
| M0_v2 | [replay와 비용](results/budget_cql/runs/20261104-budget-cql-integrated-M0-codex/RUN.json) | [alpha와 5개 seed](results/budget_cql/runs/20261104-budget-cql-integrated-M0-codex/training/20261104-full-5seeds/training_summary.json) | [보조 FQE](results/budget_cql/runs/20261104-budget-cql-integrated-M0-codex/diagnostics/20261104-full-fqe/diagnostics.json) |
| M3_v2 | [replay와 비용](results/budget_cql/runs/20261104-budget-cql-integrated-M3-codex/RUN.json) | [alpha와 5개 seed](results/budget_cql/runs/20261104-budget-cql-integrated-M3-codex/training/20261104-full-5seeds/training_summary.json) | [보조 FQE](results/budget_cql/runs/20261104-budget-cql-integrated-M3-codex/diagnostics/20261104-full-fqe/diagnostics.json) |

두 비용의 10개 저장 모델에서 seed별 64개씩 총 640개 adapter 추천을 진단 파일과 대조해 완전 일치를 확인하였다. 두 replay 전체 1,051,089행의 비용 차감·잔여량·행동 마스크·상태 인코딩·보상을 대조하였다. 학습 배열의 종료 다음 상태는 bootstrap을 하지 않으므로 0으로 저장하며, 별도 행 기록에는 종료 후 잔여량을 보존한다. test 추천의 공통 마스크 위반은 0이었다. FQE의 시작 상태 평균 return은 M0에서 0.6820~0.7020, M3에서 0.6676~0.6847이며, 함수 근사값 일부는 보상 범위 [-1,1] 밖에 있다. 이 진단을 확률로 변환하거나 승률 비교를 대신하는 근거로 사용하지 않는다. [전수 대조와 모델 재현 검사](results/runs/20261104-integrated-cql-verification-codex/RUN.json)에 코드와 표를 보존하였다.

### 동일 모형 안의 정책 비교

M0_v2와 M3_v2 각각에서 CQL 5개 seed와 수학적 전략을 독립적으로 학습·계산하였다. 같은 비용 안의 정책들은 train으로 적합한 상대 분포, 종료확률, 공통 행동 마스크, 초기 상태·예산 및 난수를 공유한다. 기본 32조건과 민감도 24조건에서 정책 8개를 조건당 20,000회 평가하여 비용별 8,960,000회, 총 17,920,000회의 모의 랠리를 완료하였다. 아래 값은 무승부를 0.5로 둔 모형 승리 가치다.

| 비용 | 우리 예산 전략 | CQL 5 seed 평균 | 예산 무시 전략 | 지원 제한 경험 정책 | 우리 전략 - CQL (%p) | 차이의 조건부 95% MC 구간 (%p) |
|---|---:|---:|---:|---:|---:|---:|
| M0_v2 | 69.5534% | 58.8707% | 59.6891% | 49.8432% | +10.6827 | [10.5958, 10.7697] |
| M3_v2 | 69.8279% | 59.3493% | 59.6898% | 50.0791% | +10.4786 | [10.3934, 10.5638] |

기본 32조건을 동일 가중하고 CQL은 5개 학습 seed를 평균하였다. 구간은 같은 trial에서 CQL의 seed 평균과 우리 전략의 차이를 구한 뒤 독립적인 조건별 분산을 합한 Monte Carlo 구간이다. CQL의 학습 변동은 이 구간과 따로 보고한다.

| 비용 | CQL seed별 평균의 표준편차 (%p) | seed별 평균 범위 |
|---|---:|---:|
| M0_v2 | 0.3051 | 58.4702% - 59.1440% |
| M3_v2 | 0.2414 | 59.1359% - 59.6909% |

[전체 조건과 공통 난수 차이](results/runs/20261105-integrated-policy-comparison-codex/condition_comparison.csv), [정책별 지표](results/runs/20261105-integrated-policy-comparison-codex/policy_metrics.csv), [요약 RUN](results/runs/20261105-integrated-policy-comparison-codex/RUN.json)을 제공한다.

![정책별 모형 승리 가치](results/runs/20261105-integrated-policy-comparison-codex/model_comparison.png)

그림: 기본 32조건의 동일 가중 평균. 점은 CQL의 5개 학습 seed이며 환경 추정 오차 구간이 아니다.

![예산 조합별 승리 가치 차이](results/runs/20261105-integrated-policy-comparison-codex/budget_difference.png)

그림: 자기·상대 예산 분위수별 우리 전략과 CQL seed 평균의 차이(%p). 두 초기 타구 차례를 평균하였다.

### 비용, 소진과 자료 지원

| 비용 | 정책 | 자기 평균 비용 (대리량 J/kg) | 상대 평균 비용 | 자기 소진율 | 상대 소진율 | 동시 소진율 | 시작 이후 평균 타수 |
|---|---|---:|---:|---:|---:|---:|---:|
| M0_v2 | 우리 예산 전략 | 136.161 | 141.567 | 10.183% | 37.362% | 0.575% | 3.938 |
| M0_v2 | CQL 5 seed 평균 | 130.552 | 122.592 | 18.093% | 22.483% | 2.613% | 3.993 |
| M0_v2 | 예산 무시 전략 | 126.281 | 109.248 | 20.020% | 15.746% | 2.359% | 3.835 |
| M0_v2 | 지원 제한 경험 정책 | 160.749 | 169.151 | 26.642% | 28.633% | 4.581% | 4.377 |
| M3_v2 | 우리 예산 전략 | 136.854 | 144.727 | 9.986% | 38.062% | 0.523% | 3.914 |
| M3_v2 | CQL 5 seed 평균 | 133.816 | 128.567 | 17.699% | 23.994% | 2.285% | 3.999 |
| M3_v2 | 예산 무시 전략 | 127.517 | 109.589 | 19.835% | 15.424% | 2.197% | 3.854 |
| M3_v2 | 지원 제한 경험 정책 | 162.919 | 172.946 | 26.310% | 28.754% | 4.278% | 4.369 |

비용은 종료까지 차감한 모형 비용이고 평균 타수는 4번째 타구부터 종료까지다. 자기·상대 소진율은 각각 동시 소진도 포함한다. 관측 목표 구역을 제어 가능한 행동으로 취급하는 가정 아래의 결과이며 타구 정확도, 대사비용 또는 실제 경기 승률을 검증한 값이 아니다.

| 비용 | 추천된 행동의 학습 문맥 관측 수 최소 | 가중 중앙값의 seed 범위 | 가중 평균의 seed 범위 |
|---|---:|---:|---:|
| M0_v2 | 5 | 13.0 - 14.0 | 23.15 - 24.42 |
| M3_v2 | 5 | 13.0 - 14.0 | 23.65 - 24.59 |

위 지원 수는 held-out test replay에서 추천한 행동이 선택된 train backoff 문맥에서 관측된 횟수다. 목표 미상 분할 가중치를 사용하며 rollout 방문 상태의 지원 분포와는 다르다. [seed별 전수 지표](results/runs/20261105-integrated-policy-comparison-codex/recommendation_support.csv)에 분모와 분위수를 보존하였다.

### 상대 분포와 비용 추정치의 민감도

| 비용 | 조건 | 우리 전략 | CQL 평균 | 차이 (%p) |
|---|---|---:|---:|---:|
| M0_v2 | nominal_matched | 70.3787% | 56.9892% | +13.3896 |
| M0_v2 | opponent_T075 | 70.9100% | 56.8716% | +14.0384 |
| M0_v2 | opponent_T125 | 70.1704% | 57.0787% | +13.0917 |
| M0_v2 | cost090 | 67.4983% | 57.4801% | +10.0183 |
| M0_v2 | cost110 | 69.3921% | 56.5274% | +12.8647 |
| M3_v2 | nominal_matched | 70.6167% | 57.7352% | +12.8814 |
| M3_v2 | opponent_T075 | 71.1500% | 57.5565% | +13.5935 |
| M3_v2 | opponent_T125 | 70.3317% | 57.8528% | +12.4788 |
| M3_v2 | cost090 | 68.1763% | 58.2018% | +9.9744 |
| M3_v2 | cost110 | 69.7092% | 57.2145% | +12.4947 |

각 변화에서 해당 비용으로 학습·계산한 정책을 고정하였다. 기준 nominal_matched는 변화 조건과 같은 6개 예산·차례 조합이며 기본 32조건 평균과 구별한다. 상대 온도는 joint 타구·구역 분포 전체에 적용한다. M0/M3의 예산은 비용별로 다시 계산한 분위수이므로 두 비용 간 차이를 같은 물리적 자원의 효과로 해석하지 않는다.

### 수치 검증과 실패 기록의 보존

| 비용 | 정밀화 | 선정 128질의 최대 차이 | Bellman 최대 잔차 | 정확 비용 MC 구간 밖 최대 차이 | MC 검사 통과 |
|---|---:|---:|---:|---:|---:|
| M0_v2 | 160 → 320 | 0.015148727 | 9.999e-12 | 0.004255159 | 32/32 |
| M3_v2 | 200 → 400 | 0.017951798 | 0 | 0.005475017 | 32/32 |

연속 격자의 선정 질의 차이는 0.02 이하, Bellman 잔차는 1e-10 이하를 요구하였다. Monte Carlo 검사는 격자 기대값과 정확한 연속 비용 rollout 평균의 절대 차이에서 95% MC 오차를 뺀 값이 0.02 이하인지 확인한다. 선정 질의와 동일 모형 안의 수치 검사이며 전체 예산 영역에 대한 균일 오차 증명은 아니다.

M0와 M3의 80→160 차이는 각각 0.0337859882, 0.0401032710으로 실패하였다. M3 160→320도 로그의 여섯 자리에서 0.020123으로 기준을 넘었고 이후 13.5GB 배열 저장 중 공간 부족으로 중단되었다. 이 세 시도에서 정책 비교는 실행되지 않았다. 실패 RUN과 불완전 파일의 크기·해시를 보존하며 완료 비교와 구별한다.

M3 후속 계산은 승리 가치에 영향을 주지 않는 독립 ambiguity 확률 채널만 생략하였다. float64 승리 가치 식, 비용, tie breaking과 무승부 값 0.5는 같다. 작은 검증 환경의 양측 관점·소진 예제에서 기존 격자의 전 값을 대조했고 최종 정확 비용 Monte Carlo 검사를 유지했다. 남길 모든 정밀화 파일과 1GiB 여유 공간을 사전 확인하고 최종 파일을 미리 할당해 추가 대형 저장 복사를 피하였다.

실패 격자 및 불완전 파일의 무손실 압축은 [첫 보관 기록](results/runs/20261105-grid-storage-recovery-codex/RUN.json)에, 완료 M0 격자의 추가 무손실 보관은 [완료 격자 보관 기록](results/runs/20261105-complete-grid-storage-codex/RUN.json)에 보존하였다. 압축 해제 스트림의 SHA256가 원본과 일치한 뒤 비압축 사본을 대체했다. 학습 데이터, 모델과 기존 과학적 결과를 바꾸지 않았다. M0 격자 재사용에는 RESTORE.md에 따라 원래 해시를 복원해야 한다.

### 재현과 비교 범위

완료 비교 RUN은 [M0](results/budget_cql/runs/20261104-budget-cql-integrated-M0-codex/comparison/20261104-common-model-refined/RUN.json), [M3](results/budget_cql/runs/20261104-budget-cql-integrated-M3-codex/comparison/20261105-common-model-resolution400/RUN.json)다. 대형 격자는 GitHub 일반 파일에서 제외하고 각 large_artifacts.json에 전체 크기·SHA256를 기록하였다. 요약 표·그림은 게시된 전체 paired archive와 진단 파일만으로 재생성할 수 있다.

```powershell
python run.py prepare
python 03_cql_v2_policy/code/scripts/summarize_integrated_comparison.py --m0 .runtime/outputs/budget_cql/runs/20261104-budget-cql-integrated-M0-codex --m3 .runtime/outputs/budget_cql/runs/20261104-budget-cql-integrated-M3-codex --m0-comparison-id 20261104-common-model-refined --m3-comparison-id 20261105-common-model-resolution400 --out 03_cql_v2_policy/results/runs/<new-summary-id>
python run.py budget-cql-compare --run-id 20261104-budget-cql-integrated-M3-codex --training-id 20261104-full-5seeds --comparison-id <new-comparison-id> --grid-intervals 400 --max-grid-intervals 400 --mean-only-grid
```

M0를 처음부터 재계산할 때는 M0 run과 320구간을 사용한다. 완료된 학습과 비교를 확인하는 데 CQL 재학습은 필요하지 않다. 연구 테스트 149개와 저장소 규칙 테스트 6개가 통과하였다. 코드·수치 의존성·비용과 실행 해시를 고정해 완료 결과를 재현한다.

이 비교는 수학적 전략을 계산한 추정 환경 안의 비교다. 수학적 전략은 평가에 사용한 확률·비용 모형을 직접 최적화하므로 모형 안에서 유리할 수 있다. 상대의 전략 적응, 정확한 목표 실행과 실제 피로 변화는 평가하지 않았다. Monte Carlo 구간은 고정된 환경의 표본 오차만 포함하고 비용·종료확률 추정 오차를 포함하지 않는다. 보조 FQE의 근사값으로 정책 우열을 대체하지 않는다.

### 스매시 특화 상대 비교 (정식 실험)

PR #15의 train 적합 strict M0 종료확률 및 통합 M0_v2/M3_v2 비용·공통 상태·행동 마스크를 재사용한다. 상대의 스매시 선택 확률에 1.5 가중치를 곱하고 각 상태에서 정규화한다. 같은 상대의 스매시 자연 종료 시 득점/실점 오즈를 1.5배(조건부 로짓 절편 +ln(1.5)) 조정하되 랠리 지속 및 전체 자연 종료 확률은 그대로 둔다. 나머지 타구, 목표 구역 조건부 분포, 비용, 종료 우선순위는 유지한다. 별도로 발표한 고정 Q 체력 재적합 모형으로 교체하지 않으므로 기존 PR #15 환경과의 변경 요인을 분리한다. A/B 역할을 바꾼 두 확률·비용 텐서가 정확히 교환되는지 검사한 뒤 같은 가치 격자를 활용한다.

수학적 전략은 새 상대 분포와 종료확률에서 다시 계산하며, 각 비용의 기존 예산 CQL 5개 seed는 학습하지 않고 체크포인트 그대로 평가한다. 16개 예산 조합 × 두 초기 차례(32조건)에서 공통 난수, 조건당 20,000회, 우리 전략과 CQL 5개를 비교한다. 기존 24개 비용/온도 민감도 조건은 이번 특화형 실험에서 생략한다. 예산 격자 정밀화와 실제 연속 비용 Monte Carlo 검증은 유지한다. 13.5GB 이상의 두 채널 격자는 별도 저장하지 않고 기존 검증된 1채널 float64 계산을 사용할 수 있다.

```powershell
python run.py budget-cql-compare --run-id 20261104-budget-cql-integrated-M0-codex --training-id 20261104-full-5seeds --comparison-id <새-run-id> --grid-intervals 320 --max-grid-intervals 320 --mean-only-grid --smash-specialist --cpu
```

M3_v2는 해당 M3 run과 400구간을 사용한다. 결과는 `specialist_aggregate.json`, `specialist_paired.csv`, 기존 `metrics.csv`, paired episode archive 및 검증 RUN에 기록한다. 2026-11-25 RunPod의 두 정식 계산에서 수치 검증과 전체 32조건의 Monte Carlo 평가를 완료하였다. 가상의 특화형 상대와 기존 추정 환경 내 비교이며 실제 선수의 특성이나 경기 승률을 실측한 것은 아니다.

RunPod 성능 측정 전용 (정식 결과 아님): `python run.py exec scripts/benchmark_smash.py --out /workspace/pilot.json --intervals 16 --samples 500`. 작은 격자 및 기존 5개 체크포인트 로딩·양측 역할 전환·모의 랠리의 실제 시간을 기록한다.

#### 정식 결과 및 전략 행동 비교

동일 예산·차례의 32조건을 같은 비중으로 평균하였다. CQL은 해당 비용의 기존 5개 체크포인트 평균이다. 승리 가치는 무승부 0.5를 포함한 모형 내부 결과이다.

| 비용 | 상대 | 우리 전략 | CQL | 차이 (%p) |
|---|---|---:|---:|---:|
| M0_v2 | 일반 (PR #15) | 69.5534% | 58.8707% | +10.6827 |
| M0_v2 | 스매시 특화 | 68.6750% | 57.7598% | +10.9152 |
| M3_v2 | 일반 (PR #15) | 69.8279% | 59.3493% | +10.4786 |
| M3_v2 | 스매시 특화 | 68.9406% | 58.2267% | +10.7140 |

M0·M3 특화형의 짝지은 차이 95% 조건부 MC 구간은 각각 [10.8266, 11.0038]%p, [10.6272, 10.8007]%p이다. 두 모형 모두 일반 상대일 때보다 우리 전략의 승리 가치는 약 0.88~0.89%p 감소했으나 고정 CQL은 약 1.11~1.12%p 감소하였다. 이는 상대 분포 변경과 수학 전략의 재최적화가 함께 적용된 비교이므로 재최적화의 독립적 인과효과로 해석하지 않는다.

| 비용·전략 | 자기 평균 비용 (일반 → 특화) | 상대 평균 비용 (일반 → 특화) | 자기 소진율 (일반 → 특화) | 상대 소진율 (일반 → 특화) | 평균 타수 (일반 → 특화) |
|---|---:|---:|---:|---:|---:|
| M0 우리 전략 | 136.16 → 135.87 | 141.57 → 142.04 | 10.18% → 9.75% | 37.36% → 37.19% | 3.938 → 3.949 |
| M0 CQL | 130.55 → 126.42 | 122.59 → 119.90 | 18.09% → 17.20% | 22.48% → 21.93% | 3.993 → 3.976 |
| M3 우리 전략 | 136.85 → 136.72 | 144.73 → 145.07 | 9.99% → 9.55% | 38.06% → 37.79% | 3.914 → 3.935 |
| M3 CQL | 133.82 → 129.61 | 128.57 → 126.09 | 17.70% → 16.84% | 23.99% → 23.51% | 3.999 → 3.981 |

비용 단위는 J/kg 대리량이다. 스매시 특화 조건에서 우리 전략은 CQL보다 상대 평균 소비량을 크게 유지하고 자기 소진 위험을 낮게 유지하였다. 자기 비용 절대량 자체는 CQL보다 크므로 단순히 에너지를 적게 쓰는 방식이라고 설명하지 않는다. 모의 랠리 원본에는 개별 타구·목표 구역의 action ID가 기록되지 않았으므로 위 값에서 특정 타구 선택 증가를 단정할 수 없다. 동일 시작 상태와 초기 예산에서 일반 상대용과 특화 상대용 Bellman 추천 행동을 직접 대조하는 별도 격자 진단을 추가하였다. 이는 정식 격자보다 작은 격자로 계산하는 보조 분석이며 결과를 정식 시뮬레이션의 전체 타구 빈도로 해석하지 않는다.

| 비용 | 정밀화 | 선정 질의 최대 차이 | Bellman 잔차 | 연속 비용 MC 검사 |
|---|---|---:|---:|---:|
| M0_v2 | 160 → 320 | 0.019755714 | 0 | 32/32 통과 |
| M3_v2 | 200 → 400 | 0.014149117 | 0 | 32/32 통과 |

정식 계산 원본 ZIP 2개와 각 32개 paired episode NPZ의 SHA256를 확인하였다. 본 PR에는 두 비용의 원본 RUN 및 모든 64개 paired episode NPZ, 조건별 지표와 수치 검증 결과를 게시한다. 큰 가치 배열은 원래 실행 단계에서 제외되었고 `large_artifacts.json`의 크기·SHA256·재생성 명령으로 기록하였다. 전체 원본 ZIP도 별도 보관하였다.

- [정식 결과 및 검증 RUN](results/runs/20261125-smash-specialist-comparison/RUN.json)
- [상대별 전략 행동 비교 CSV](results/runs/20261125-smash-specialist-comparison/strategy_behavior.csv)
- [원본 ZIP 및 paired episode SHA256](results/runs/20261125-smash-specialist-comparison/archive_provenance.json)

- [스매시 특화 M0 원본 RUN](results/budget_cql/runs/20261104-budget-cql-integrated-M0-codex/comparison/smash-specialist-45593798030-1/RUN.json)
- [스매시 특화 M3 원본 RUN](results/budget_cql/runs/20261104-budget-cql-integrated-M3-codex/comparison/smash-specialist-45593798030-1/RUN.json)

#### 초기 상태별 타구·목표 구역 추천의 변화 (보조 분석)

2026-11-26 무료 GitHub Actions에서 일반·스매시 특화 상대의 Bellman 전략을 동일한 초기 상태 및 예산에서 직접 비교했다. 비용 모형별 21,904개 질의(32조건)를 train 초기 상태 분포로 가중하였다. CQL 재학습 및 모의 랠리 재실행은 하지 않았다. M0 40→80, M3 50→100 구간 격자를 사용했으며 세밀한 보조 격자의 두 Bellman 잔차는 모두 0이었다.

| 비용 | 타구·구역 조합 변경률 | 타구 변경률 | 구역 변경률 | 격자 간 일반/특화 추천 일치율 |
|---|---:|---:|---:|---:|
| M0_v2 | 17.52% | 6.39% | 17.11% | 89.77% / 89.88% |
| M3_v2 | 18.15% | 7.76% | 17.93% | 93.31% / 92.90% |

| 타구 | M0 일반 → 특화 | M3 일반 → 특화 |
|---|---:|---:|
| 수비 타구 | 1.09% → 1.27% | 0.93% → 1.02% |
| 드라이브 | 2.59% → 1.81% | 2.07% → 1.70% |
| 드롭 | 9.73% → 12.64% | 10.88% → 14.54% |
| 헤어핀 | 21.48% → 23.28% | 17.81% → 20.38% |
| 하이클리어 | 8.99% → 5.99% | 10.68% → 6.27% |
| 푸시 | 20.22% → 19.65% | 19.53% → 18.81% |
| 스매시 | 28.97% → 29.51% | 29.10% → 29.67% |
| 언더클리어 | 6.93% → 5.85% | 9.02% → 7.60% |

두 비용 모형 모두 하이클리어·언더클리어의 추천 비중은 감소하고 드롭·헤어핀의 비중은 증가하였다. 가장 큰 타구 전환은 하이클리어→드롭(M0 2.47%, M3 3.51%)이었다. 목표 구역 4·7은 감소, 9·10·12는 증가했다. 즉 스매시 특화 상대에 대해 상대 공격 기회를 줄이는 짧은 타구 위주로 옮겨가는 경향과 일치한다. 다만 격자가 정식 실험보다 작고, 초기 상태에서의 추천 비중이므로 전체 랠리의 실제 타구 빈도나 인과효과로 해석하지 않는다.

- [추가 분석 RUN](results/runs/20261126-smash-initial-action-audit/RUN.json)
- [M0 상세 결과](results/runs/20261126-smash-initial-action-audit/M0/summary.json)
- [M3 상세 결과](results/runs/20261126-smash-initial-action-audit/M3/summary.json)
- [GitHub Actions 실행 기록](https://github.com/lollipop190000/badminton_algorithm/actions/runs/45730850151)

#### CQL과 우리 전략의 타구·목표 구역 선택 비교

동일한 초기 상태·예산 21,904개 질의에서 기존 CQL 5개 seed(42–46)의 지원 행동 중 Q값 최대 행동을 CPU에서 추론해 산술평균하였다. 원본 10개 체크포인트, 입력 계약, 공통 행동 마스크 및 초기 분포의 크기와 SHA256, 체크포인트 비용·마스크 지문을 검증하였다. 학습과 모의 랠리는 다시 실행하지 않았다. 수학 전략 역시 각 상황에서 승리 가치를 최대화하는 타구·구역 조합을 고른다. 아래 비율은 상황 가중 추천 빈도이지 무작위 행동 확률이나 전체 랠리 실측 분포가 아니다.

| 타구 | M0 일반 | M0 특화 | M0 CQL | M3 일반 | M3 특화 | M3 CQL |
|---|---:|---:|---:|---:|---:|---:|
| 스매시 | 28.97% | 29.51% | 46.57% | 29.10% | 29.67% | 42.21% |
| 헤어핀 | 21.48% | 23.28% | 6.29% | 17.81% | 20.38% | 4.75% |
| 푸시 | 20.22% | 19.65% | 20.07% | 19.53% | 18.81% | 20.65% |
| 드롭 | 9.73% | 12.64% | 1.82% | 10.88% | 14.54% | 3.71% |
| 언더클리어 | 6.93% | 5.85% | 14.73% | 9.02% | 7.60% | 15.94% |
| 하이클리어 | 8.99% | 5.99% | 4.18% | 10.68% | 6.27% | 5.62% |
| 드라이브 | 2.59% | 1.81% | 5.10% | 2.07% | 1.70% | 5.56% |
| 수비 타구 | 1.09% | 1.27% | 1.24% | 0.93% | 1.02% | 1.56% |

CQL은 동일 초기 상태에서는 상대 유형에 따라 정책이 달라지지 않는다. M0·M3 모두 수학 전략의 스매시 추천은 약 29–30%인 반면 CQL은 42–47%이며, 수학 전략이 드롭과 헤어핀을 더 자주 추천한다. 스매시 특화 상대에 대한 재최적화로 수학 전략의 드롭·헤어핀 비중은 더 증가하고 하이클리어 비중은 감소했다. 이 차이는 초기 상태 보조 격자 분석에 한정되며 특정 타구 변화가 승률 차이의 직접 원인이라고 단정하지 않는다.

- [세 전략의 타구별 비교 CSV](results/runs/20261126-smash-initial-action-audit/shot_comparison.csv)
- [세 전략의 16구역 비교 CSV](results/runs/20261126-smash-initial-action-audit/zone_comparison.csv)
- [CQL seed별 원본 결과 및 입력 SHA256](results/runs/20261126-smash-initial-action-audit/cql_initial_action_shares.json)
- 재현: `python run.py exec scripts/audit_cql_initial_actions.py` (공개 저장소의 고정 commit을 읽는 `gh` CLI, NumPy, pandas, PyTorch 필요; 업로드 없음).


### 악셀센 상대의 타구·구역 선택 분포

#### 1. 원인 / 하는 이유 / 개요

악셀센이 친 실제 타구에서 상대 행동 확률표를 적합하고, 같은 조건에서 계산한 예산 전략과 기존 CQL의 결과가 얼마나 달라지는지 비교했다. 일반 상대 및 스매시 특화 상대와 같은 방식으로 최근 세 타구의 도착 구역을 상태로 사용한다.

#### 2. 과정

ShuttleSet·ShuttleSet22의 20경기 45세트를 기존 16구역과 8종 랠리 타구로 변환했다. 기존 제외 규칙과 4번째 타구부터의 상태 구성 조건을 거쳐 악셀센 타구 4,340개를 사용했다. 계속 타구는 3,938개이며, 실제 관측된 3구역 상태는 1,609개다. 타구·결과 빈도는 최근 1·2·3구역에서 각각 50·200·1,000의 기존 가중치로 평활화했다. 악셀센이 타구할 때의 타구·목표 구역 확률을 교체했으며, 상태·타구별 종료확률과 두 선수의 비용·행동 지원은 PR #15에서 사용한 값을 적용했다.

경기별 진단에서는 악셀센 경기 한 개씩을 빼고, 비교용 일반 분포에는 해당 20경기를 전부 제외했다. 기존 일반 학습 자료와 겹친 경기는 12개다. 최종 모의랠리용 상대는 20경기를 전부 사용했다. 두 비용 모형 모두 시드 42~46의 기존 CQL을 불러왔으며, 같은 32개 초기 조건을 조건당 정책별 20,000회 평가했다. 지난 스매시 특화 이력과 64개 조건의 초기 상태 배열이 일치함을 대조했다.

#### 3. 결과

| 비용 | 상대 | 우리 예산 전략 | CQL 5 시드 평균 | 차이 (%p) |
|---|---|---:|---:|---:|
| M0_v2 | 일반 | 69.5534% | 58.8707% | +10.6827 |
| M0_v2 | 스매시 특화 | 68.6750% | 57.7598% | +10.9152 |
| M0_v2 | 악셀센 | 68.9488% | 58.3908% | +10.5580 |
| M3_v2 | 일반 | 69.8279% | 59.3493% | +10.4786 |
| M3_v2 | 스매시 특화 | 68.9406% | 58.2267% | +10.7140 |
| M3_v2 | 악셀센 · 고정 400구간 | 69.3034% | 58.7613% | +10.5421 |

무승부를 0.5로 둔 모형 승리 가치다. 악셀센 상대 정책 차이의 짝지은 조건부 95% Monte Carlo 구간은 M0 [+10.4692, +10.6468]%p, M3 [+10.4551, +10.6291]%p였다. 경기별 진단에서 타구 종류 로그손실은 일반 1.2785, 악셀센 1.2821이었고, 계속 타구의 목표 구역 조건부 로그손실은 1.9259에서 1.8927로 감소했다.

M0의 160→320구간 최대 차이는 1.8168%p로 기준을 통과했다. M3의 200→400구간 최대 차이는 **2.0514%p로 기준 2.00%p를 초과했다.** Bellman 잔차는 두 비용에서 0이었다. M3는 사용자 요청에 따라 이전 400구간 배열을 다시 계산하고 SHA-256 일치를 확인한 뒤 고정 해상도로 모의랠리를 실행했다. 연속 비용 Monte Carlo 검사는 M0와 M3 모두 32/32를 통과했고, M3의 격자 정밀화 결과는 실패 상태로 보존했다. 실험 결과는 추정된 모형 환경에 한정되며 실제 경기 승률이나 피로 효과를 검증하지 않는다.

[실행 기록](results/runs/20261202-axelsen-opponent-comparison/RUN.json) · [전체 비교표](results/runs/20261202-axelsen-opponent-comparison/comparison.csv) · [입력 재현](results/runs/20261202-axelsen-opponent-comparison/REPRODUCE.md) · [M3 격자 검증 원기록](results/runs/20261202-axelsen-opponent-comparison/m3_grid_reference.json)

#### 악셀센 상대 모형에서의 추천 랠리 전개

M0의 A 타구 차례에서 학습 자료에 가장 자주 나온 세 타구 이력 여섯 개를 선택했다. 양쪽의 초기 예산은 각각 102.45 모형 단위다. 각 행은 이력, 예산 전략의 첫 추천, 악셀센의 최빈 리턴, 그 리턴 이후 갱신된 이력과 남은 예산에서의 후속 추천을 보여준다. 리턴 확률은 우리 다음 타구까지 랠리가 이어지는 경우를 분모로 하였다. 검은 점선 화살표는 동일 선수의 연속 수구 구역을 연결하고, 원은 수구 구역이 같은 경우를 나타낸다.

![Recommended rally sequences against the Axelsen model](results/runs/20261202-axelsen-rally-sequences/axelsen-rally-sequences-player-movement.png)

[벡터 PDF](results/runs/20261202-axelsen-rally-sequences/axelsen-rally-sequences-player-movement.pdf) · [타구·구역별 리턴 확률과 추천](results/runs/20261202-axelsen-rally-sequences/sequences.json) · [재현 방법](results/runs/20261202-axelsen-rally-sequences/REPRODUCE.md)

### 일반 상대와 악셀센 상대 모의랠리 비교

기존 두 릴리스의 M0·M3 기본 32조건을 분석했다. 각 조건에서 벨만 전략과 CQL 5개 시드를 같은 시작 상태에서 비교했고, 총 15,360,000랠리와 60,870,027개 모의 타구를 집계했다.

- 벨만 승률은 CQL 평균보다 11.3~11.7%p 높았다. 두 선수의 시작 예산이 모두 최저인 조건에서는 격차가 35.6~37.5%p로 가장 컸다.
- 상대 체력 소진으로 얻은 승리 비율은 벨만이 15.8~17.3%p 높았다. 전체 랠리를 분모로 세 승리 유형의 차이를 더하면 승률 격차가 된다.
- 공통으로 관찰된 도착 구역·남은 예산·타구 순서에서는 벨만이 헤어핀과 드롭을 더 많이 선택했다. 동일한 시작 상태에서 상대 모형을 바꿨을 때 벨만의 첫 모의 타구 선택은 23.9~25.4%에서 달라졌다.
- 실제 악셀센 20경기에서 하이클리어 비중은 3.64%, 언더클리어는 24.17%였다. 두 분류의 합은 해당 경기를 제외한 일반 학습 표본과 비슷했다. 경기별 검증에서 악셀센 모형의 타구 종류 예측은 일반 모형보다 개선되지 않았다.

[분석 재현](results/runs/20261208-regular-axelsen-rally-analysis/REPRODUCE.md) · [모의랠리 결과표와 그림](results/runs/20261208-regular-axelsen-rally-analysis/comparison/README.md) · [실제 경기 대조](results/runs/20261208-regular-axelsen-rally-analysis/calibration/README.md) · [실행 기록](results/runs/20261208-regular-axelsen-rally-analysis/RUN.json)

### 직전 샷과 두 구역에 따른 일반 상대의 응답

일반 경기의 학습 62경기에서, 직전 상대 샷에 대한 응답 26,697건과 이어진 타구의 도착 구역 23,655건을 집계했다. 직전 샷과 최근 두 도착 구역으로 상대 리턴 종류 및 목표 구역을 추정했다. 직전 샷은 유지하고 위치 조건을 줄인 분포로 표본이 드문 조건을 보정했다.

별도 15경기에서 리턴 종류의 로그 손실은 직전 샷 없이 3구역을 쓴 모형 1.244, 직전 샷과 2구역을 쓴 모형 1.062였다. 스매시 반격은 실제 응답 761건 중 1건이었으며, 새 모형의 평균 예측은 0.058%였다.

[확률표·벨만 연결·재현 방법](results/runs/20261208-two-zone-opponent-response/REPRODUCE.md) · [샷 확률과 표본 수](results/runs/20261208-two-zone-opponent-response/shot_probability_table.csv) · [실행 기록](results/runs/20261208-two-zone-opponent-response/RUN.json)

![직전 구종별 상대 응답과 시험 예측 오차](results/figures/two_zone_response/two_zone_response.png)

**직전 구종별 상대 응답과 시험 예측 오차.** 왼쪽은 학습 62경기의 응답 26,697건에서 직전 구종별로 집계한 리턴 분포다. 행마다 가장 자주 나온 리턴에 그 비율(%)을 표시했다. 오른쪽은 시험 15경기 6,149타에서 최근 도착 구역의 수를 바꾸며 계산한 리턴 구종의 평균 로그 손실이다. 값이 작을수록 실제 응답에 높은 확률을 배정했다. 직전 구종을 제외한 3구역 모형은 1.244, 직전 구종을 포함한 2구역 모형은 1.062였다.

기준 원고 §6.2에서 상대 행동 분포를 정의하고, §7.1 표 12 뒤에서 리턴 구종의 별도 검증으로 이 그림을 제시한다. [벡터 PDF](results/figures/two_zone_response/two_zone_response.pdf) · [320 dpi PNG](results/figures/two_zone_response/two_zone_response.png) · [구종별 빈도](results/runs/20261208-two-zone-opponent-response/opponent_response.npz) · [시험 결과](results/runs/20261208-two-zone-opponent-response/validation.json)

저장소 루트에서 `python run.py exec -m scripts.plot_two_zone_response`로 두 파일을 다시 생성할 수 있다.

### 벨만 격자 보관

악셀센 상대용 M0·M3 벨만 격자를 RunPod 32 vCPU에서 계산했다. Numba의 벨만 계산 스레드도 32개로 설정했다. 원본 배열은 총 17.29 GB, GitHub Release의 압축 조각은 총 6.74 GB다. 분할 압축을 풀어 복원한 두 파일의 SHA-256을 이번 계산의 원본과 대조했다. 모의 랠리 실행은 포함하지 않았다.

| 격자 | 구간 | 정밀화 최대 차이 | 이전 배열 SHA-256 |
|---|---:|---:|---|
| m0-axelsen | 320 | 1.8168%p (통과) | 일치 |
| m3-axelsen | 400 | 2.0514%p (기준 초과) | 일치 |

[GitHub Release](https://github.com/lollipop190000/badminton_algorithm/releases/tag/axelsen-bellman-grids-20261204) · [복원 방법](results/runs/20261204-bellman-grid-archive/REPRODUCE.md) · [실행 기록](results/runs/20261204-bellman-grid-archive/RUN.json)
