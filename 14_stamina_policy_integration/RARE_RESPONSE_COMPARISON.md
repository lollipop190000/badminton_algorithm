# 직전 구종 뒤 드물게 관측된 응답의 정책별 비교

## 1. 원인과 개요

같은 수신 상태에서 어떤 정책이 학습 경기에서 드문 응답을 추천하는지 확인하였다. 기존 벨만과 CQL, 수신 구획만 반영한 약·중·강, 직전 상대 구종까지 반영한 약·중·강을 비교하였다. 학습 62경기의 네 번째 이후 수신 타구 30,879건에서 상대 직전 구종별로 실제 응답을 셌다. 같은 직전 구종에 대한 응답 중 빈도가 0.1% 이하인 조합을 희귀로 정의하였다. 8×8 조합 중 11개가 기준에 해당하며, 학습 자료에서 한 번도 나오지 않은 조합은 하이클리어 뒤 언더클리어(0/3,294)였다. 스매시 뒤 스매시는 3/3,819, 드롭 뒤 하이클리어는 2/3,582, 헤어핀 뒤 하이클리어는 1/6,392였다. 이 기준은 기록의 빈도를 나타낸다. 물리적 가능성의 판정에는 타점과 셔틀 궤적을 포함한 별도 자료가 필요하다.

## 2. 과정

시험 15경기의 양측 p50 예산에서 각 비용 모형 안의 모든 정책에 동일한 수신 상태를 주었다(M0 3,631타, M3 3,615타). CQL은 논문의 53차원 정책 다섯 학습 시드(42–46)를 그대로 사용했으며, 직전 구종은 평가의 분류에 사용했다. 직전 상대 구종이 같은 타구를 분모로 삼고 CQL의 비율은 시드마다 산출한 뒤 같은 비중으로 평균했다. 모의 평가의 첫 추천은 같은 32조건과 개별 시작 상태 64만 건에서 비교했다. 전체 모의 타구의 분모는 각 정책이 전개한 랠리에서 해당 구종을 받은 자기 차례다.

[학습 64개 조합과 희귀 기준](results/runs/20261209-cql-response-comparison-v1/train_response_pairs.csv) · [수신 구획별 학습 빈도](results/runs/20261209-cql-response-comparison-v1/train_response_zones.csv) · [감점의 근거와 정확한 값](RESPONSE_PENALTY_METHOD.md)

## 3. 결과

시험 경기에서 맞스매시 추천률은 CQL의 M0 81.34%, M3 78.47%, 기존 벨만의 M0 8.35%, M3 8.05%였다. 직전 구종을 반영한 정책의 약·중·강 추천은 M0 9, 1, 0건(479타구), M3 7, 2, 0건(472타구)이었으며 실제 기록은 양쪽 모두 0건이었다. 하이클리어 뒤 헤어핀은 실제 시험에서 양쪽 모두 0%였고 기존 벨만은 M0 25.74%, M3 23.05%를 추천했다. 직전 구종 강 보정은 두 모형에서 각각 0.37%였다.

시험 경기의 CQL 맞스매시 추천은 다섯 시드 합산 M0 1,948/2,395, M3 1,852/2,360이었다. 분자의 다섯 시드 예측은 동일한 시험 타구를 반복 평가한 결과다.

| 평가 | 비용 | 실제 | CQL | 기존 벨만 | 구획 약 / 중 / 강 | 직전 약 / 중 / 강 |
|---|---|---:|---:|---:|---:|---:|
| 시험 경기 p50/p50의 동일 수신 타구 | M0 | 0/479 | 81.34% | 8.35% | 9.60% / 14.20% / 11.27% | 1.88% / 0.21% / 0% |
| 시험 경기 p50/p50의 동일 수신 타구 | M3 | 0/472 | 78.47% | 8.05% | 9.75% / 12.92% / 11.44% | 1.48% / 0.42% / 0% |
| 모의 랠리의 같은 네 번째 타구 | M0 | — | 73.46% | 37.73% | 44.00% / 48.03% / 43.98% | 23.55% / 3.78% / 0.32% |
| 모의 랠리의 같은 네 번째 타구 | M3 | — | 72.44% | 39.78% | 46.56% / 51.70% / 47.30% | 23.80% / 2.97% / 0.26% |
| 모의 랠리에서 정책을 적용한 모든 수신 타구 | M0 | — | 76.41% | 43.42% | 51.31% / 55.86% / 51.54% | 36.35% / 5.36% / 0.73% |
| 모의 랠리에서 정책을 적용한 모든 수신 타구 | M3 | — | 73.86% | 43.70% | 52.14% / 57.42% / 52.78% | 35.33% / 4.04% / 0.71% |

아래 표는 직전 구종별로 정한 희귀 조합 11개 중 하나를 추천한 수를 해당 평가의 전체 수신 차례 수로 나눈 값이다.

| 평가 | 비용 | 실제 | CQL | 기존 벨만 | 구획 약 | 구획 중 | 구획 강 | 직전 약 | 직전 중 | 직전 강 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 시험 경기 p50/p50의 동일 수신 타구 | M0 | 0.06% | 11.08% | 6.91% | 5.76% | 4.74% | 2.45% | 1.02% | 0.47% | 0.22% |
| 시험 경기 p50/p50의 동일 수신 타구 | M3 | 0.06% | 10.56% | 7.03% | 6.33% | 4.95% | 2.68% | 1.00% | 0.50% | 0.19% |
| 모의 랠리의 같은 네 번째 타구 | M0 | — | 8.20% | 7.88% | 7.17% | 6.47% | 5.25% | 3.17% | 0.87% | 0.37% |
| 모의 랠리의 같은 네 번째 타구 | M3 | — | 8.90% | 8.63% | 8.15% | 7.64% | 6.20% | 3.42% | 0.78% | 0.35% |
| 모의 랠리에서 정책을 적용한 모든 수신 타구 | M0 | — | 11.77% | 9.73% | 9.16% | 8.12% | 6.59% | 5.05% | 1.04% | 0.43% |
| 모의 랠리에서 정책을 적용한 모든 수신 타구 | M3 | — | 12.06% | 10.08% | 9.69% | 8.78% | 7.07% | 5.08% | 0.90% | 0.42% |

![시험 경기의 조합별 추천률](results/runs/20261209-cql-response-comparison-v1/test_receipts_examples.png)

시험 15경기에서 중앙 예산(p50/p50)에 적격인 동일 수신 상태(M0 3,631타, M3 3,615타)에서의 구종별 추천률. 막대마다 해당 직전 구종을 받은 타구 수가 분모다. CQL 값은 시드 42–46의 평균이다. 채운 막대는 M0, 테두리만 표시한 막대는 M3다. 점은 0%다. 패널마다 비율 축의 범위가 다르다.

[논문용 PDF](results/runs/20261209-cql-response-comparison-v1/test_receipts_examples.pdf) · [시험 타구의 희귀 11개 조합 PDF](results/runs/20261209-cql-response-comparison-v1/test_receipts_all_rare.pdf)

![모의 랠리의 첫 추천](results/runs/20261209-cql-response-comparison-v1/simulation_fourth_examples.png)

환경 C의 네 번째 타구에서 직전 구종별 추천률. 비용 모형마다 공통 32조건, 조건당 2만 개 시작 상태를 사용하였다. 같은 직전 구종에 해당하는 시작 상태 수가 분모다. CQL은 5개 고정 정책의 평균이다. 채운 막대는 M0, 테두리 막대는 M3이며 점은 0%다.

[네 번째 타구 PDF](results/runs/20261209-cql-response-comparison-v1/simulation_fourth_examples.pdf) · [네 번째 타구의 희귀 11개 조합 PDF](results/runs/20261209-cql-response-comparison-v1/simulation_fourth_all_rare.pdf) · [모의 전체 타구 PDF](results/runs/20261209-cql-response-comparison-v1/simulation_all_all_rare.pdf)

[64개 조합의 통합 표](results/runs/20261209-cql-response-comparison-v1/response_comparison.csv) · [시험 타구별 실제·추천값](results/runs/20261209-cql-response-comparison-v1/cql_observed_predictions.parquet) · [모의 시드별 응답 빈도](results/runs/20261209-cql-response-comparison-v1/rare_sim_seed_pairs.csv)

## 논문 반영 문안

> 시험 경기에서 맞스매시 추천률은 CQL의 M0 81.34%, M3 78.47%, 기존 벨만의 M0 8.35%, M3 8.05%였다. 직전 구종을 반영한 정책의 약·중·강 추천은 M0 9, 1, 0건(479타구), M3 7, 2, 0건(472타구)이었으며 실제 기록은 양쪽 모두 0건이었다. 하이클리어 뒤 헤어핀은 실제 시험에서 양쪽 모두 0%였고 기존 벨만은 M0 25.74%, M3 23.05%를 추천했다. 직전 구종 강 보정은 두 모형에서 각각 0.37%였다. 전체 조합에 대해서는 학습 자료의 희귀 기준을 적용한 11개를 본문 그림으로 함께 제시하고, 나머지 조합의 빈도와 분모는 부록에 수록하였다.

§7.12에 수신 상태가 같은 시험 경기 그림을 둔다. 모의 랠리 첫 추천은 표 15·16과 같은 시작 조건에서 정책 선택을 설명하는 보조 그림으로 연결한다. 네 번째 이후 전체 모의 타구 결과는 종료된 랠리 길이와 경로의 차이도 반영하므로 별도 부록에 제시한다.

## 재현과 검증

PR의 체크아웃에서 다음을 실행한다. 이전 M0와 M0·M3 강도 비교의 모의 자료를 [원자료 복원 안내](RESPONSE_STRENGTHS.md)에 따라 먼저 복원한다. 아래에서 `.runtime/strengths-public-check/{raw,prior-raw}`는 그 안내대로 복원한 디렉터리다. CQL은 저장소의 두 비용 모형별 체크포인트 5개씩을 사용한다. 이번 시험 타구의 CQL 추론은 CPU로 수행하고 모의 랠리 추적은 당시와 같은 CUDA 환경에서 수행했다. 모의 재생은 저장된 첫 행동·예산 소진 또는 타구 종료 원인·보상과 모든 시행을 대조한다.

```powershell
python run.py prepare
$repo = (Resolve-Path '.').Path
$runtime = (Resolve-Path '.runtime').Path
$topic = Join-Path $repo '14_stamina_policy_integration/results/runs'
$prior = Join-Path $topic '20261209-m0-incoming-v1'
$strength = Join-Path $topic '20261209-response-strengths-v1'
$priorRaw = Join-Path $runtime 'strengths-public-check/prior-raw'
$strengthRaw = Join-Path $runtime 'strengths-public-check/raw'
$result = Join-Path $runtime 'recount-rare-responses'
$raw = Join-Path $runtime 'replay-rare-cql'
python run.py exec -m src.rare_response_training --repo $repo --output $result
python run.py exec -m src.strength_cql_observed --repo $repo --output $result
python run.py exec -m src.strength_cql_input_audit --repo $repo --run $result
foreach ($model in 'M0_v2','M3_v2') {
    python run.py exec -m src.rare_simulation --runtime $runtime --results $result --raw $raw --model $model --device cuda
}
python run.py exec -m src.rare_sim_tables --results $result --raw $raw --strength-results $strength --strength-raw $strengthRaw --prior-results $prior --prior-raw $priorRaw --out $result
python run.py exec -m src.rare_response_summary $result
```

시험 타구의 CQL 추천은 원 가중치로 별도 구현한 순전파와 36,230건 모두 일치했다. 모의 CQL 640만 시행에서는 첫 구종·코스, 보상과 종료 원인이 보관본과 일치했다. CQL 모의 타구 원자료는 명령으로 생성한다. 보관된 체크포인트와 시작 표본의 해시 및 생성한 타구 파일 320개의 SHA-256·행 수는 아래 검증표에 있다. [시험 타구 독립 검산](results/runs/20261209-cql-response-comparison-v1/cql_observed_independent_audit.json) · [시드와 조건별 모의 재생 검산](results/runs/20261209-cql-response-comparison-v1/rare_sim_cql_reproduction.csv) · [실행 기록](results/runs/20261209-cql-response-comparison-v1/RUN.json)
