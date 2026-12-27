# 배드민턴 전술·이동부하 연구

팀 공동 작업은 [기여 규칙](CONTRIBUTING.md)을 먼저 확인하세요. 개인 브랜치에서 PR을 만들고, 다른 팀원 1명 승인과 자동 검사 통과 후 Squash merge합니다. [연구 보고서 양식](docs/templates/REPORT.md) · [실험 기록 양식](docs/templates/RUN.json) · [Issue 만들기](https://github.com/lollipop190000/badminton_algorithm/issues/new/choose)

연구 요청을 관련 주제별로 묶었다. 각 폴더는 `code/`, `results/`, 원인·과정·결과를 설명하는 `REPORT.md`로 구성된다. 현재 기준은 **16구획, CQL v2, 프레임 감사 이후 OPE/누적에너지, BFMD 재구현**이다.

| 폴더 | 원인·과정·결과 |
|---|---|
| 01_data_16zone | [ShuttleSet 통합·데이터 감사·16구획](01_data_16zone/REPORT.md) |
| 02_gru_probability | [GRU 랠리 승리확률 기준모형](02_gru_probability/REPORT.md) |
| 03_cql_v2_policy | [CQL v2: 문맥과 support를 고려한 전술 추천](03_cql_v2_policy/REPORT.md) · [악셀센 상대 추천 전개](03_cql_v2_policy/REPORT.md#악셀센-상대-모형에서의-추천-랠리-전개) · [일반·악셀센 상대 모의랠리 분석](03_cql_v2_policy/results/runs/20261208-regular-axelsen-rally-analysis/REPRODUCE.md) |
| 04_markov_parity | [3타구 패턴 Markov Q·C·K·V](04_markov_parity/REPORT.md) |
| 05_energy_budget | [누적 이동에너지·잔여 예산 V·타구와 목표 구획 전략](05_energy_budget/REPORT.md) · [고정 Q 샷별 체력 모형](05_energy_budget/code/FIXED_Q_SHOT_MODEL.md) |
| 06_rally_simulator | [GRU·CQL v2·에너지 전략 히트맵 시뮬레이터](06_rally_simulator/REPORT.md) |
| 07_policy_ope | [실제 정책을 실행하지 않고 평가하는 OPE](07_policy_ope/REPORT.md) |
| 08_bfmd_kinematics | [BFMD 이동시간·접선/법선 가속도·운동학 특징](08_bfmd_kinematics/REPORT.md) |
| 09_cost_transfer_method | [Markov 이동비용 C_ij 전달 추정 방법(BFMD → ShuttleSet 사건별 적용)](09_cost_transfer_method/REPORT.md) |
| 10_transition_energy | [셔틀 상태 복원·전체 전이별 양 선수 C](10_transition_energy/REPORT.md) |
| 11_integrated_transition_energy | [BFMD 거리·운동학 전달 학습과 M0/M3 v2 전체 비용](11_integrated_transition_energy/REPORT.md) |
| 12_integrated_stamina_refit | [통합 타구별 소모량과 고정 Q 승패 재적합](12_integrated_stamina_refit/REPORT.md) |
| 14_stamina_policy_integration | [첫 타구부터의 소모량과 체력 의존 전술 정책](14_stamina_policy_integration/REPORT.md) |
| 15_fatigue_natural_transition | [경기별 시계·자연 종료 확률·피로 식별 감사와 타구 전략](15_fatigue_natural_transition/REPORT.md) |

## 실행

현재 개발환경은 Python 3.12이며 실제 의존성 버전은 requirements 및 각 실행 manifest에 기록했다. 아래는 저장소 루트에서 실행한다. 기존 환경을 사용하면 설치 단계를 생략한다.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r 08_bfmd_kinematics/code/bfmd_zago/requirements_bfmd.txt
.venv\Scripts\python.exe run.py prepare
.venv\Scripts\python.exe run.py test
.venv\Scripts\python.exe run.py simulator
```

Linux/macOS에서는 `.venv/bin/python`을 사용한다. `run.py`는 주제별 원본 코드를 `.runtime/`에 조립하고 저장된 실제 결과를 입력으로 연결한다. 원래 Python import와 모델/데이터 경로를 보존하면서 게시 폴더를 기능별로 나누기 위한 실행 adapter다. `.runtime/`는 Git에 넣지 않는다. 코드 수정은 소유 주제의 `code/`에서 한다. 분석을 다시 실행한 뒤 `python run.py sync-results`로 검토할 산출물을 `results/`에 모은다.

전체학습·bootstrap·BFMD 원자료 다운로드·대용량 예산 격자를 불필요하게 재실행하지 않아도 저장된 결과와 모델을 읽고 테스트/시뮬레이터를 사용할 수 있다. 원자료부터 재생성하는 명령은 각 REPORT의 과정에 있다. 데이터 출처·검증된 Git commit과 다운로드 감사는 01/08에 기록했다.

에너지 전략은 `python run.py energy-strategy --run-id <고유 ID>`로 기존 모델·비용표에서 계산한다. 학습과 BFMD 추출은 재실행하지 않는다. 전체 행동 점수·히트맵·비교 표는 05의 독립 실행 폴더에 보존한다. 대용량 전략 격자는 일반 Git 파일에서 제외하므로 새 clone에서는 이 명령으로 격자를 재생성한 후 시뮬레이터의 **에너지 전략** 탭을 사용한다. 예산과 타구를 바꾸며 16구획 히트맵을 조회하고 BFMD 비용 가정별 추천을 비교할 수 있다. 목표대로 도착한다는 조건부 모형이며 목표 정확도와 실제 경기 효과를 검증한 결과는 아니다.

## 결과 해석

GRU는 관측 history에서의 승리확률 기준모형이다. CQL Q는 승률이 아니고 offline 할인 return이다. OPE의 FQE 개선만으로 실제 정책 승률 개선을 확정할 수 없다. 누적에너지 모형의 선택된 strict 모델은 에너지 비의존 M0이므로 피로 인과효과를 입증하지 않았다. BFMD 표는 지면 위치 대리변수이며 착지 history가 없어 정확한 상태 관측이 아닌 fallback이다. 외부 대사자료 없는 β/η는 미확정이다. 각 REPORT는 실제 관측·통계 추정·가설·수치 검증을 구별한다.

## 앞으로의 GitHub 업로드 규칙

이 구조를 계속 유지한다. 새로운 요청은 관련 주제에 통합하거나 다음 번호의 새 폴더를 만든다. 각 폴더의 원인·과정·결과와 실제 표·실행 방법을 갱신하고, 대체된 버전은 현행 게시 대상에서 제외한다. 구체적인 작업 규칙은 [AGENTS.md](AGENTS.md), 이번 포함·제외 내역은 [PUBLICATION_MANIFEST.json](PUBLICATION_MANIFEST.json)에 있다. 큰 CSV와 같은 내용을 보존하는 완전 Parquet는 남겼으며 전체 결과 대신 작은 표본만 저장한 것으로 설명하지 않는다.

<!-- energy-strategy-index -->
에너지 전략 확장은 [05 연구 보고서](05_energy_budget/REPORT.md)와 [06 히트맵 시뮬레이터](06_rally_simulator/REPORT.md)에 통합했다. `python run.py energy-strategy --run-id <고유 ID>`로 기존 모델·비용표에서 큰 격자를 재생성한 후 에너지 전략 탭을 사용한다.

전체 전이 비용 재현: `python run.py transition-energy --download-missing --run-id <새로운-run-id>`. M0·M3 각 2,097,152행을 제공하며, 셔틀 높이·착지 상태와 타구 대사비용의 추정 한계는 [10번 보고서](10_transition_energy/REPORT.md)에 기록했다.

예산 CQL은 [03 연결 문서](03_cql_v2_policy/code/BUDGET_CQL_HANDOFF.md)를 따른다. `budget-cql-build`, `budget-cql-train`, `budget-cql-evaluate`로 같은 구역·예산 상태에서 실제 경기 기록을 학습한다. 11번 M0_v2와 M3_v2 각각에서 alpha 탐색과 5개 seed 학습을 수행하였다. `budget-cql-compare`는 각 비용의 수학적 전략을 다시 계산하고 같은 상대·시작점·예산·난수로 비교한다. `python run.py sync-results --budget-cql-run <run-id>`는 해당 CQL 실행만 결과 폴더로 모은다. 결과 상태와 수치 검증은 [03 보고서](03_cql_v2_policy/REPORT.md)를 따른다.

통합 비용별 비교는 두 모형 모두 기본 32조건과 민감도 24조건, 정책 8개, 조건당 20,000회를 완료하였다. 기본 조건의 모형 승리 가치에서 우리 전략/CQL 5 seed 평균은 M0_v2 69.5534%/58.8707%, M3_v2 69.8279%/59.3493%였다. 격자 및 정확 비용 Monte Carlo 검사를 통과했으며, 같은 추정 환경 안의 비교다. [전체 요약과 그림](03_cql_v2_policy/results/runs/20261105-integrated-policy-comparison-codex/RUN.json), 비용·소진·불확실성과 재현 명령은 03 보고서에 보존하였다.

거리 전달을 실제 학습한 통합 비용은 `python run.py integrated-energy --run-id <새로운-run-id>`로 재현한다. 저장된 01/08/10 입력을 재사용하며, 별도 11번 폴더의 M0·M3 v2 비용표가 각각 2,097,152행이다. 미관측 경기 거리 MAE/RMSE 0.266/0.409m, 고정 beta의 M3 전달, 원 비용 대비 분포·순위 및 추정 한계는 [11번 보고서](11_integrated_transition_energy/REPORT.md)를 참조한다. 기존 01~10 비용·정책·모델은 보존한다.

[장기–단기 체력 모형과 직전 구종을 반영한 재평가](14_stamina_policy_integration/results/runs/20261225-long-short-policy/report.pdf)에서는 기존 32조건을 다시 계산하고, CQL과 행동 모방을 학습해 시험 15경기로 따로 추정한 환경에서 비교했다. [재현 절차](14_stamina_policy_integration/code/long_short/README.md)

[다음 타구 간격과 단기 소진 판정](14_stamina_policy_integration/results/runs/20261225-interval-short/study.md)에서는 구종과 목표 구획으로 시간 분포를 예측해 M0의 Bellman과 학습 정책을 다시 비교했다. [재현 절차](14_stamina_policy_integration/code/interval/README.md)와 [원고 절별 대조표](14_stamina_policy_integration/results/runs/20261225-interval-short/manuscript.md)를 함께 제공한다.

첫 세 타구의 소모량을 차감한 뒤 네 번째 타구부터 정책을 적용하는 실험은 [14번 보고서](14_stamina_policy_integration/REPORT.md)에 있다. M0_v2와 M3_v2 모두 기본 32조건과 20,000회 시행을 사용했다. 보고서에서 고정 Q 종료확률, 예산 제한, 동결 정책과 재최적화 정책의 차이 및 수치 검증을 확인할 수 있다.

주제 14의 [M0 수신 상황 보정 결과](14_stamina_policy_integration/REPORT.md#m0에서-직전-상대-구종을-반영한-벨만-추천)와 [원자료·재현 안내](14_stamina_policy_integration/INCOMING_M0_REPRODUCTION.md)에서 32조건 모의 랠리와 시험 타구 비교를 확인할 수 있다.

[M0·M3의 세 감점 강도에 따른 추천과 전략 비교](14_stamina_policy_integration/REPORT.md#m0m3에서-직전-구종-보정-강도에-따른-전략-변화)는 구종 적중률과 모의 승패 보상, 예산 소진, 타구로 끝난 랠리의 승률을 함께 보고한다. [14개 구성의 원자료와 재현 방법](14_stamina_policy_integration/RESPONSE_STRENGTHS.md) · [Z8에서 수신 구종과 스매시 응답 감점 그림](14_stamina_policy_integration/results/figures/z8_response_penalty/z8_response_penalty.pdf)

[PR #41 상대와 p50/p50 M0·M3 벨만·CQL 모의랠리 결과 및 원자료](14_stamina_policy_integration/results/runs/20261209-pr41-p50-paired-rallies/REPRODUCE.md) · [중앙값 예산에서 모의 랠리의 보상과 종료 원인 그림](14_stamina_policy_integration/results/figures/paired_policy_outcomes/paired_policy_outcomes.pdf)

### 악셀센의 리턴에 따른 타구 선택

[14번 실험 코드](14_stamina_policy_integration/code/axelsen_interval/README.md) · [여섯 전개도](14_stamina_policy_integration/results/runs/20261226-axelsen-interval/six_paths.pdf) · [시험 경기 중복과 모의 보상](14_stamina_policy_integration/results/runs/20261226-axelsen-interval/REPORT.md)
