# 연구19: BFMD 실제 운동학과 Critical Power

## 1. 원인 / 하는 이유 / 개요

동일 체력방정식과 종료구조에서 운동정보 수준을 바꾸고 모든 파라미터를 다시 피팅하여 연구18 부진의 원인을 검토했다.

12경기·원11,301타구 중 QC 통과10,989타구/1,028랠리. 주 평가7,542타구·822랠리. 완전 이력만은13랠리·6경기·79전체타구·38예측타구다. 결측 보완 전체표본과 완전표본을 각각 독립 재피팅했다.

BFMD에는 원16구획 착지 history가 없어 공통 상태를 직전3개 구종+현재 구종, Q를 다음 구종으로 바꿨다. B는 원 lookup의 공간 평균 사영이며 직접 공간 lookup은 unavailable이다. 원 M3 계수/정규화/스윙을 보존했고 기존 비용 보정의 BFMD 노출을 독립 생리검증으로 취급하지 않는다. 프레임 스윙시간 배분과 원 주석의 온라인 인과성은 실측 사실이 아니다.

## 2. 과정

84주석 해시를 고정하고 단방향 운동학을 재구성했다. 주9모형×4목적×6fold 및 완전표본의 동일432개 목적별 선택을 수행했다. 운동학/공동피팅·대표비용·ablation·합성·profile/Jacobian·MC/경기불확실성을 별도 검증했다. 연결해제 후 원격Actions의6개fold 산출물을 재사용했다.

    python 19_bfmd_fatigue_validation/code/download_raw.py --dest RAW19
    python 19_bfmd_fatigue_validation/code/data.py --raw RAW19 --out results/runs/20261203-bfmd-v1
    python 19_bfmd_fatigue_validation/code/fit.py --fold 0
    # fold 0..5 각각 실행; 완료 후보는 캐시 재사용
    python 19_bfmd_fatigue_validation/code/complete_case.py --fold 0
    # 완전 표본도 fold 0..5
    python 19_bfmd_fatigue_validation/code/recover_summary.py
    python 19_bfmd_fatigue_validation/code/verify.py
    python 19_bfmd_fatigue_validation/code/test_research19.py -v

## 3. 결과

전체 표본 C-L의 NLL은0.379660으로 Natural0.378359보다 높다. 차이+0.001301의 경기 paired95%구간은[-0.001159,0.004552]다. C-L의 작은 CRPS 개선(-0.004077)도 구간[-0.029605,0.024516]이0을 포함한다. D-L은 주요 지표가 개선되지 않았다. C-C/D-C는 일부 성공 전이에0확률을 줘 시험NLL이∞다. B-C의 매우 작은 CRPS 차이는 별도 기록하며 실제 궤적 정보의 이득으로 해석하지 않는다. 완전13랠리의 일부 개선은 표본 선택·작은 경기수와 함께 해석해야 한다.

| model | n_strokes | n_rallies | stroke_nll | joint_nll | stroke_brier | crps | winner_brier |
|---|---|---|---|---|---|---|---|
| B-A | 7542 | 822 | 0.379961 | 1.59016 | 0.183909 | 4.15045 | 0.247013 |
| B-C | 7542 | 822 | 0.378258 | 1.58886 | 0.183562 | 4.13595 | 0.246981 |
| B-L | 7542 | 822 | 0.380974 | 1.59157 | 0.184262 | 4.14076 | 0.248389 |
| C-A | 7542 | 822 | 0.379239 | 1.59038 | 0.184047 | 4.13902 | 0.247116 |
| C-C | 7542 | 822 | ∞ | ∞ | 0.187183 | 4.13631 | 0.246965 |
| C-L | 7542 | 822 | 0.37966 | 1.59026 | 0.184537 | 4.13214 | 0.247676 |
| D-A | 7542 | 822 | 0.380175 | 1.59151 | 0.184248 | 4.14225 | 0.246975 |
| D-C | 7542 | 822 | ∞ | ∞ | 0.18587 | 4.13623 | 0.246966 |
| D-L | 7542 | 822 | 0.380362 | 1.59096 | 0.184408 | 4.14841 | 0.247421 |
| Natural | 7542 | 822 | 0.378359 | 1.58896 | 0.183605 | 4.13622 | 0.246961 |

독립 완전표본:

| model | n_strokes | n_rallies | stroke_nll | joint_nll | stroke_brier | crps | winner_brier |
|---|---|---|---|---|---|---|---|
| B-A | 38 | 13 | ∞ | ∞ | 0.667569 | 1.46049 | 0.260356 |
| B-C | 38 | 13 | ∞ | ∞ | 0.605864 | 1.68025 | 0.266625 |
| B-L | 38 | 13 | 1.09109 | 2.80637 | 0.584774 | 1.71043 | 0.298554 |
| C-A | 38 | 13 | 1.0038 | 2.69383 | 0.545341 | 1.47464 | 0.268028 |
| C-C | 38 | 13 | 1.04574 | 2.76226 | 0.549218 | 1.6417 | 0.271063 |
| C-L | 38 | 13 | 1.15128 | 2.86656 | 0.548285 | 1.62121 | 0.257296 |
| D-A | 38 | 13 | 1.01596 | 2.68682 | 0.556896 | 1.44337 | 0.270603 |
| D-C | 38 | 13 | 1.0466 | 2.76766 | 0.550201 | 1.69013 | 0.282479 |
| D-L | 38 | 13 | 1.06021 | 2.77549 | 0.499948 | 1.54515 | 0.293564 |
| Natural | 38 | 13 | 1.04833 | 2.76361 | 0.550849 | 1.85835 | 0.281979 |

[실제 OOF](results/runs/20261203-bfmd-v1/oof_summary.csv) · [동결 파라미터](results/runs/20261203-bfmd-v1/frozen_parameters.csv) · [경기별 CI/검정](results/runs/20261203-bfmd-v1/paired_statistics.csv) · [MC](results/runs/20261203-bfmd-v1/mc_precision.csv) · [그림16종 PNG/PDF](results/runs/20261203-bfmd-v1/FIGURES.md)

[데이터](DATA_AUDIT.md) · [모형](MODEL_DEFINITION.md) · [비용](COST_RECONSTRUCTION.md) · [피팅](FITTING_RESULTS.md) · [운동학](KINEMATIC_VALIDATION.md) · [식별](IDENTIFIABILITY_REPORT.md) · [한계](DATASET_LIMITATION_REPORT.md) · [12질문](FINAL_ANSWERS.md)

실측 생리 체력·피로 인과효과·실전승률 향상·Bellman 전략을 검증한 결과가 아니다. 제약위반·∞손실·optimizer예산종료를 보존했다. 최종검사/해시는 RUN.json과검증파일을 따른다.

다음 운동 예측에서 기본 자원 추가의 속력 RMSE는 1.930→1.919m/s로 작게 개선됐다. 직전 운동을 통제하면 1.890→1.887, 실제 끝 위치·방향까지 통제하면 1.527→1.525로 약해졌다. 과거 운동 정보의 예측 연관과 실제 피로·능력 측정을 구분한다.

