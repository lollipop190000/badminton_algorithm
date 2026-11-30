# 제출용 그림과 사진

그림은 같은 줄의 PNG로 확인할 수 있고, PDF는 벡터 출력을 포함한다. 그림에서 M0와 M3는 각각 M0_v2와 M3_v2 통합 비용 모형이다. 비용은 이동·타격 대리량이며, 모형 승리 가치는 지정한 종료 및 예산 판정에 따른 평균이다.

## 본문

| 그림 | 캡션과 위치 | 파일 |
|---|---|---|
| Singles half-court zones | 자료와 상태 정의. 단식 반코트에 가로·세로 1:2:2:1로 나눈 16개 목표 구획. 기준선 쪽부터 Z1–Z16을 부여한다. | [PNG](results/runs/20261130-paper-figures-codex/court_zones.png) · [PDF](results/runs/20261130-paper-figures-codex/court_zones.pdf) |
| Rally outcomes | 핵심 정책 비교. 같은 입력 범위에서 시작한 C 환경의 정책별 종료 원인 구성. 동등 가중 32조건, 조건당 20,000회이고 CQL은 5개 시드를 평균했다. | [PNG](results/runs/20261130-paper-figures-codex/rally_outcomes.png) · [PDF](results/runs/20261130-paper-figures-codex/rally_outcomes.pdf) |
| Policy gap after match resampling | 모형 재추정 결과. P25·P50에서 각 점은 62경기를 한 번 재표집한 환경의 Bellman–CQL 격차다. 가로선은 100회 결과의 2.5–97.5 백분위수이며, 큰 점은 중앙값이다. | [PNG](results/runs/20261130-paper-figures-codex/match_resampling.png) · [PDF](results/runs/20261130-paper-figures-codex/match_resampling.pdf) |
| Scoring and rally cost | 후속 전술 결과. 자연 종료로 득점할 모형 확률과 첫 타구부터의 평균 소비량. 각 비용 모형에서 가중치 14개로 계산한 결정론적 비지배 정책을 표시했다. 선은 점의 순서를 나타낸다. | [PNG](results/runs/20261130-paper-figures-codex/scoring_and_cost.png) · [PDF](results/runs/20261130-paper-figures-codex/scoring_and_cost.pdf) |
| Fourth-shot options | 대표 전술 예시. M0에서 실제 도입부 세 타구의 선수별 누적 비용과 네 번째 타구의 후보 가치를 표시했다. 오른쪽은 동일 시작 상태에서 새 Bellman으로 평가한 모형 값이다. | [PNG](results/runs/20261130-paper-figures-codex/rally_example.png) · [PDF](results/runs/20261130-paper-figures-codex/rally_example.pdf) |

## 학술 부록

| 그림 | 캡션 | 파일 |
|---|---|---|
| Head-to-head policy comparison | 지원 제한 경험, Bellman, CQL을 상대편에 배치한 모형 승리 가치. 행 정책이 적용되는 선수가 네 번째 타구부터 선행한다. P25·P50과 A/B 차례를 평균했으며 조건·시드 조합당 4,096회 시행했다. | [PNG](results/runs/20261130-paper-figures-codex/policy_matchups.png) · [PDF](results/runs/20261130-paper-figures-codex/policy_matchups.pdf) |
| Forecast calibration | 시험 분할의 랠리 종료 6,967건 및 종료 조건부 타구자 득점 816건. 범위 [0,1]을 10구간으로 나누고 그래프에는 관측이 10건 이상인 구간을 표시했다. Brier 점수와 로그 손실은 전체 대상 건수로 계산했다. | [PNG](results/runs/20261130-paper-figures-codex/forecast_calibration.png) · [PDF](results/runs/20261130-paper-figures-codex/forecast_calibration.pdf) |
| Target accuracy | 완전 도달 대비 모형 승리 가치의 변화. 목표 도달률 100·90·80%와 상하좌우 인접 구획을 가정했고, 두 동등 예산과 첫 타구 차례를 동일 가중으로 평균했다. | [PNG](results/runs/20261130-paper-figures-codex/placement_sensitivity.png) · [PDF](results/runs/20261130-paper-figures-codex/placement_sensitivity.pdf) |

## 영상 사진 자료

[기존 코트·선수 위치 검토 패널](../08_bfmd_kinematics/results/bfmd_zago/calibration/hit_alignment_overlay.png)은 BFMD 주석과 실제 경기 영상 프레임을 대조한 자료다. 보고서에 사용할 때는 전체 코트가 보이는 패널에서 코트 모서리, 선수 검출 범위, bbox 하단 중심으로 정의한 위치를 설명할 수 있다. 자료 출처는 [BFMD](https://github.com/Ning-D/BFMD)와 [원 경기 영상](https://www.youtube.com/watch?v=PSEgVtdtLJ0)이다. 사진 재수록은 원 영상 사용 조건을 확인한 뒤 결정한다.

## 재생성

```powershell
python run.py exec -m src.research_paper_figures --run-id FIGURES_RUN --validation 20261130-confirmed-validation-codex --bootstrap 20261130-cluster-refits-codex --tactics 20261130-tactics-comparison-codex
```

[그림 실행 기록](results/runs/20261130-paper-figures-codex/RUN.json)에 입력 표와 출력 그림의 SHA256가 있다. 영어 축 이름, 공통 색상, 패널 문자, PDF·PNG 출력은 [AgentFigureGallery의 논문용 예시](https://github.com/Dsadd4/AgentFigureGallery/tree/main/examples/plot_type_examples)를 참고했다.
