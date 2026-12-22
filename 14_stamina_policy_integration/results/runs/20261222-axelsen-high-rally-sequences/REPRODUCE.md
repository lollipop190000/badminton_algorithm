# Axelsen 랠리 추천 도판 · 직전 상대 구종 반영

[기존 도판](../../../../03_cql_v2_policy/results/runs/20261202-axelsen-rally-sequences/REPRODUCE.md)의 여섯 시작 구획, 행 순서, 네 열, 코트 좌표, 화살표와 범례를 그대로 사용했다. 첫 추천과 후속 추천은 [새 Axelsen 실험](https://github.com/lollipop190000/badminton_algorithm/blob/fa626f473bcb049e8b84b7d763922d9da7615b0e/14_stamina_policy_integration/results/runs/20261222-axelsen-high-p50/REPRODUCE.md)의 M0 환경 C, p50/p50, 70×70 격자, 강 보정 계수 0.05477573561641061로 계산했다.

같은 구획 이력에서도 세 번째 타구의 구종과 첫 세 타구에 쓴 예산에 따라 추천이 달라질 수 있다. 행마다 새 실험의 학습 자료 기반 A 역할 시작 표본(조건 11)에서 해당 구획 이력을 찾았다. 가장 많이 표집된 세 번째 구종을 선택하고, 그 구종의 표본 중 양측 소모량의 성분별 중앙값에 유클리드 거리가 가장 가까운 실제 시작을 선택했다. 동률이면 모형의 구종 인덱스 또는 보관 표본 순서에서 앞선 항목을 골랐다. 첫 추천에는 관측된 세 번째 구종을, 후속 추천에는 표시된 Axelsen 응답 구종을 전달했다.

Axelsen 모형은 최근 세 도착 구획으로 구종·목표 구획을 예측한다. 그림의 백분율은 첫 추천 이후 우리 다음 차례까지 이어지는 응답들의 조건부 확률이며, 가장 높은 구종·구획 조합을 표시했다. 표본별 직전 구종, 시작 잔여 예산과 모든 연속 응답 후보는 [sequences.json](sequences.json)에 있다. 각 행은 하나의 대표 시작을 나타낸다.

[벡터 PDF](axelsen-rally-sequences-player-movement.pdf) · [320 dpi PNG](axelsen-rally-sequences-player-movement.png) · [실행 기록](RUN.json)

## 재현

저장소 루트에서 실행한다. 기존 Axelsen 실험의 재현 의존성(Python, NumPy, SciPy, pandas, PyArrow, PyTorch, Numba, zstandard)과 Matplotlib을 사용한다. 기존 실험의 기반 코드 커밋을 가져오고, PR #43에 포함된 M0 실행 드라이버와 격자 기록을 사용한다.

```bash
set -e
repo="$PWD"
mkdir -p "$repo/.runtime"
work="$(mktemp -d "$repo/.runtime/axelsen-figure.XXXXXX")"
base=ccaf78382e10c77ea465a6bef69deaf2dcfea207
git fetch origin "$base"
git worktree add --detach "$work/m0-high-pr41-source" "$base"
mkdir -p "$work/axelsen-high" "$work/figure"
run=14_stamina_policy_integration/results/runs/20261222-axelsen-high-p50
drivers=14_stamina_policy_integration/code/experiments/axelsen_high_p50
cp "$drivers/solve.py" "$drivers/extract_axelsen_high_sequences.py" "$work/axelsen-high/"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=8
python "$work/m0-high-pr41-source/run.py" prepare
python "$work/axelsen-high/solve.py" M0_v2
python "$work/axelsen-high/extract_axelsen_high_sequences.py" \
  --original "$repo/03_cql_v2_policy/results/runs/20261202-axelsen-rally-sequences/sequences.json" \
  --grid "$work/axelsen-high/M0_v2/grid-70x70.npy" \
  --published-grid "$repo/$run/M0_v2/grid.json" \
  --output "$work/figure/sequences.json"
python "$repo/03_cql_v2_policy/code/scripts/plot_axelsen_rally_sequences.py" \
  --input "$work/figure/sequences.json" --output "$work/figure"
```

추출기는 재계산한 격자의 양쪽 역할별 시작 가치와 대표 상태 질의 8개를 공개 M0 기록과 절대 허용 오차 10⁻¹²에서 대조한다. 이번 재계산에서는 8개 질의값이 모두 일치했다. 재계산 격자와 공개 격자의 파일 SHA-256은 서로 달랐으며 두 해시를 실행 기록에 남겼다.


## 연속 구종 검산

그림의 18개 전환과 모의실험의 8×8 수신·응답 조합을 실제 기록과 대조했다. 우리 정책의 참조값은 학습 62경기의 네 번째 이후 수신 타구 30,879건이다. Axelsen 모형의 참조값은 프로필을 적합한 20경기의 실제 Axelsen 수신 타구 4,340건이다. 같은 랠리에서 상대가 직전에 친 연속 타구를 연결하며 응답으로 끝난 랠리도 포함한다. 관측된 같은 직전 구종의 응답 중 0.1% 이하인 구종 조합을 희귀로 표시했다. 각 그림 셀은 같은 수신 구획에 한정한 관측 건수도 제공한다. 그림의 응답 확률은 구종·목표 구획과 랠리 계속을 함께 고려하므로 관측 구종 빈도와 집계 범위가 다르다.

모의 비율은 각 모형·정책·응답 주체에서 같은 직전 구종을 받은 횟수를 분모로 한다. 두 역할을 합산하며 CQL은 5개 시드 타구를 합산한다. 상대 모형은 같아도 우리 정책에 따라 Axelsen이 받은 공과 구획의 구성이 달라진다. 아래 실제 경기 비율은 수신 구획을 합산한 관측값이다.

| 푸시 수신 뒤 스매시 | 실제 기록 | M0 모의 | M3 모의 |
|---|---:|---:|---:|
| 우리 HIGH 벨만 | 374/2,006 (18.64%) | 355/5,769 (6.15%) | 395/5,725 (6.90%) |
| 우리 기존 CQL | 374/2,006 (18.64%) | 13,801/18,714 (73.75%) | 12,860/18,143 (70.88%) |
| Axelsen 모형 · HIGH 벨만 상대 | 60/250 (24.00%) | 1,051/2,500 (42.04%) | 914/2,174 (42.04%) |
| Axelsen 모형 · 기존 CQL 상대 | 60/250 (24.00%) | 34,753/112,086 (31.01%) | 32,884/104,466 (31.48%) |

푸시 뒤 스매시는 실제 기록에서도 관측됐다. 빈도 차이는 기존 CQL과 Axelsen 모형 양쪽에서 나타났다. 실제 Axelsen의 하이클리어 수신 343건에서는 헤어핀과 언더클리어가 각각 0건이었다. M0 HIGH 벨만을 상대한 Axelsen 모형은 같은 구종을 받아 각각 595/17,024건(3.50%), 690/17,024건(4.05%)을 선택했다. 우리 쪽의 맞스매시는 학습 기록이 3/3,819건(0.08%)이었고, M0에서 기존 CQL은 66,762/83,983건(79.49%), HIGH 벨만은 9/15,452건(0.06%)이었다.

그림에는 푸시 뒤 스매시가 없다. 그려진 18개 수신·응답은 모두 해당 주체의 실제 기록에 같은 수신 구획의 관측 사례가 있었다. 표의 희귀 여부는 관측 빈도 기준이다.

[그림 18개 전환](figure_response_audit.csv) · [모의 전체 512개 집계](simulation_response_audit.csv) · [48만 랠리 승패 결과](../20261222-axelsen-high-p50/summary.csv)

위 재현 명령으로 그림을 만들거나 게시된 `sequences.json`을 별도 출력 폴더에 복사한 다음 아래 명령을 실행한다. 다운로드 스크립트가 공개 원자료 파일 50개를 각 파일의 해시로 검사한다.

```bash
profile="$repo/03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison"
python "$repo/03_cql_v2_policy/code/scripts/download_axelsen_source.py"   --manifest-directory "$profile" --archive "$work/axelsen-source.zip"
python "$repo/run.py" prepare
PYTHONPATH="$repo/.runtime" python "$repo/$drivers/audit_axelsen_responses.py"   --repo "$repo" --archive "$work/axelsen-source.zip" --output "$work/figure"
```
