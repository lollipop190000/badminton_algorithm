# Axelsen 랠리 추천 도판 · 직전 상대 구종 반영

[기존 도판](../../../../03_cql_v2_policy/results/runs/20261202-axelsen-rally-sequences/REPRODUCE.md)의 여섯 시작 구획, 행 순서, 네 열, 코트 좌표, 화살표와 범례를 그대로 사용했다. 첫 추천과 후속 추천은 [새 Axelsen 실험](https://github.com/lollipop190000/badminton_algorithm/blob/fa626f473bcb049e8b84b7d763922d9da7615b0e/14_stamina_policy_integration/results/runs/20261222-axelsen-high-p50/REPRODUCE.md)의 M0 환경 C, p50/p50, 70×70 격자, 강 보정 계수 0.05477573561641061로 계산했다.

같은 구획 이력에서도 세 번째 타구의 구종과 첫 세 타구에 쓴 예산에 따라 추천이 달라질 수 있다. 행마다 새 실험의 학습 자료 기반 A 역할 시작 표본(조건 11)에서 해당 구획 이력을 찾았다. 가장 많이 표집된 세 번째 구종을 선택하고, 그 구종의 표본 중 양측 소모량의 성분별 중앙값에 유클리드 거리가 가장 가까운 실제 시작을 선택했다. 동률이면 모형의 구종 인덱스 또는 보관 표본 순서에서 앞선 항목을 골랐다. 첫 추천에는 관측된 세 번째 구종을, 후속 추천에는 표시된 Axelsen 응답 구종을 전달했다.

Axelsen 모형은 최근 세 도착 구획으로 구종·목표 구획을 예측한다. 그림의 백분율은 첫 추천 이후 우리 다음 차례까지 이어지는 응답들의 조건부 확률이며, 가장 높은 구종·구획 조합을 표시했다. 표본별 직전 구종, 시작 잔여 예산과 모든 연속 응답 후보는 [sequences.json](sequences.json)에 있다. 각 행은 하나의 대표 시작을 나타낸다.

[벡터 PDF](axelsen-rally-sequences-player-movement.pdf) · [320 dpi PNG](axelsen-rally-sequences-player-movement.png) · [실행 기록](RUN.json)

## 재현

저장소 루트에서 실행한다. 기존 Axelsen 실험의 재현 의존성(Python, NumPy, SciPy, pandas, PyArrow, PyTorch, Numba, zstandard)과 Matplotlib을 사용한다. 기존 실험의 기반 코드와 드라이버를 각각 고정한 커밋에서 가져온다.

```bash
set -e
repo="$PWD"
mkdir -p "$repo/.runtime"
work="$(mktemp -d "$repo/.runtime/axelsen-figure.XXXXXX")"
base=ccaf78382e10c77ea465a6bef69deaf2dcfea207
experiment=fa626f473bcb049e8b84b7d763922d9da7615b0e
git fetch origin "$base" "$experiment"
git worktree add --detach "$work/m0-high-pr41-source" "$base"
mkdir -p "$work/axelsen-high" "$work/figure"
run=14_stamina_policy_integration/results/runs/20261222-axelsen-high-p50
git show "$experiment:14_stamina_policy_integration/code/experiments/axelsen_high_p50/solve.py" > "$work/axelsen-high/solve.py"
git show "$experiment:$run/M0_v2/grid.json" > "$work/reference-grid.json"
cp 14_stamina_policy_integration/code/experiments/axelsen_high_p50/extract_axelsen_high_sequences.py "$work/axelsen-high/"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=8
python "$work/m0-high-pr41-source/run.py" prepare
python "$work/axelsen-high/solve.py" M0_v2
python "$work/axelsen-high/extract_axelsen_high_sequences.py" \
  --original "$repo/03_cql_v2_policy/results/runs/20261202-axelsen-rally-sequences/sequences.json" \
  --grid "$work/axelsen-high/M0_v2/grid-70x70.npy" \
  --published-grid "$work/reference-grid.json" \
  --output "$work/figure/sequences.json"
python "$repo/03_cql_v2_policy/code/scripts/plot_axelsen_rally_sequences.py" \
  --input "$work/figure/sequences.json" --output "$work/figure"
```

추출기는 재계산한 격자의 양쪽 역할별 시작 가치와 대표 상태 질의 8개를 공개 M0 기록과 절대 허용 오차 10⁻¹²에서 대조한다. 이번 재계산에서는 8개 질의값이 모두 일치했다. 재계산 격자와 공개 격자의 파일 SHA-256은 서로 달랐으며 두 해시를 실행 기록에 남겼다.
