# #41 상대의 M0·M3 p50/p50 모의랠리

## 결과와 원자료

| 비용 모형 | 벨만 기대 승리값 | 기존 CQL 기대 승리값 | 벨만 − CQL (95% 모의실험 구간) |
|---|---:|---:|---:|
| M0 | 75.08% | 46.89% | +28.20%p (27.70~28.70) |
| M3 | 75.62% | 47.93% | +27.68%p (27.19~28.17) |

기대 승리값은 승리 1점, 패배 0점, 동시 소진 0.5점의 평균이다. 두 모형 모두 양측의 총예산을 해당 비용 모형의 중앙값으로 설정했다. 관측된 첫 세 타구의 비용을 차감한 4구 시작점을 A/B 각각 2만 회 표집했다. 모형별로 벨만 4만 회와 CQL 5개 학습 시드의 20만 회를 동일한 시작 표본과 시행별 난수에 짝지었다. CQL은 기존 53차원 모델을 재학습 없이 사용했다. 구간에는 고정된 모델과 상대 확률표 아래에서의 모의실험 표집 오차가 반영된다.

- [M0 요약](M0_v2/summary.csv) · [조건별](M0_v2/conditions.csv) · [짝지은 차이](M0_v2/paired.json) · [격자 메타데이터](M0_v2/grid.json)
- [M3 요약](M3_v2/summary.csv) · [조건별](M3_v2/conditions.csv) · [짝지은 차이](M3_v2/paired.json) · [격자 메타데이터](M3_v2/grid.json)
- [전체 타구·랠리 Parquet 다운로드](https://github.com/lollipop190000/badminton_algorithm/releases/tag/pr41-p50-rallies-20261209) · [ZIP과 내부 파일 SHA-256](release-assets.json)

ZIP에는 정책 및 조건별 `hits.parquet`와 `rallies.parquet`가 들어 있다. 두 파일은 각 모델 안에서 `policy`, `condition`, `trial`로 연결된다. `hits.parquet`은 타구 순서, 타구자, 직전 구종, 수신 구역, 선택 구종·목표 구역, 타구 전후 잔여예산 및 종료 원인을 담는다. `rallies.parquet`은 시작 상태와 난수 시드, 종료 원인 및 결과를 담는다.

## 재실행

Git 저장소 루트에서 실행한다. 일반 실행 의존성과 Zstandard Python 모듈이 필요하다. #41 확률표는 검증했던 커밋에서 직접 내려받는다.

```powershell
python -m pip install zstandard
$root = Join-Path (Get-Location) 'local-pr41-p50'
New-Item -ItemType Directory -Force $root | Out-Null
$profile = Join-Path $root 'opponent_response.npz'
Invoke-WebRequest 'https://raw.githubusercontent.com/lollipop190000/badminton_algorithm/471de00d9959e5ff691e321ae8378c582a955457/03_cql_v2_policy/results/runs/20261208-two-zone-opponent-response/opponent_response.npz' -OutFile $profile
foreach ($model in 'M0_v2', 'M3_v2') {
    $out = Join-Path $root $model
    python run.py exec -m scripts.solve_high_pr41_p50 --model $model --intervals 70 --profile $profile --out $out --threads 8 --keep-uncompressed
    if ($LASTEXITCODE) { throw 'Bellman calculation failed' }
    python run.py exec -m scripts.compare_pr41_rallies_p50 --model $model --profile $profile --grid (Join-Path $out 'grid-70x70.npy') --out (Join-Path $out 'paired-rallies')
    if ($LASTEXITCODE) { throw 'Rollout failed' }
}
```

두 격자는 35×35로 점검한 뒤 70×70으로 계산했다. 감점 계수는 #40의 강 보정 값을 사용했다. 상대 행동은 #41의 최근 두 도착 구역과 직전 우리 타구에 따른 확률표로 뽑았다. `grid.json`에는 로컬 격자의 크기와 체크섬, 해상도 검증 기록이 있다. 모의랠리 로그에서 상대의 모든 선택을 난수와 확률표로 다시 대조했다.
