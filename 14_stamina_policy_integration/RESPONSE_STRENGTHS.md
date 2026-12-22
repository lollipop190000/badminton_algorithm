# M0·M3 감점 강도 비교 재현

실행 ID는 `20261209-response-strengths-v1`이다. 비용 모형마다 기존 벨만과 여섯 보정 정책을 평가했다. 두 모형에 M0 검증 14경기에서 얻은 감점 강도 0.027387867808205305의 0.5배, 1배, 2배를 공통으로 적용했다. 학습 62경기의 수신 타구 38,603건에서 구한 빈도를 유지했다. 각 강도에서 수신 구획으로만 보정한 정책과, 수신 구획·직전 상대 구종으로 보정한 정책을 별도로 풀었다. [비교 조건](results/runs/20261209-response-strengths-v1/protocol.json)

## 공개 원자료로 다시 집계하기

아래 PowerShell 명령은 이 PR 또는 원자료 Release의 태그를 체크아웃한 저장소 루트에서 실행한다. Python 연구 의존성은 루트의 requirements.txt를 따른다. Parquet 검증에는 PyArrow가 필요하다. `run.py exec`의 작업 디렉터리는 `.runtime`이다. 정책별로 같은 시작 상태·난수에서 32조건을 각각 20,000번 관측한 전체 자료가 14개 ZIP에 들어 있다. 기존 M0와 M0 중간 강도 두 정책은 이전 Release의 ZIP을 그대로 참조한다.

```powershell
python run.py prepare
$run = (Resolve-Path '14_stamina_policy_integration/results/runs/20261209-response-strengths-v1').Path
$prior = (Resolve-Path '14_stamina_policy_integration/results/runs/20261209-m0-incoming-v1').Path
$work = Join-Path (Resolve-Path '.runtime').Path 'strengths-public-check'
$assets = Join-Path $work 'zips'
$raw = Join-Path $work 'raw'
$priorRaw = Join-Path $work 'prior-raw'
$recount = Join-Path $work 'recount'
gh release download m0-incoming-raw-20261209 --repo lollipop190000/badminton_algorithm --pattern '*.zip' --dir $assets
gh release download response-strengths-20261209 --repo lollipop190000/badminton_algorithm --pattern '*.zip' --dir $assets
python run.py exec -m src.strength_rollout_assets restore --results $run --raw $raw --prior-results $prior --prior-raw $priorRaw --assets $assets
python run.py exec -m src.strength_rollout_summary --results $run --raw $raw --prior-results $prior --prior-raw $priorRaw --out $recount
Get-ChildItem $recount -Filter '*.csv' | ForEach-Object {
    $published = Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $run $_.Name)
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash -ne $published.Hash) {
        throw "Recount differs from published CSV: $($_.Name)"
    }
}
```

복원에는 비어 있는 출력 디렉터리를 사용한다. 복원기는 공개 ZIP, 내부 manifest, 각 Parquet의 행 수와 SHA-256을 검사한다. 모의 랠리 하나의 키는 비용 모형, 강도, 정책, 시작 조건과 `trial`이다. 같은 비용 모형·시작 조건·시행 번호로 정책을 짝짓는다. 같은 실제 랠리가 시작 표본에 반복해서 뽑힐 수 있다. `hits.parquet`의 `controlled`는 정책을 적용한 선수의 타구를 표시한다. [14개 ZIP의 다운로드 위치와 SHA-256](results/runs/20261209-response-strengths-v1/release_assets.csv) · [모형·강도·정책별 전체 파일 목록](results/runs/20261209-response-strengths-v1/raw_assets)

## 벨만 격자부터 다시 계산하기

이전 M0 Release의 ZIP 세 개와 준비된 저장소가 필요하다. 아래 명령은 새로운 실행 ID 아래에서 원래 M0·M3 기준 격자를 확인하고, 없으면 준비된 입력으로 수치 재계산하여 보관된 SHA-256과 대조한다. M0 중간 강도와 기존 M0 벨만의 원래 시행은 검증된 보관본과 연결하고, 나머지 11개 구성에서 랠리를 진행한다.

```powershell
python run.py prepare
$assets = Join-Path (Resolve-Path '.runtime').Path 'strengths-prior-zips'
gh release download m0-incoming-raw-20261209 --repo lollipop190000/badminton_algorithm --pattern '*.zip' --dir $assets
$scratch = Join-Path (Resolve-Path '.runtime').Path 'strengths-replication'
python run.py exec -m src.strength_study --run-id my-strengths-replication --work-dir $scratch --prior-assets $assets
```

재현 명령은 한 번에 한 비용 모형·강도·보정 방식의 예산 쌍을 계산한다. 격자마다 세분화, 독립 잔차, 정확 비용 모의실험, 기록 타구에 대한 추천까지 확인한 뒤 임시 격자를 반환한다. 모형별 역사적 예산과 시작 영역을 사용한다. M3의 네 예산 쌍에는 보관본의 예산 경계 처리(`exact-boundary`)를 적용했다. 새 결과는 `14_stamina_policy_integration/results/runs/<run-id>`에, 랠리별 자료와 새 ZIP은 `<work-dir>/<run-id>`에 생성된다. M0의 이전 격자는 [원래 복원 명령](INCOMING_M0_REPRODUCTION.md)으로도 준비할 수 있다.

주제 01은 경기 분할, 03은 비용 배열과 행동 지원, 05는 전이표, 11은 운동 비용, 12는 고정 Q 종료 모형, 14는 소모량 원장·벨만 계산과 역사적 시작 조건을 제공한다. 입력·소스와 결과 파일의 해시는 [RUN.json](results/runs/20261209-response-strengths-v1/RUN.json)에 기록했다.

## 결과 읽기

- [공통 전략 비교표](results/runs/20261209-response-strengths-v1/strategy_comparison.csv)에서 원 논문 표 15의 승패 보상과 표 16의 종료 원인을 확인한다. `natural_win`은 전체 시행 중 타구로 이긴 비율이고 `natural_conditional_win`은 타구로 끝난 시행 중 이긴 비율이다.
- [모의 랠리 쌍체 차이](results/runs/20261209-response-strengths-v1/strength_rollout_paired.csv)는 같은 비용 모형·시작 표본에서의 차이와 몬테카를로 구간을 담는다. [첫 추천 변경](results/runs/20261209-response-strengths-v1/strength_rollout_first_changes.csv)은 각 시행의 첫 구종·목표 구획 선택을 비교한다.
- [실제 경기 적중률·응답률](results/runs/20261209-response-strengths-v1/strength_logged_rates.csv)과 [정책·강도 간 차이](results/runs/20261209-response-strengths-v1/strength_logged_contrasts.csv)는 동일 비용 모형에서 적격 타구를 짝지어 계산했다. [공통 타구에서 M3와 M0의 차이](results/runs/20261209-response-strengths-v1/strength_logged_common_cost.csv)는 양쪽 모두에서 같은 예산 분위수 조건에 적격인 동일 타구에 한정한다.
