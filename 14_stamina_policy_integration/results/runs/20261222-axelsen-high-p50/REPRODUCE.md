# 악셀센 상대 HIGH 보정 벨만과 기존 CQL 비교

로컬 CPU에서 M0·M3 각각 p50/p50, 70×70구간으로 계산했다. 직전 일반 상대 실험 [#42](https://github.com/lollipop190000/badminton_algorithm/pull/42)의 환경 C와 표집 방식을 유지했다. 관측된 첫 3타의 소모량을 차감하고 4타부터 모의실험했다. 모델별 A·B 각 2만 회의 시작 표본과 난수를 벨만과 기존 53차원 CQL 시드 42~46이 공유했다. 총 48만 랠리다.

[기존 악셀센 20경기 모형](https://github.com/lollipop190000/badminton_algorithm/pull/30)은 최근 세 도착 구역에 따라 구종과 목표 구역을 선택한다. [HIGH 감점](https://github.com/lollipop190000/badminton_algorithm/pull/40)은 우리 벨만의 현재 및 미래 선택에만 적용했다. 수신 구역과 직전 상대 구종을 조건으로 가장 흔한 응답과 후보 응답의 평활 확률 비에 자연로그를 취하고 0.05477573561641061을 곱해 차감한다. 악셀센 모형은 직전 구종을 별도 입력으로 받지 않는다. CQL은 재학습하지 않았다.

| 모형 | 벨만 승률 | CQL 평균 승률 | 승률 차이 및 95% 모의실험 구간 | 벨만 기대 승리값 | CQL 기대 승리값 |
|---|---:|---:|---:|---:|---:|
| M0 | 70.105% | 43.9835% | +26.12%p (25.58~26.66) | 73.9575% | 46.3445% |
| M3 | 70.725% | 44.815% | +25.91%p (25.38~26.44) | 74.3175% | 47.467% |

승률은 전체 모의랠리 중 승리 비율이다. 기대 승리값은 동시 소진을 0.5승으로 센다. 두 지표 모두 감점을 빼기 전의 승패로 계산했다. 구간은 고정한 모형과 시드에서 표집에 따른 오차만 반영한다. 실제 악셀센과의 경기 승률이나 HIGH 단독 효과로 해석할 수 없다.

벨만이 스매시를 받아 맞스매시한 횟수는 M0 9/15,452, M3 11/15,317이다. 반대 방향으로 벨만의 스매시를 받은 악셀센 모형은 M0 265/2,954, M3 260/2,746회 맞스매시했다. 응답 기회에는 첫 세 타구에서 모의실험으로 넘어온 경우도 포함된다.

## 검증

- 35×35와 70×70의 감점 반영 가치 차이를 역할별 평균과 상위 빈도 3개 이력의 대표 상태에서 점검했다. M0 최대 0.014119로 통과했다. M3는 A 역할의 10→15→3 구역, 언더클리어 수신 표본에서 0.020159로 기준 0.02를 초과했다. M3 결과는 지정한 70×70 고정 해상도 결과다.
- 두 역할에서 연속 비용 모의실험 평균과 70×70 시작 가치의 차이는 최대 M0 0.001987, M3 0.001753이었다. 감점을 양쪽에 동일하게 반영했다. 최종 격자의 표본 벨만 잔차는 모두 2×10⁻¹⁵ 미만이었다.
- 모든 상대 선택을 악셀센 확률표와 난수로 대조했다. 타구별 감점과 랠리별 합계, 승패·종료 원인, 시작 표본 일치, 격자 압축 전후 해시를 확인했다. 기존 단위 테스트 9개가 통과했다.

## 결과 확인

[요약](summary.csv) · [구종별 응답](responses.csv) · [격자 점검](refinement.csv) · [실행 기록](RUN.json) · [설정](config.json)

| 모형 | 조건별 결과 | 시행별 승패 보상 | 기대 승리값 차이 | 격자 정보 |
|---|---|---|---|---|
| M0 | [CSV](M0_v2/conditions.csv) | [Parquet](M0_v2/paired_payoffs.parquet) | [JSON](M0_v2/paired.json) | [JSON](M0_v2/grid.json) |
| M3 | [CSV](M3_v2/conditions.csv) | [Parquet](M3_v2/paired_payoffs.parquet) | [JSON](M3_v2/paired.json) | [JSON](M3_v2/grid.json) |

시행별 표는 모형마다 4만 행이다. 조건 10은 우리 역할 B, 11은 A다. 한 행은 같은 시작 표본과 난수로 얻은 벨만 1개와 CQL 5개의 승패 보상을 담는다. 각 행에서 CQL 다섯 시드의 평균을 벨만에서 빼고 두 역할의 차이에 같은 가중치를 부여했다. 95% 구간은 역할별 표본분산으로 계산한 평균 차이의 표준오차에 1.96을 곱해 구했다. 구종별 응답표에서 `controlled=True`는 우리 쪽이다.

저장소 루트에서 다음 명령으로 48만 개 보상에서 조건별 승률과 기대 승리값, 두 지표의 짝지은 차이와 구간을 확인할 수 있다. NumPy, pandas, PyArrow가 필요하다.

```powershell
$drivers = '14_stamina_policy_integration/code/experiments/axelsen_high_p50'
$run = '14_stamina_policy_integration/results/runs/20261222-axelsen-high-p50'
python "$drivers/paired_payoffs.py" $run
```

## 모의실험 재현

실험 당시의 [기반 코드](https://github.com/lollipop190000/badminton_algorithm/tree/ccaf78382e10c77ea465a6bef69deaf2dcfea207)와 [실행 스크립트](../../../code/experiments/axelsen_high_p50)를 쓴다. 저장소 의존성과 zstandard가 설치된 Python 3.13 환경에서 실행했다. 자세한 버전과 입력 해시는 [RUN.json](RUN.json)에 있다. 원래 타구·랠리 로그 48개의 크기와 해시는 [local-artifacts.json](local-artifacts.json)에 있다. 대형 격자와 전체 로그는 로컬에 보관한다.

아래 명령은 매번 새 폴더에 작업 트리를 만들고 기존 실행 파일과 동일한 상대경로를 구성한다. 이전 실행의 격자나 중간 로그를 섞지 않는다. 저장소 루트에서 실행한다.

```powershell
$drivers = (Resolve-Path '14_stamina_policy_integration/code/experiments/axelsen_high_p50').Path
$work = Join-Path $env:TEMP ("axh-" + [guid]::NewGuid().ToString('N').Substring(0,8))
$source = Join-Path $work 'm0-high-pr41-source'
$result = Join-Path $work 'axelsen-high'
New-Item -ItemType Directory -Path $result -Force | Out-Null
git worktree add --detach $source ccaf78382e10c77ea465a6bef69deaf2dcfea207
if ($LASTEXITCODE) { throw 'Check that the source revision is available locally' }
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python "$source/run.py" prepare
if ($LASTEXITCODE) { throw 'Runtime preparation failed' }
foreach ($name in 'solve.py','compare.py','verify.py') {
    Copy-Item -LiteralPath (Join-Path $drivers $name) -Destination $result
    python -u (Join-Path $result $name)
    if ($LASTEXITCODE) { throw "Failed at $name" }
}
python "$drivers/paired_payoffs.py" $result --pack-from $result
```

재생성한 폴더의 `RUN.json`은 로컬 감사 기록이다. 이 저장소의 실행 기록은 같은 측정값에 입력과 공개 파일의 출처를 추가한 양식이다. 300×300 격자와의 비교는 수행하지 않았다.
