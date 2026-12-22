# M0 수신 상황 보정 실험 재현

고정 실행 ID는 `20261209-m0-incoming-v1`이다. 입력은 주제 01의 경기 분할, 주제 03의 기존 M0 예산 계약, 주제 05의 학습 전이, 주제 11의 M0 이동·타격 비용, 주제 12의 고정 Q 종료 모형과 주제 14의 검증된 M0 격자다. PR #39의 일반·악셀센 상대 기록은 기존 맞스매시 관찰의 분모를 추적할 때 사용했다.

## 입력과 실행

프로젝트 루트에서 Python과 `requirements.txt`의 연구 의존성, PyArrow를 사용한다. 첫 명령은 번호별 주제 소스와 저장 결과를 `.runtime`에 모은다. 두 번째 명령은 학습된 기존 전이와 비용을 이용해 과거 M0 기준 격자를 계산한다. 각 결과는 저장소에 기록된 SHA-256과 일치해야 사용할 수 있다. 일치하는 격자가 이미 있으면 해당 파일을 확인하고 다음 격자로 넘어간다.

```powershell
python run.py prepare
python run.py exec -m src.incoming_baseline_archive rebuild --repo .. --manifest ../14_stamina_policy_integration/results/runs/20261209-m0-incoming-v1/m0-baseline-rebuild.json --threads 4
python run.py exec -m src.incoming_study --run-id my-m0-response-replication --work-dir ../.runtime/m0-replications
```

고유한 실행 ID를 사용한다. 표와 그림은 `14_stamina_policy_integration/results/runs/<run_id>/`, 타구·랠리별 Parquet는 `.runtime/m0-replications/<run_id>/rollouts/`에 생성된다. 수신 구획은 직전 상대 타구의 도착 구획이다. 4타 이후에는 수비, 드라이브, 드롭, 헤어핀, 하이클리어, 푸시, 스매시, 언더클리어 8종을 구별한다. 행동 인덱스는 이 순서의 0 기반 구종 번호에 16을 곱하고 0 기반 목표 구획 번호를 더한 값이다.

학습 빈도, 검증의 전환 임계값 및 감점 배열은 [calibration](results/runs/20261209-m0-incoming-v1/calibration)에 있다. 원래 보상에 감점을 누적하여 계산한 정책 가치와, 보고에 사용하는 승패 보상은 랠리별 파일에서 함께 확인할 수 있다. `logged_predictions.parquet`에서는 실제 시험·검증 타구를 세 정책의 선택과 연결할 수 있다. `baseline_action`, `zone_action`, `incoming_action`이 세 정책의 구종·목표 구획 선택이다.

## 공개 원자료로 다시 집계

기준 격자를 직접 받아 사용하는 경로도 있다. 작은 부동소수점 차이가 생기는 플랫폼에서 원래 SHA-256을 보존하거나 재계산 시간을 줄일 때 쓴다. Release의 `m0-baseline*` 파일은 총 약 6.63 GB이고, 복원 후 격자 16개는 11.49 GB다. 이미 해당 파일을 갖고 있으면 복원기가 SHA-256부터 확인한다.

```powershell
gh release download m0-incoming-raw-20261209 --repo lollipop190000/badminton_algorithm --pattern "m0-baseline*" --dir .runtime/m0-baseline-download
python 14_stamina_policy_integration/code/src/incoming_baseline_archive.py restore --repo . --assets .runtime/m0-baseline-download
```

[원자료 Release](https://github.com/lollipop190000/badminton_algorithm/releases/tag/m0-incoming-raw-20261209)의 정책별 ZIP 세 개를 같은 폴더에 받는다. 아래 예시는 GitHub CLI가 설치된 PowerShell에서 프로젝트 루트를 기준으로 실행한다. `restore`는 저장소의 카탈로그와 원자료의 해시, 행 수를 확인한다.

```powershell
$run = "14_stamina_policy_integration/results/runs/20261209-m0-incoming-v1"
$assets = ".runtime/m0-download"
$raw = ".runtime/m0-restored"
gh release download m0-incoming-raw-20261209 --repo lollipop190000/badminton_algorithm --pattern "*.zip" --dir $assets
foreach ($policy in "baseline","zone","incoming") {
    python 14_stamina_policy_integration/code/src/incoming_rollout_assets.py restore --results-dir $run --assets-dir $assets --raw-dir $raw --policy $policy
}
python run.py exec -m src.incoming_rollout_summary --results-dir ../14_stamina_policy_integration/results/runs/20261209-m0-incoming-v1 --raw-dir m0-restored --output-dir m0-recount
```

[원자료 열과 결합 키](results/runs/20261209-m0-incoming-v1/raw_assets/README.md), [조건별 수치 검증](results/runs/20261209-m0-incoming-v1/numerical_validation.csv), [실제 타구의 쌍체 차이](results/runs/20261209-m0-incoming-v1/logged_paired_differences.csv), [모의 랠리의 쌍체 차이](results/runs/20261209-m0-incoming-v1/rollout_paired.csv)를 함께 제공한다.

