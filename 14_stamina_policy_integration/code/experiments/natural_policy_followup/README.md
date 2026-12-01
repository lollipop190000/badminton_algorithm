# 자연 종료 구종 전략과 BFMD 외부 검증 재현

프로젝트 루트에서 실행한다. 주제 01의 통합 타구와 주제 11의 기존 M0/M3 비용표를 읽는다. 기존 5초 비교는 주제 14의 `20261201-prior-movement-time-windows`를 읽는다. PyArrow와 scikit-learn 등은 루트의 `requirements-ci.txt`를 사용한다.

정책·비용과 외부 검증은 PR #24의 [고정 커밋](https://github.com/lollipop190000/badminton_algorithm/commit/086b07b39b94c5b2858cecacf5eb7a0495c9f604)에서 `15_fatigue_natural_transition`의 `code/` 및 `results/runs/20261201-natural-v3/`를 참조한다. 해당 주제 폴더를 `.runtime/pr24/` 아래에 두거나 그 경로를 `BADMINTON_PR24_TOPIC` 환경 변수로 지정한다. 모형 커널과 예측 입수에 사용할 수 있는 예는 다음과 같다.

```powershell
git fetch --no-tags origin refs/pull/24/head
New-Item -ItemType Directory -Force .runtime/pr24
git archive --format=tar -o .runtime/pr24/research.tar 086b07b39b94c5b2858cecacf5eb7a0495c9f604 15_fatigue_natural_transition/code 15_fatigue_natural_transition/results/runs/20261201-natural-v3
tar -xf .runtime/pr24/research.tar -C .runtime/pr24
```

BFMD 단계는 `.runtime` 아래의 `raw/BFMD/`와 `outputs/bfmd_zago/`를 참조한다. 기존 작업본이 있는 경우 두 경로를 포함하는 상위 폴더를 `BADMINTON_DATA_ROOT`로 지정할 수 있다. 새 환경에서는 [주제 08](../../../../08_bfmd_kinematics/REPORT.md)의 공개 주석 다운로드와 궤적 추출을 사용한다. 필요한 추출물은 `trajectories/*.parquet`, `transition_index.parquet`, `rally_integrity_audit.csv`다. 다운로드·추출에 필요한 입력과 버전은 원 실행의 source_runs.json에 해시로 남겼다.

```powershell
$exp = "14_stamina_policy_integration/code/experiments/natural_policy_followup"
$runs = "14_stamina_policy_integration/results/runs/20261201-natural-policy-and-bfmd-codex"
python "$exp/followup.py" --run-id policy-reproduction
python "$exp/external.py" --run-id bfmd-reproduction
python "$exp/plot.py" $runs $runs figure-reproduction
python -m pytest -q "$exp/test_followup.py"
```

새 실행은 `.runtime/outputs/natural_policy_followup/runs/` 아래의 고유 폴더에 기록한다. 두 분석은 각각 동결 정책과 비용 회계 재현, BFMD 타격과 득점 감사 및 모든 비교 행의 예측확률을 저장한다. 그림 생성은 공개한 입력 표만으로 실행할 수 있다. [원 실행 계획](PROTOCOL.md) · [외부 평가 계획](EXTERNAL_PROTOCOL.md) · [공개 실행 기록](../../../results/runs/20261201-natural-policy-and-bfmd-codex/RUN.json)
