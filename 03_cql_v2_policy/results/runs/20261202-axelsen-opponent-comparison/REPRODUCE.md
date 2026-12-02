# 악셀센 상대 실험 재현

기존 저장소의 `requirements-ci.txt` 환경과 `run.py prepare` 경로를 사용한다. 명령의 파일 경로는 저장소 루트에서 만든 절대 경로를 넘긴다. 실행 ID는 기존 결과와 충돌하지 않는 새 이름으로 지정한다.

## 입력

`file_checksums.csv`는 CoachAI-Projects의 고정 커밋에서 ShuttleSet 및 ShuttleSet22의 경기별 CSV, `match.csv`, `homography.csv`, 라이선스를 찾는 데 사용한다. 경기 조합은 `matches.csv`에 있다. 아래의 원자료 ZIP은 재현하는 사용자 환경에만 생성된다.

```bash
repo="$PWD"
run="$repo/03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison"
python 03_cql_v2_policy/code/scripts/download_axelsen_source.py --manifest-directory "$run" --archive "$repo/axelsen-source.zip"
python 03_cql_v2_policy/code/scripts/prepare_axelsen_profile.py \
  --archive "$repo/axelsen-source.zip" --research "$repo" \
  --generic-train "$repo/01_data_16zone/results/splits/train.csv" \
  --output "$repo/axelsen-profile-rebuilt"
```

공개한 `profile.npz`에는 타구 확률 `pi[4096,8]`과 조건부 목표 구역 확률 `target[4096,8,16]`이 있다. `profile_provenance.json`은 원래 첨부 ZIP의 해시, 원자료 처리와 경기별 검증 결과를 담는다. 파일을 다시 묶은 ZIP 자체의 해시는 실행 당시 ZIP과 달라질 수 있다. 재현 시에는 각 원자료 파일의 해시와 추정된 확률 배열을 확인한다.

## 비교 실행

```bash
python run.py budget-cql-compare --run-id 20261104-budget-cql-integrated-M0-codex \
  --training-id 20261104-full-5seeds --comparison-id reproduced-axelsen-M0 \
  --grid-intervals 320 --max-grid-intervals 320 --mean-only-grid \
  --axelsen-profile "$run/profile.npz" --cpu

python run.py budget-cql-compare --run-id 20261104-budget-cql-integrated-M3-codex \
  --training-id 20261104-full-5seeds --comparison-id reproduced-axelsen-M3-fixed400 \
  --grid-intervals 400 --max-grid-intervals 400 --mean-only-grid \
  --axelsen-profile "$run/profile.npz" --recreate-fixed-grid "$run/m3_grid_reference.json" --cpu
```

M3의 원래 정밀화 기준으로 검증하려면 두 번째 명령에서 `--recreate-fixed-grid`와 그 경로를 빼고 실행한다. 고정 400구간 모드는 새 배열과 원래 배열의 해시가 일치할 때만 기존 종료확률·비용으로 Monte Carlo를 평가한다. 각 모형의 `RUN.json`에 실제 실행의 소스·결과 해시와 생략한 대형 격자의 해시·크기를 기록했다. 공개용 JSON에서 실행 환경 경로를 저장소 상대 경로로 정규화했고, 모든 조건의 `paired_episodes`와 CSV는 원래 결과 바이트를 보존했다.

## 확인한 결과

- M0와 M3 각각 32개 조건 × 6개 정책 × 20,000회로 총 768만 회를 평가했다.
- 이전 스매시 특화 평가에서 사용한 128만 개 초기 상태의 배열, 예산과 타구 차례, 정책별 평균과 짝지은 차이를 대조했다.
- M3 정밀화 기준의 실패와 연속 비용 Monte Carlo 32/32 통과를 별도로 기록했다.
