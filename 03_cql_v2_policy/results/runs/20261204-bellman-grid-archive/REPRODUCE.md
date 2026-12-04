# 벨만 격자 내려받기와 재사용

[GitHub Release](https://github.com/lollipop190000/badminton_algorithm/releases/tag/axelsen-bellman-grids-20261204)에 악셀센 상대용 벨만 격자 두 개를 Zstandard 압축 조각으로 보관한다. `archive.json`에서 배열과 압축 조각의 크기·SHA-256, 격자 정밀화 기록을 확인할 수 있다.

```bash
python -m pip install zstandard==0.25.0
python 03_cql_v2_policy/code/scripts/restore_bellman_grids.py \
  --output bellman-grids --cache bellman-downloads
```

특정 격자만 필요하면 `--grid m0-axelsen` 또는 `--grid m3-axelsen`을 지정한다. 이미 다운로드한 조각의 크기와 해시를 확인해 재사용한다. 스크립트는 순서대로 압축을 풀고 합친 배열의 크기와 해시를 검증한 뒤 `bellman-grids/<격자>/grids/integrated_A.npy`로 저장한다. 배열 메타데이터, 격자 검증 기록 및 비교 설정도 함께 복원한다.

기존 시뮬레이터에서 파일을 직접 쓸 때에는 `compare_integrated_cql.py`의 `load_grid`에 확장자 없는 `grids/integrated_A` 경로를 전달한다. `load_grid`는 배열 메타데이터에 맞춰 기존 저장 형식을 선택한다. B 쪽의 가치는 이전 실험과 같이 예산과 차례를 뒤집어 조회한다.

## 재계산 설정

원본 비교와 같은 입력을 사용해 `run.py budget-cql-compare`에 `--grids-only --cpu --bellman-threads 32 --archive-grid-with-refinement-warning`를 붙여 계산한다. 실행 환경에는 `NUMBA_NUM_THREADS=32`를 지정한다. 기존 CQL 체크포인트와 학습 계약은 입력 검증에 사용된다.

| 격자 | 실행 ID 끝부분 | 예산 구간 | 추가 인수 |
|---|---|---:|---|
| M0 악셀센 | `M0-codex` | 320 | `--mean-only-grid --axelsen-profile <profile.npz>` |
| M3 악셀센 | `M3-codex` | 400 | `--mean-only-grid --axelsen-profile <profile.npz>` |

실행 ID의 앞부분은 `20261104-budget-cql-integrated-`이고 학습 ID는 `20261104-full-5seeds`다. `--grid-intervals`와 `--max-grid-intervals`를 표의 구간 수로 맞추고 `--comparison-id`에는 고유 이름을 사용한다. 악셀센 입력 파일은 [이전 비교 기록](../20261202-axelsen-opponent-comparison)에 있다. 정밀화 기준 초과 여부와 이전 배열의 SHA-256 일치 여부는 격자별로 기록한다.
