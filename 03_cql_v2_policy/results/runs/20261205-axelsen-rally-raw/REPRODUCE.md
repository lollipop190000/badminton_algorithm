# 악셀센 상대 모의 랠리 원자료

M0·M3별 32개 조건에서 우리 벨만 전략과 기존 CQL 시드 42~46을 평가한다. 조건당 각 정책의 랠리는 20,000개다. 복원된 악셀센 상대용 격자를 메모리 매핑으로 읽고, 기존 시드와 시작 상태를 사용한다.

## 파일

- 'data/M0/condition_000/shots.parquet'와 같은 파일에 모의 타구 한 줄씩을 저장한다.
- 같은 폴더의 'rallies.parquet'에는 시작 상태, 최종 승자, 총 타수, 양쪽 누적 비용과 종료 원인을 저장한다.
- 두 파일은 모델 폴더 안에서 'condition', 'policy', 'rally_index'로 연결한다. 타구 순서는 'stroke_no'로 정렬한다.
- 모델별 'RUN.json'에 실행 설정과 조건별 파일 크기·해시·행 수, 이전 랠리 결과와의 대조를 기록한다.

## 주요 열

| 열 | 뜻 |
|---|---|
| actor_is_our | 참이면 평가 정책 쪽, 거짓이면 악셀센 상대 모형 쪽 |
| stroke_no | 시뮬레이션 첫 타구는 전체 랠리의 4번째 타구 |
| shot_type, target_zone | 선택한 샷 종류와 1–16번 구역 |
| state_before, state_after | 최근 세 타구 도착 구역의 상태 코드 |
| budget_a_before, budget_b_before, budget_a_after, budget_b_after | 타구 전후 두 선수의 예산 |
| cost_a, cost_b | 타구에서 차감하는 양쪽 모형 비용 |
| terminal_event | 0은 계속, 1은 타구자 실수, 2는 타구자 위너, 3은 A 소진, 4는 B 소진, 5는 양쪽 소진 |
| initial_parity | 1이면 평가 쪽이 A, 0이면 평가 쪽이 B |
| winner | 평가 쪽 승리(our), 악셀센 모형 승리(axelsen), 양쪽 소진으로 무승부(draw) |

위너나 실수로 자연 종료되는 타구에도 선택된 목표 구역이 기록된다. 자연 종료에서는 그 구역으로 상태를 갱신하지 않는다. 상태 코드 s를 세 구역으로 풀려면 ((s // 256) + 1, ((s // 16) % 16) + 1, (s % 16) + 1)을 사용한다. 순서는 가장 오래된 도착 구역부터다.

[기존 모의 랠리 결과](https://github.com/lollipop190000/badminton_algorithm/pull/30) · [악셀센 격자 원본](https://github.com/lollipop190000/badminton_algorithm/releases/tag/axelsen-bellman-grids-20261204)

## 다운로드와 재현

[GitHub Release](https://github.com/lollipop190000/badminton_algorithm/releases/tag/axelsen-rally-raw-20261205)에서 모델별 ZIP을 내려받아 압축을 푼다. 압축 파일의 크기, SHA-256 및 이전 실행과의 대조는 [보관 파일 목록](archive_manifest.json)에 있다.

`requirements-ci.txt`의 의존성을 설치한 뒤 다음 명령을 실행한다.

```bash
python run.py exec scripts/capture_axelsen_rallies.py --model M0 --grid /path/to/integrated_A.npy --old-results /path/to/paired_episodes --output /path/to/output
```

`--grid`는 [악셀센 벨만 격자 Release](https://github.com/lollipop190000/badminton_algorithm/releases/tag/axelsen-bellman-grids-20261204)에서 복원한 해당 모델의 배열이다. `--old-results`에는 [기존 실험 기록](../20261202-axelsen-opponent-comparison)의 해당 모델 폴더 아래 `paired_episodes`를 지정한다. M3는 모델 인수와 두 입력 경로를 M3용으로 바꾼다.
