# M0 타구별·랠리별 원자료

각 ZIP에는 한 정책의 32개 조건이 들어 있다. 조건별로 `hits.parquet`가 모의 타구를, `rallies.parquet`가 20,000개 랠리의 시작 이력과 종료 결과를 보존한다. 정책 이름은 기존 벨만 `baseline`, 수신 구획 보정 `zone`, 수신 구획·직전 구종 보정 `incoming`이다. ZIP 옆의 정책별 JSON에는 ZIP의 SHA-256 및 크기와 내부 파일별 SHA-256, 크기, 행 수가 있다.

## 표를 연결하는 방법

`policy, condition, trial`이 모의 랠리 한 건을 식별한다. 같은 `condition, trial`은 세 정책에서 동일한 시작 표본과 타구 순서별 공통 난수를 사용한다. `match_id, set_id, rally_id`는 시작 표본을 가져온 실제 랠리를 식별하며, 복원 추출에 따라 여러 시행에 반복될 수 있다. `sampling_seed`는 시작 표본, `path_seed`는 모의 진행에 사용했다.

| 표 | 열 | 단위 또는 의미 |
|---|---|---|
| hits | stroke_no, hitter, controlled | 4부터 세는 실제·모의 합산 타구 순서, A/B 타구자, 추천 정책이 행동을 선택한 차례 |
| hits | previous_shot, receiving_zone, selected_shot, target_zone | 직전 타구의 구종, 수신 구획(1~16), 이번 구종, 선택한 목표 구획(1~16) |
| hits | state_i | 최근 도착 구획 3개를 0~4095의 정수로 부호화한 이력 |
| hits | remaining_A_before, remaining_B_before, remaining_A_after, remaining_B_after | 각 선수의 타구 직전과 직후 잔여 예산(J/kg). 소진 뒤 부호를 보존한다. |
| hits | cost_A, cost_B, penalty | 이번 타구에 차감한 모형 비용(J/kg)과 행동 선택에 사용한 빈도 감점(보상 단위) |
| rallies | qa, qb, total_A, total_B, opening_A, opening_B | 양측 총예산의 분위수와 J/kg 값, 실제 첫 세 타구에서 사용한 예산(J/kg) |
| rallies | focal, opening_state, opening_incoming | 넷째 타구자, 시작 구획 이력과 셋째 타구의 구종 |
| rallies | simulated_strokes, reason, remaining_A, remaining_B | 넷째 타구부터 종료까지의 타구 수, 종료 원인, 최종 잔여 예산(J/kg) |
| rallies | payoff, penalty_total, payoff_minus_penalty | 넷째 타구자 관점에서 승리 1·패배 0·동시 소진 0.5, 누적 감점, 수치해 검증에 사용한 감점 차감 보상 |

타구 표의 첫 행은 실제 셋째 타구를 받은 상황에서 시작한다. 이후 `previous_shot`은 같은 모의 랠리의 바로 전 타구에서 정해진다. 자연 종료한 타구에서도 `target_zone`은 선택한 목표를 기록한다. 종료 원인은 A 자연 승리 `natural_win_A`, A 자연 패배 `natural_loss_A`, A만 소진 `exhaust_A`, B만 소진 `exhaust_B`, 동시 소진 `exhaust_both`이다. 타구 표에서 다음 타구가 이어지면 `reason`에 `continue`를 기록한다.

## 상대 스매시 뒤 맞스매시 추천률 다시 계산하기

복원한 폴더에서 다음 코드를 실행한다. 각 분모는 해당 정책이 모의 랠리 중 상대 스매시를 받은 뒤 행동을 선택한 횟수다. 정책에 따라 이후 랠리 경로가 달라지므로 분모도 달라질 수 있다.

```python
from pathlib import Path
import pandas as pd

raw = Path("restored")
for policy in ("baseline", "zone", "incoming"):
    counter, received = 0, 0
    for path in sorted((raw / policy).glob("condition_*/hits.parquet")):
        hits = pd.read_parquet(path, columns=["controlled", "previous_shot", "selected_shot"])
        responses = hits.loc[hits.controlled & hits.previous_shot.eq("smash")]
        counter += int(responses.selected_shot.eq("smash").sum())
        received += len(responses)
    print(policy, counter, received, counter / received if received else None)
```
