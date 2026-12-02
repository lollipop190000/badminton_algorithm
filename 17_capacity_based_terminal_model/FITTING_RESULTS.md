# 동결 파라미터와 결과

| E0 | S0 | tau | floor | variant | validation_log_loss |
| --- | --- | --- | --- | --- | --- |
| 11265.97 | 8 | 1 | 0.25 | long_short | 0.5469583 |
| 5632.983 | 192 | 1 | 0.25 | no_recovery | inf |
| 5632.983 | 8 | 1 | 0.25 | recovery | 0.5474302 |
| 5632.983 | 6 | 1 | 0.25 | static | 0.5490499 |


| model | split | n | log_loss | brier | zero_probabilities |
| --- | --- | --- | --- | --- | --- |
| A | test | 7143 | 0.3902353 | 0.1965801 | 0 |
| C_replace_long_short | test | 7143 | 0.655165 | 0.2251329 | 0 |
| C_replace_no_recovery | test | 7143 | 3.823484 | 0.2071563 | 0 |
| C_replace_recovery | test | 7143 | 0.6601749 | 0.2213007 | 0 |
| C_replace_static | test | 7143 | 0.6491131 | 0.2393165 | 0 |
| C_additive | test | 7143 | 0.4313672 | 0.2168859 | 0 |

회복 없는 모형은 S0 탐색 상한192에서 선택됐고 검증 NLL이 inf입니다. 범위 경계와 0확률 문제를 성공으로 처리하지 않습니다. 생리 파라미터 식별이 아니라 대리모형 피팅입니다. long_short near-optimal validation≤best+.001 범위:

| bound | E0 | S0 | tau |
| --- | --- | --- | --- |
| min | 11265.97 | 8 | 1 |
| max | 11265.97 | 8 | 1 |
