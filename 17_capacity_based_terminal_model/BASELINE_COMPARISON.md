# A와 대체 C 비교

| model | split | n | log_loss | brier | zero_probabilities |
| --- | --- | --- | --- | --- | --- |
| A | test | 7143 | 0.3902353 | 0.1965801 | 0 |
| C_replace_long_short | test | 7143 | 0.655165 | 0.2251329 | 0 |
| C_replace_no_recovery | test | 7143 | 3.823484 | 0.2071563 | 0 |
| C_replace_recovery | test | 7143 | 0.6601749 | 0.2213007 | 0 |
| C_replace_static | test | 7143 | 0.6491131 | 0.2393165 | 0 |
| C_additive | test | 7143 | 0.4313672 | 0.2168859 | 0 |

공통 7,143개 역사적 시험 타구입니다. 더 낮은 Log loss/Brier가 좋습니다. 새 C가 A보다 나쁩니다. 확률 차이와 예측 향상은 구별합니다.

| model | split | difference | low95 | high95 |
| --- | --- | --- | --- | --- |
| A | validation | 0 | 0 | 0 |
| C_additive | validation | 0.05033944 | 0.04477226 | 0.0547688 |
| C_replace_long_short | validation | 0.1881227 | 0.1490977 | 0.226565 |
| C_replace_no_recovery | validation | inf | 2.242567 | NA |
| C_replace_recovery | validation | 0.1885946 | 0.1513486 | 0.2304393 |
| C_replace_static | validation | 0.1902144 | 0.1547667 | 0.2284169 |
| A | test | 0 | 0 | 0 |
| C_additive | test | 0.04113196 | 0.03313398 | 0.04985412 |
| C_replace_long_short | test | 0.2649297 | 0.2225852 | 0.3107186 |
| C_replace_no_recovery | test | 3.433249 | 2.923229 | 3.996022 |
| C_replace_recovery | test | 0.2699396 | 0.2292699 | 0.317836 |
| C_replace_static | test | 0.2588779 | 0.2190587 | 0.295871 |

C_additive는 연구16의 확률식을 같은 새 자원/요구량 분포에 적용한 구조 대조군입니다. 동결된 PR29의 실증 선택 C_static은 A와 같은 예측이며, 이를 새 파라미터의 C_additive 수치와 혼동하지 않습니다.
