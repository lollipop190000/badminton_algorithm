# 실제 패턴을 이용한 종료 시점 재생

| model | method | split | terminal_class | n | estimated | exact | early | one_early | two_within_early | missed | terminal_missed | mean_observed_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C_replace_long_short | common | test | U | 327 | 315 | 0 | 0.1529052 | 0.01269841 | 0.03492063 | 0.8507937 | 1 | -7.191489 |
| C_replace_no_recovery | common | test | U | 327 | 315 | 0 | 0 | 0 | 0 | 1 | 1 | NA |
| C_replace_recovery | common | test | U | 327 | 315 | 0 | 0.1070336 | 0.01269841 | 0.03174603 | 0.8984127 | 1 | -6.25 |
| C_replace_static | common | test | U | 327 | 315 | 0.006349206 | 0.3486239 | 0.04761905 | 0.09206349 | 0.6412698 | 0.9873016 | -7.955752 |


| model | method | split | n | tp | fp | fn | tn | sensitivity | specificity | balanced_accuracy | precision | recall | F1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C_replace_long_short | common | test | 9361 | 0 | 170 | 315 | 8876 | 0 | 0.9812072 | 0.4906036 | 0 | 0 | 0 | 0.3841235 |
| C_replace_no_recovery | common | test | 9361 | 0 | 0 | 315 | 9046 | 0 | 1 | 0.5 | 0 | 0 | 0 | 0.5998891 |
| C_replace_recovery | common | test | 9361 | 0 | 113 | 315 | 8933 | 0 | 0.9875083 | 0.4937541 | 0 | 0 | 0 | 0.3706905 |
| C_replace_static | common | test | 9361 | 4 | 381 | 311 | 8665 | 0.01269841 | 0.9578819 | 0.4852902 | 0.01038961 | 0.01269841 | 0.01142857 | 0.3183914 |

분모는 U 후보 수와 요구량 추정 가능한 U 랠리 수를 따로 표시합니다. exact는 최초 부족=T, one_early는 최초 부족=T-1, two_within_early는 T-2≤최초 부족≤T입니다. missed는 관측 T까지 최초 부족 없음, terminal_missed는 T에서 B≤S인 경우로 조기 부족 후 회복된 사례도 포함합니다. L 랠리는 마지막을 설명하지 않고 그 전의 잘못된 조기 부족을 별도로 집계합니다.

미래 타구를 예측한 결과가 아니라 관측 구종·도착 구획을 이용한 사후 모형 재현입니다. 관측 T 이후 타구를 만들지 않았습니다. 첫 실패 뒤의 자원 기록은 teacher-forced 모순 진단입니다.
