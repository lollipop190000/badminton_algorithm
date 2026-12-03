# 요구량과 공동 분포

| split | event | n | mean | median | q90 | q95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | C | 8124 | 3.111361 | 3.044529 | 4.955679 | 5.910416 | 8.271967 |
| test | U | 316 | 2.149163 | 1.579867 | 3.907129 | 4.398147 | 6.523159 |
| train | C | 34698 | 3.128857 | 3.034578 | 5.015316 | 6.05531 | 8.433181 |
| train | U | 1219 | 2.145759 | 1.654074 | 3.885897 | 4.386399 | 8.127862 |
| validation | C | 8444 | 3.144394 | 3.09297 | 4.977638 | 5.940076 | 8.433181 |
| validation | U | 233 | 2.28144 | 1.737238 | 3.940578 | 4.437426 | 5.911509 |

성공과 실패에 같은 패턴 비용을 사용했습니다. 실패 요구량이 성공보다 낮은 방향의 차이가 있어 용량 부족 가설과 맞지 않습니다.

학습 C+U 표 조회값으로 공동 행을 만들고 B_R 순위로 11개 donor를 보존했습니다. 원 3 donor/성공 전용/좌표/꼬리1.25배를 대조합니다. 부하·시간을 독립 추출하지 않습니다. 연속 B_R marginal은 학습 잔차 lognormal 혼합이며, 다른 부하는 동일 누적순위의 공동 donor로 결합합니다. 이 순위 결합은 완전한 관측 공동분포 복원이 아니고 별도 근사입니다.

| model | analysis | setting | n | value | zero_probabilities | tp | fp | fn | tn | sensitivity | specificity | balanced_accuracy | precision | recall | F1 | roc_auc | log_loss | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C_replace_long_short | joint_distribution | success_only | 7143 | NA | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.5771689 | 0.2274139 |
| C_replace_long_short | joint_distribution | coordinate_joint | 7143 | NA | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.5172753 | 0.2211393 |
| C_replace_long_short | joint_distribution | upper_tail_1.25 | 7143 | NA | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.6603632 | 0.2702805 |
| C_replace_long_short | joint_distribution | unsmoothed_11_joint_rows | 7143 | NA | 275 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | inf | 0.2221923 |
