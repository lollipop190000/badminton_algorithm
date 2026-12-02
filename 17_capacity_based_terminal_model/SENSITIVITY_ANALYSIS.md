# 민감도

| model | analysis | setting | n | value | zero_probabilities | tp | fp | fn | tn | sensitivity | specificity | balanced_accuracy | precision | recall | F1 | roc_auc | log_loss | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C_replace_long_short | demand_estimation | mean | 9361 | NA | NA | 0 | 109 | 315 | 8937 | 0 | 0.9879505 | 0.4939752 | 0 | 0 | 0 | 0.3863021 | NA | NA |
| C_replace_long_short | demand_estimation | median | 9361 | NA | NA | 0 | 111 | 315 | 8935 | 0 | 0.9877294 | 0.4938647 | 0 | 0 | 0 | 0.3737234 | NA | NA |
| C_replace_long_short | demand_estimation | q10 | 9361 | NA | NA | 0 | 1 | 315 | 9045 | 0 | 0.9998895 | 0.4999447 | 0 | 0 | 0 | 0.3596514 | NA | NA |
| C_replace_long_short | demand_estimation | q25 | 9361 | NA | NA | 0 | 3 | 315 | 9043 | 0 | 0.9996684 | 0.4998342 | 0 | 0 | 0 | 0.3588849 | NA | NA |
| C_replace_long_short | demand_estimation | q75 | 9361 | NA | NA | 6 | 472 | 309 | 8574 | 0.01904762 | 0.9478222 | 0.4834349 | 0.0125523 | 0.01904762 | 0.01513241 | 0.3949222 | NA | NA |
| C_replace_long_short | demand_estimation | q90 | 9361 | NA | NA | 11 | 849 | 304 | 8197 | 0.03492063 | 0.9061464 | 0.4705335 | 0.0127907 | 0.03492063 | 0.0187234 | 0.4070592 | NA | NA |
| C_replace_long_short | demand_estimation | q95 | 9361 | NA | NA | 17 | 1136 | 298 | 7910 | 0.05396825 | 0.8744196 | 0.4641939 | 0.01474415 | 0.05396825 | 0.02316076 | 0.4094754 | NA | NA |
| C_replace_long_short | demand_estimation | coordinate | 9361 | NA | NA | 9 | 188 | 306 | 8858 | 0.02857143 | 0.9792173 | 0.5038944 | 0.04568528 | 0.02857143 | 0.03515625 | 0.563424 | NA | NA |
| C_replace_no_recovery | demand_estimation | mean | 9361 | NA | NA | 0 | 0 | 315 | 9046 | 0 | 1 | 0.5 | 0 | 0 | 0 | 0.6001018 | NA | NA |
| C_replace_no_recovery | demand_estimation | median | 9361 | NA | NA | 0 | 0 | 315 | 9046 | 0 | 1 | 0.5 | 0 | 0 | 0 | 0.5978024 | NA | NA |
| C_replace_no_recovery | demand_estimation | q10 | 9361 | NA | NA | 0 | 0 | 315 | 9046 | 0 | 1 | 0.5 | 0 | 0 | 0 | 0.6024085 | NA | NA |
| C_replace_no_recovery | demand_estimation | q25 | 9361 | NA | NA | 0 | 0 | 315 | 9046 | 0 | 1 | 0.5 | 0 | 0 | 0 | 0.5990307 | NA | NA |
| C_replace_no_recovery | demand_estimation | q75 | 9361 | NA | NA | 0 | 2 | 315 | 9044 | 0 | 0.9997789 | 0.4998895 | 0 | 0 | 0 | 0.5988647 | NA | NA |
| C_replace_no_recovery | demand_estimation | q90 | 9361 | NA | NA | 0 | 8 | 315 | 9038 | 0 | 0.9991156 | 0.4995578 | 0 | 0 | 0 | 0.6003741 | NA | NA |
| C_replace_no_recovery | demand_estimation | q95 | 9361 | NA | NA | 1 | 12 | 314 | 9034 | 0.003174603 | 0.9986734 | 0.500924 | 0.07692308 | 0.003174603 | 0.006097561 | 0.6009567 | NA | NA |
| C_replace_no_recovery | demand_estimation | coordinate | 9361 | NA | NA | 0 | 0 | 315 | 9046 | 0 | 1 | 0.5 | 0 | 0 | 0 | 0.619659 | NA | NA |
| C_replace_recovery | demand_estimation | mean | 9361 | NA | NA | 0 | 48 | 315 | 8998 | 0 | 0.9946938 | 0.4973469 | 0 | 0 | 0 | 0.3721747 | NA | NA |
| C_replace_recovery | demand_estimation | median | 9361 | NA | NA | 0 | 34 | 315 | 9012 | 0 | 0.9962414 | 0.4981207 | 0 | 0 | 0 | 0.3583757 | NA | NA |
| C_replace_recovery | demand_estimation | q10 | 9361 | NA | NA | 0 | 1 | 315 | 9045 | 0 | 0.9998895 | 0.4999447 | 0 | 0 | 0 | 0.3396636 | NA | NA |
| C_replace_recovery | demand_estimation | q25 | 9361 | NA | NA | 0 | 1 | 315 | 9045 | 0 | 0.9998895 | 0.4999447 | 0 | 0 | 0 | 0.3402233 | NA | NA |
| C_replace_recovery | demand_estimation | q75 | 9361 | NA | NA | 5 | 414 | 310 | 8632 | 0.01587302 | 0.9542339 | 0.4850535 | 0.01193317 | 0.01587302 | 0.01362398 | 0.3853956 | NA | NA |
| C_replace_recovery | demand_estimation | q90 | 9361 | NA | NA | 9 | 752 | 306 | 8294 | 0.02857143 | 0.9168693 | 0.4727204 | 0.01182654 | 0.02857143 | 0.01672862 | 0.4010704 | NA | NA |
| C_replace_recovery | demand_estimation | q95 | 9361 | NA | NA | 12 | 989 | 303 | 8057 | 0.03809524 | 0.8906699 | 0.4643826 | 0.01198801 | 0.03809524 | 0.01823708 | 0.4041341 | NA | NA |
| C_replace_recovery | demand_estimation | coordinate | 9361 | NA | NA | 6 | 140 | 309 | 8906 | 0.01904762 | 0.9845235 | 0.5017856 | 0.04109589 | 0.01904762 | 0.02603037 | 0.5584719 | NA | NA |
| C_replace_static | demand_estimation | mean | 9361 | NA | NA | 3 | 361 | 312 | 8685 | 0.00952381 | 0.9600929 | 0.4848083 | 0.008241758 | 0.00952381 | 0.008836524 | 0.3215342 | NA | NA |
| C_replace_static | demand_estimation | median | 9361 | NA | NA | 3 | 373 | 312 | 8673 | 0.00952381 | 0.9587663 | 0.4841451 | 0.007978723 | 0.00952381 | 0.008683068 | 0.3112341 | NA | NA |
| C_replace_static | demand_estimation | q10 | 9361 | NA | NA | 0 | 2 | 315 | 9044 | 0 | 0.9997789 | 0.4998895 | 0 | 0 | 0 | 0.2986877 | NA | NA |
| C_replace_static | demand_estimation | q25 | 9361 | NA | NA | 0 | 33 | 315 | 9013 | 0 | 0.996352 | 0.498176 | 0 | 0 | 0 | 0.3008147 | NA | NA |
| C_replace_static | demand_estimation | q75 | 9361 | NA | NA | 9 | 684 | 306 | 8362 | 0.02857143 | 0.9243865 | 0.4764789 | 0.01298701 | 0.02857143 | 0.01785714 | 0.3373995 | NA | NA |
| C_replace_static | demand_estimation | q90 | 9361 | NA | NA | 14 | 1153 | 301 | 7893 | 0.04444444 | 0.8725403 | 0.4584924 | 0.01199657 | 0.04444444 | 0.01889339 | 0.3613087 | NA | NA |
| C_replace_static | demand_estimation | q95 | 9361 | NA | NA | 22 | 1376 | 293 | 7670 | 0.06984127 | 0.8478886 | 0.4588649 | 0.01573677 | 0.06984127 | 0.02568593 | 0.3755755 | NA | NA |
| C_replace_static | demand_estimation | coordinate | 9361 | NA | NA | 14 | 376 | 301 | 8670 | 0.04444444 | 0.9584347 | 0.5014396 | 0.03589744 | 0.04444444 | 0.03971631 | 0.5224324 | NA | NA |
| C_replace_long_short | joint_distribution | success_only | 7143 | NA | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.5771689 | 0.2274139 |
| C_replace_long_short | joint_distribution | coordinate_joint | 7143 | NA | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.5172753 | 0.2211393 |
| C_replace_long_short | joint_distribution | upper_tail_1.25 | 7143 | NA | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0.6603632 | 0.2702805 |
| C_replace_long_short | joint_distribution | unsmoothed_11_joint_rows | 7143 | NA | 275 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | inf | 0.2221923 |


| setting | seed | win_lower | win_upper | n | censored | scope |
| --- | --- | --- | --- | --- | --- | --- |
| floor_zero | 20261202 | 0.61825 | 0.61825 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| no_recovery | 20261202 | 0.5932 | 0.5932 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| static | 20261202 | 0.58115 | 0.58115 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| tau_half | 20261202 | 0.5961 | 0.5961 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| tau_double | 20261202 | 0.63675 | 0.63675 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| E0_half | 20261202 | 0.6204 | 0.6204 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| B_0.75 | 20261202 | 0.5626 | 0.5626 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| B_1.25 | 20261202 | 0.6328 | 0.6328 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| initial_S_0.7 | 20261202 | 0.6114 | 0.6114 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| floor_zero | 20261203 | 0.62295 | 0.62295 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| no_recovery | 20261203 | 0.59 | 0.59 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| static | 20261203 | 0.5852 | 0.5852 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| tau_half | 20261203 | 0.6006 | 0.6006 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| tau_double | 20261203 | 0.64245 | 0.64245 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| E0_half | 20261203 | 0.6238 | 0.6238 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| B_0.75 | 20261203 | 0.56105 | 0.56105 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| B_1.25 | 20261203 | 0.63495 | 0.63495 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |
| initial_S_0.7 | 20261203 | 0.61875 | 0.61875 | 20000 | 0 | frozen normalized-state policy; structural sensitivity, not refit |

좌표는 receiver-centred landing과 fixed-A player 좌표를 변환한 거리이고 reach0/.5/1m를 별도 저장했습니다. 이동시간은 학습 구종/구획 donor 평균이며 실제 실패 비행시간이 아닙니다. tail1.25와 B0.75/1.25는 명시적 가정이며 통계적 신뢰구간이 아닙니다.

| model | inclusion | n | log_loss | brier | zero_probabilities |
| --- | --- | --- | --- | --- | --- |
| A | C_L_U | 7167 | 0.3912879 | 0.1972728 | 0 |
| C_replace_long_short | C_L_U | 7167 | 0.6583909 | 0.2261908 | 0 |
| A | plus_M | 7185 | 0.4015099 | 0.2012807 | 0 |
| C_replace_long_short | plus_M | 7185 | 0.6657692 | 0.2295108 | 0 |
| A | plus_M_X | 7188 | 0.4028202 | 0.2019109 | 0 |
| C_replace_long_short | plus_M_X | 7188 | 0.6665382 | 0.2299139 | 0 |

| order | total_cL | total_B | total_dt | final_E | final_S | scope |
| --- | --- | --- | --- | --- | --- | --- |
| low_then_high | 91.64853 | 5.542413 | 1.785961 | 11174.32 | 6.278333 | joint-donor order scenario; teacher-forced resource arithmetic, not real strategy evidence |
| high_then_low | 91.64853 | 5.542413 | 1.785961 | 11174.32 | 6.464906 | joint-donor order scenario; teacher-forced resource arithmetic, not real strategy evidence |
