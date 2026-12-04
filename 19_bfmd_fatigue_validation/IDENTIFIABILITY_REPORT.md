# 식별 가능성

| model | median_condition | min_rank |
|---|---|---|
| B-A | NA | 0 |
| B-C | NA | 0 |
| B-L | 800.019 | 5 |
| C-A | NA | 0 |
| C-C | NA | 0 |
| C-L | 6.57849e+19 | 3 |
| D-A | NA | 0 |
| D-C | NA | 0 |
| D-L | 5.1318e+19 | 3 |

| model | S_zero | S_cap | D_zero | P_above_CP | mean_abs_WLQ_change | successful_motion_infeasible |
|---|---|---|---|---|---|---|
| B-A | 0.140118 | 0.997792 | 0.985836 | 0.0141644 | 0.000740051 | 0.00225462 |
| B-C | 0 | 0.986761 | 0.516973 | 0.483027 | 1.61147e-05 | 0 |
| B-L | 0.190853 | 0.666892 | 0.739521 | 0.260479 | 0.00198005 | 0.167735 |
| C-A | 0.0712592 | 0.8397 | 0.962902 | 0.0370976 | 0.000580395 | 0.0031404 |
| C-C | 0.0019412 | 0.732592 | 0.729983 | 0.270017 | 0.000300127 | 0.00148906 |
| C-L | 0.338723 | 0.676779 | 0.65809 | 0.34191 | 0.00145587 | 0.285818 |
| D-A | 0 | 0.789149 | 0.968514 | 0.0314859 | 0.000588172 | 0.00250478 |
| D-C | 0.000923361 | 0.505706 | 0.531854 | 0.468146 | 0.000203115 | 0.000980392 |
| D-L | 0.105803 | 0.67091 | 0.685595 | 0.314405 | 0.00238452 | 0.173326 |

[profile](results/runs/20261203-bfmd-v1/diagnostics/profile.csv) · [Jacobian](results/runs/20261203-bfmd-v1/diagnostics/jacobian.csv) · [근최적범위](results/runs/20261203-bfmd-v1/diagnostics/near_optimal_ranges.csv) · [합성복원](results/runs/20261203-bfmd-v1/synthetic/summary.csv)

Jacobian은 log물리/선형beta좌표이며 제약경계 미분불가NA를 남겼다. rank기준은 최대특이값의1e-8이다. profile은 다른좌표를 제한예산으로 재최적화한 결과이며 전역최적하한은 아니다. 합성은B/C/D×active/near-null×2seed,각400완전종료랠리다. 생성과 복원은 같은 원학습 보정법칙을 공유하며 합성 방문으로 그 법칙을 다시 적합하지 않았다. 물리값·상태·확률 복원오차를 구분했다. 운동학/공동 보조 profile/Jacobian도 저장했다. 비용단위의 재척도화와 관측연결 nuisance가 있어 국소rank만으로 생리학적 용량/CP를 식별했다고 할 수 없다.

## 운동학 관측연결의 국소 식별 진단

| fit | target | median_condition | median_rank |
|---|---|---|---|
| ending | accel95 | 35.8351 | 2.5 |
| ending | speed95 | 28.1562 | 2.5 |
| joint | accel95 | 54.224 | 3 |
| joint | speed95 | 65.5741 | 3 |
| kinematic | accel95 | 529.472 | 3 |
| kinematic | speed95 | 531.499 | 3 |

관측회귀를 학습에서 다시 적합한 예측 Jacobian이다. 규제와 nuisance 관측연결을 조건으로 하며 종료모형의 Jacobian과 척도·차원이 달라 condition 숫자만으로 식별성 향상을 단정하지 않는다.


Ablation의 원 active_parameters 문자열은 일부 비활성 좌표도 포함한다. short_only에서는 E0가 비활성, recent_power에서는 S0가 소거된다. 추가 correction.json에 실효 좌표를 기록했으며 원 후보·점수·동결값을 수정하지 않았다.

