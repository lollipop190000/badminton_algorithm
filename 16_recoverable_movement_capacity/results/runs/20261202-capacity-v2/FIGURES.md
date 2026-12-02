# Figure coverage

Measured labels, transferred performed loads, structural scenarios and unavailable quantities are distinguished. Figures 10/11 intentionally display missing-data explanations; they are not empirical timing estimates.

## 01. Terminal label proportions

Scope: OBSERVED LABELS; U is not fatigue. Sources: data_audit.json.

![Terminal label proportions](figures/01_terminal_label_proportions.png)

[Vector PDF](figures/01_terminal_label_proportions.pdf)

## 02. Success and terminal candidate counts

Scope: OBSERVED LABELS. Sources: data_audit.json.

![Success and terminal candidate counts](figures/02_success_and_terminal_candidate_counts.png)

[Vector PDF](figures/02_success_and_terminal_candidate_counts.pdf)

## 03. Long load proxy in an observed rally

Scope: FROZEN long_short REPLAY; not measured physiology. Sources: stroke_loads.parquet; C_selection_frozen.json.

![Long load proxy in an observed rally](figures/03_long_load_proxy_in_an_observed_rally.png)

[Vector PDF](figures/03_long_load_proxy_in_an_observed_rally.pdf)

## 04. Short resource replay in an observed rally

Scope: FROZEN long_short REPLAY. Sources: stroke_loads.parquet; C_selection_frozen.json.

![Short resource replay in an observed rally](figures/04_short_resource_replay_in_an_observed_rally.png)

[Vector PDF](figures/04_short_resource_replay_in_an_observed_rally.pdf)

## 05. Performed demand and available short resource

Scope: REPLAY + PERFORMED LOAD; terminal demand NA. Sources: stroke_loads.parquet.

![Performed demand and available short resource](figures/05_performed_demand_and_available_short_resource.png)

[Vector PDF](figures/05_performed_demand_and_available_short_resource.pdf)

## 06. Observed terminal vs first predicted deficit

Scope: PARTLY UNIDENTIFIED. Sources: stroke_loads.parquet; failure_timing_metrics.csv.

![Observed terminal vs first predicted deficit](figures/06_observed_terminal_vs_first_predicted_deficit.png)

[Vector PDF](figures/06_observed_terminal_vs_first_predicted_deficit.pdf)

## 07. Successful reception margin

Scope: SUCCESS PERFORMED-LOAD MARGIN. Sources: C_static_stroke_capacity.parquet.

![Successful reception margin](figures/07_successful_reception_margin.png)

[Vector PDF](figures/07_successful_reception_margin.pdf)

## 08. Terminal candidate demand uncertainty

Scope: CONDITIONAL BFMD PROXY; not physical bounds. Sources: bfmd_terminal_demand_proxies.parquet.

![Terminal candidate demand uncertainty](figures/08_terminal_candidate_demand_uncertainty.png)

[Vector PDF](figures/08_terminal_candidate_demand_uncertainty.pdf)

## 09. Premature deficit audit

Scope: OBSERVED SUCCESS CONTRADICTION AUDIT. Sources: premature_failure_rallies.csv.

![Premature deficit audit](figures/09_premature_deficit_audit.png)

[Vector PDF](figures/09_premature_deficit_audit.pdf)

## 10. Failure time difference is not identifiable

Scope: UNIDENTIFIED. Sources: failure_timing_metrics.csv.

![Failure time difference is not identifiable](figures/10_failure_time_difference_is_not_identifiable.png)

[Vector PDF](figures/10_failure_time_difference_is_not_identifiable.pdf)

## 11. Failure time agreement is not identifiable

Scope: UNIDENTIFIED. Sources: failure_timing_metrics.csv.

![Failure time agreement is not identifiable](figures/11_failure_time_agreement_is_not_identifiable.png)

[Vector PDF](figures/11_failure_time_agreement_is_not_identifiable.pdf)

## 12. Capacity variants: validation likelihood

Scope: DEVELOPMENT; all best candidates equal baseline. Sources: capacity_development_grid.csv.

![Capacity variants: validation likelihood](figures/12_capacity_variants:_validation_likelihood.png)

[Vector PDF](figures/12_capacity_variants:_validation_likelihood.pdf)

## 13. Development loss surface

Scope: DEVELOPMENT GRID; no physiological confidence interval. Sources: capacity_development_grid.csv.

![Development loss surface](figures/13_development_loss_surface.png)

[Vector PDF](figures/13_development_loss_surface.pdf)

## 14. Rally length: observed vs model scope

Scope: OBSERVED; model full-rally distribution unavailable. Sources: stroke_loads.parquet; policy_mc.csv.

![Rally length: observed vs model scope](figures/14_rally_length:_observed_vs_model_scope.png)

[Vector PDF](figures/14_rally_length:_observed_vs_model_scope.pdf)

## 15. Stroke-index terminal hazard calibration

Scope: TEACHER-FORCED PREDICTION; common eligible rows. Sources: predictions.parquet.

![Stroke-index terminal hazard calibration](figures/15_stroke-index_terminal_hazard_calibration.png)

[Vector PDF](figures/15_stroke-index_terminal_hazard_calibration.pdf)

## 16. Movement cost components

Scope: TRANSFERRED PROXIES; raw B before normalization. Sources: stroke_loads.parquet.

![Movement cost components](figures/16_movement_cost_components.png)

[Vector PDF](figures/16_movement_cost_components.pdf)

## 17. Distance and short load proxies

Scope: PERFORMED-LOAD TRANSFER. Sources: stroke_loads.parquet.

![Distance and short load proxies](figures/17_distance_and_short_load_proxies.png)

[Vector PDF](figures/17_distance_and_short_load_proxies.pdf)

## 18. Partial short-resource recovery

Scope: EXPLANATORY SCENARIO. Sources: capacity.py; tau=120.

![Partial short-resource recovery](figures/18_partial_short-resource_recovery.png)

[Vector PDF](figures/18_partial_short-resource_recovery.pdf)

## 19. Energy-dependent recovery ceiling

Scope: EXPLANATORY SCENARIO; positive floor=.25. Sources: capacity.py.

![Energy-dependent recovery ceiling](figures/19_energy-dependent_recovery_ceiling.png)

[Vector PDF](figures/19_energy-dependent_recovery_ceiling.pdf)

## 20. Equal total load, different order

Scope: EXPLANATORY SCENARIO. Sources: equal_total_different_order.csv.

![Equal total load, different order](figures/20_equal_total_load,_different_order.png)

[Vector PDF](figures/20_equal_total_load,_different_order.pdf)

## 21. Capacity threshold changes the probability kernel

Scope: EXPLANATORY KERNEL; equality feasible. Sources: capacity.py.

![Capacity threshold changes the probability kernel](figures/21_capacity_threshold_changes_the_probability_kernel.png)

[Vector PDF](figures/21_capacity_threshold_changes_the_probability_kernel.pdf)

## 22. A/B/C/D policies in a common environment

Scope: SCENARIO ONLY. Sources: policy_cross_evaluation.csv.

![A/B/C/D policies in a common environment](figures/22_a_b_c_d_policies_in_a_common_environment.png)

[Vector PDF](figures/22_a_b_c_d_policies_in_a_common_environment.pdf)

## 23. Policy-environment cross evaluation

Scope: SCENARIO ONLY. Sources: policy_cross_evaluation.csv.

![Policy-environment cross evaluation](figures/23_policy-environment_cross_evaluation.png)

[Vector PDF](figures/23_policy-environment_cross_evaluation.pdf)

## 24. Natural and capacity terminal mechanisms

Scope: GRID MONTE CARLO; not causal attribution. Sources: ../20261202-recovery-verification/mc_verification.csv.

![Natural and capacity terminal mechanisms](figures/24_natural_and_capacity_terminal_mechanisms.png)

[Vector PDF](figures/24_natural_and_capacity_terminal_mechanisms.pdf)

## 25. Recommended shot vs short resource

Scope: SHOT-ONLY SCENARIO; target-zone recommendation UNIDENTIFIED. Sources: policy_grid_depth1.npz.

![Recommended shot vs short resource](figures/25_recommended_shot_vs_short_resource.png)

[Vector PDF](figures/25_recommended_shot_vs_short_resource.pdf)

## 26. Recommended shot vs long resource

Scope: SHOT-ONLY SCENARIO. Sources: policy_grid_depth1.npz.

![Recommended shot vs long resource](figures/26_recommended_shot_vs_long_resource.png)

[Vector PDF](figures/26_recommended_shot_vs_long_resource.pdf)

## 27. Computed buildup scenario

Scope: COMPUTED SCENARIO; longest of fixed 50 starts. Sources: computed_buildup_trace.csv; computed_buildup_alternatives.csv.

![Computed buildup scenario](figures/27_computed_buildup_scenario.png)

[Vector PDF](figures/27_computed_buildup_scenario.pdf)

## 28. Bellman vs immediate win policy

Scope: SCENARIO ONLY. Sources: full_history_cross_e2_s3.csv.

![Bellman vs immediate win policy](figures/28_bellman_vs_immediate_win_policy.png)

[Vector PDF](figures/28_bellman_vs_immediate_win_policy.pdf)

## 29. Parameter and grid sensitivity

Scope: SCENARIO SENSITIVITY; not fit selection. Sources: policy_sensitivity.csv.

![Parameter and grid sensitivity](figures/29_parameter_and_grid_sensitivity.png)

[Vector PDF](figures/29_parameter_and_grid_sensitivity.pdf)

## 30. Donor uncertainty and threshold sensitivity

Scope: CONDITIONAL PROXY UNCERTAINTY. Sources: bfmd_terminal_demand_proxies.parquet; policy_sensitivity.csv.

![Donor uncertainty and threshold sensitivity](figures/30_donor_uncertainty_and_threshold_sensitivity.png)

[Vector PDF](figures/30_donor_uncertainty_and_threshold_sensitivity.pdf)
