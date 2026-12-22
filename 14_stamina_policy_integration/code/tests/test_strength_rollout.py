import unittest

import pandas as pd

from src.strength_rollout_assets import CONFIGS, prior_source
from src.strength_rollout_summary import METRICS, contrasts, first_change, grouped_outcomes


class StrengthAggregationTest(unittest.TestCase):
    def test_matched_fourth_shot_columns_count_overlapping_shot_and_target_changes(self):
        a = pd.DataFrame({'selected_shot':['drop','drive','drop','smash'],'target_zone':[2,5,2,6]})
        b = pd.DataFrame({'selected_shot':['drop','smash','under_clear','smash'],'target_zone':[2,5,1,4]})
        self.assertEqual(first_change(a,b),dict(trials=4,changed_action=3,changed_shot=2,
                                               changed_target=2,only_target=1))

    def test_natural_ending_win_rate_pools_counts_across_conditions(self):
        rows = []
        for wins,ended in [(1,2),(2,8)]:
            row=dict(model='M0_v2',natural_wins=wins,natural_ends=ended,rallies=10,strokes=30,
                     mean_penalty=0.,regularized_value=.5)
            row.update({name:.5 for name in METRICS})
            rows.append(row)
        out=grouped_outcomes(pd.DataFrame(rows),['model'])
        self.assertAlmostEqual(out.natural_conditional_win.iloc[0],.3)

    def test_archived_reference_is_used_only_for_original_m0_conditions(self):
        selected=[(m,s,p) for m in ('M0_v2','M3_v2') for s,p in CONFIGS if prior_source(m,s,p)]
        self.assertEqual(selected,[('M0_v2','baseline','baseline'),('M0_v2','middle','zone'),('M0_v2','middle','incoming')])
        self.assertEqual(len(set(contrasts())),13)
        self.assertIn((('middle','incoming'),('high','incoming')),contrasts())
