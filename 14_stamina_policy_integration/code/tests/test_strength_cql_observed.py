import unittest

import numpy as np
import pandas as pd

from src.strength_cql_observed import check_replay, load_cases, metrics, pair_counts


class CQLObservedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.observed = pd.DataFrame(dict(match_id=['a', 'b'], set_id=[1, 1], rally_id=['1', '2'],
            stroke_no=[4, 5], split=['test']*2, state_i=[5, 5], parity=[1, 0], incoming=[6, 6],
            receive_zone=[6, 6], actual=[0, 0], state_D_A=[17., 4.], state_D_B=[3., 13.]))
        self.held = self.observed.drop(columns=['state_D_A', 'state_D_B']).assign(
            p_focal=50, p_other=50, own_remaining=[3., 7.], other_remaining=[17., 16.])

    def test_absolute_roles_and_features(self):
        rows = load_cases(self.held, self.observed, 20.)
        np.testing.assert_array_equal(rows.remaining_A, [3., 16.])
        np.testing.assert_array_equal(rows.remaining_B, [17., 7.])
        replay = rows.assign(initial_A=20., initial_B=20.)
        self.assertEqual(check_replay(rows, replay, 20.)['matching_replay_receipts'], 2)
        replay.loc[1, 'spent_B'] += .1
        with self.assertRaises(AssertionError):
            check_replay(rows, replay, 20.)

    def test_equal_seed_weights_and_empty_incoming(self):
        rows = self.held.assign(s1=[0, 16], s2=[0, 0])
        summary, pairs, _ = metrics(rows, ['s1', 's2'], np.arange(2), np.array([[1, 1]]))
        self.assertEqual(summary['accuracy'], .75)
        self.assertEqual(summary['receipts'], 2)
        self.assertEqual(summary['correct_across_policies'], 3)
        self.assertEqual(summary['weighted_conditional_tv'], .25)
        self.assertEqual(len(pairs), 64)
        self.assertEqual(pairs.predicted_count_per_policy.sum(), 2)
        self.assertTrue(pairs.loc[pairs.receipts_of_incoming.eq(0), 'predicted_rate'].isna().all())
        self.assertEqual(len(pair_counts(rows, rows[['s1', 's2']].to_numpy()//16, True)), 1024)
