import unittest

import numpy as np
import pandas as pd


class FatigueFeaturesTest(unittest.TestCase):
    def test_constant_power_interval_uses_exact_decay(self):
        from features import decay_load
        observed = decay_load(
            np.array([0., 60., 0.]), np.array([0., 30., 30.]),
            np.array([True, False, False]), 30.,
        )
        np.testing.assert_allclose(observed, [0, 60 * (1 - np.exp(-1)),
                                              60 * (1 - np.exp(-1)) * np.exp(-1)])

    def test_missing_rally_resets_inherited_load(self):
        from features import decay_load
        observed = decay_load(np.array([0., 80., 0.]), np.array([0., 1., 20.]),
                              np.array([True, False, True]), 60.)
        self.assertEqual(observed[-1], 0.)

    def test_future_load_cannot_change_past_state(self):
        from features import decay_load
        elapsed = np.array([0., 1., 20., 1.])
        reset = np.array([True, False, False, False])
        first = decay_load(np.array([0., 20., 0., 10.]), elapsed, reset, 30.)
        changed = decay_load(np.array([0., 20., 0., 500.]), elapsed, reset, 30.)
        np.testing.assert_array_equal(first[:-1], changed[:-1])
        self.assertGreater(changed[-1], first[-1])

    def test_inconsistent_reason_keeps_winner(self):
        from features import label_events
        events = pd.DataFrame(dict(terminal=[0, 1, 1, 1, 1, 1, 1],
                                   hitter=['A'] * 7,
                                   actual_rally_winner=['B', 'B', 'B', 'A', 'B', 'A', 'A'],
                                   lose_reason_category=['out_error', 'out_error', 'net_error',
                                                         'net_error', 'opponent_winner_by_landing',
                                                         'opponent_winner_by_landing', None]))
        np.testing.assert_array_equal(label_events(events), [0, 4, 3, 2, 5, 1, 2])

    def test_collapsing_reasons_preserves_probability(self):
        from features import collapse_reasons
        np.testing.assert_allclose(collapse_reasons(np.array([[.2,.1,.1,.15,.35,.1]])),
                                   [[.2,.2,.6]])
