import unittest
import numpy as np
import pandas as pd

from src.incoming_rollout import HitTrace
from src.incoming_rollout_summary import causes


class TestHitTrace(unittest.TestCase):
    def test_receipt_follows_same_trial_after_other_trials_end(self):
        selected = []

        def choose(i, r, a, b, previous):
            selected.append(previous.tolist())
            return previous * 16

        trace = HitTrace(4, 'incoming', 1, np.array([5, 6, 7]), choose, np.ones((8, 16, 8)) * .02)
        values = np.ones(3)
        zero = np.zeros(3)
        trace.controller(zero.astype(int), values.astype(int), values, values, zero, zero, zero)
        for ids, actor, actions, reason in [
            ([0, 1, 2], 1, [80, 96, 112], [0, -1, -1]),
            ([1, 2], 0, [2 * 16, 3 * 16], [-1, -1]),
        ]:
            ids = np.array(ids)
            n = len(ids)
            v = np.ones(n)
            out = dict(reason=np.array(reason), a=v, b=v, cost_a=v, cost_b=v)
            trace.capture(ids, np.zeros(n, int), np.full(n, actor), v, v, np.array(actions), v, v, out)
        trace.controller(np.zeros(2, int), np.ones(2, int), values[:2], values[:2], zero[:2], zero[:2], zero[:2])
        self.assertEqual(selected, [[5, 6, 7], [2, 3]])
        np.testing.assert_allclose(trace.penalty_total, [.02, .02, .02])

    def test_draw_and_exhausted_player_are_scored_from_fourth_hitters_perspective(self):
        rallies = pd.DataFrame({
            'reason': ['exhaust_both', 'exhaust_A', 'exhaust_B', 'natural_win_A', 'natural_loss_A'],
            'focal': ['B', 'B', 'B', 'B', 'B'],
            'payoff': [.5, 1., 0., 0., 1.],
        })
        rates = causes(rallies).mean()
        self.assertEqual(rates.payoff, .5)
        self.assertEqual(rates.opponent_exhaustion, .2)
        rallies.loc[0, 'payoff'] = 0.
        with self.assertRaises(AssertionError):
            causes(rallies)
