"""Checks for as-of tournament schedule exposure and exact prior-duration replacement."""

import unittest

import numpy as np
import pandas as pd

from tournament_features import action_context, summarize_history, role_excess


class TournamentHistoryTest(unittest.TestCase):
    def test_same_day_future_and_old_matches_cannot_contribute(self):
        entries = pd.DataFrame({
            "days_before": [-1, 0, 1, 3, 7, 8],
            "status": ["played"] * 6, "minutes": [800., 1000., 40., 60., 50., 2000.],
            "typical_minutes": [900., 500., 45., 45., 45., 50.],
        })
        got = summarize_history(entries)
        self.assertAlmostEqual(got["work"], 40. + .5 * 60. + .125 * 50.)
        self.assertAlmostEqual(got["typical"], 45. * (1 + .5 + .125))
        self.assertEqual(got["n_prior_played"], 3)
        self.assertEqual(got["last_entry_days_before"], 1)

    def test_unknown_duration_replaced_in_both_and_walkover_zero(self):
        rows = pd.DataFrame({
            "days_before": [1, 3], "status": ["played", "walkover"],
            "minutes": [float("nan"), float("nan")], "typical_minutes": [50., 50.],
        })
        got = summarize_history(rows)
        self.assertEqual(got["work"], 50.)
        self.assertEqual(got["typical"], 50.)
        self.assertEqual(got["n_missing_duration"], 1)
        self.assertEqual(got["n_walkover"], 1)

    def test_role_swap_exposes_correct_player_with_same_current_task(self):
        high = np.array([80.])
        low = np.array([30.])
        typical = np.array([45.])
        actor, receiver = role_excess(high, low, typical, typical, [.8], [.4])
        self.assertGreater(actor[0], 0)
        self.assertLess(receiver[0], 0)
        h, r = role_excess(low, high, typical, typical, [.4], [.8])
        np.testing.assert_array_equal(actor, r)
        np.testing.assert_array_equal(receiver, h)
        h, r = role_excess(typical, typical, typical, typical, [.4], [.8])
        np.testing.assert_array_equal(np.r_[h, r], [0., 0.])


    def test_action_context_depends_only_on_current_and_prior_typed_strokes(self):
        strokes = pd.DataFrame({
            "match_id": ["m"] * 4, "set_id": [1] * 4, "rally_id": [7, 7, 7, 8],
            "stroke_no": [1, 2, 3, 1], "shot": ["serve", "drop", "drive", "serve"],
            "actor_a": [True, False, True, False],
        })
        view = action_context(strokes)
        self.assertEqual(view.loc[2, "family"], "flat")
        self.assertEqual(view.loc[2, "previous_family"], "overhead")
        self.assertEqual(view.loc[2, "second_previous_family"], "serve")
        self.assertEqual(view.loc[3, "previous_family"], "unknown")
        later = strokes.copy()
        later.loc[2, "shot"] = "smash"
        later["time"] = [50., .2, .4, 1000.]
        later["event"] = ["L0", "W1", "C2", "L0"]
        pd.testing.assert_frame_equal(view.loc[:1], action_context(later).loc[:1])


if __name__ == "__main__":
    unittest.main()
