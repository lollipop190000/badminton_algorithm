"""Tests for bout boundaries, named-player continuity and unknown gaps."""

import unittest

import numpy as np
import pandas as pd


def contacts():
    return pd.DataFrame({
        "match_id": ["m"] * 8, "set_id": [1] * 8, "rally_id": ["r1"] * 2 + ["r2"] * 2 + ["r4"] * 2 + ["r5"] * 2,
        "rally_ord": [1] * 2 + [2] * 2 + [4] * 2 + [5] * 2, "stroke_no": [1, 2] * 4,
        "time": [1., 2., 15., 16., 40., 41., 90., 91.],
        "player_a": ["Alice"] * 4 + ["Bob"] * 4, "player_b": ["Bob"] * 4 + ["Alice"] * 4,
        "actor_a": [True, False, True, False, False, True, False, True],
        "shot": ["serve", "drop"] * 4, "history_valid": [True] * 8, "prior_interval_observed": [True] * 8,
        "a_x": [1., 2., 1., 2., 7., 7., 7., 7.], "a_y": [3.] * 8,
        "b_x": [7., 7., 7., 7., 1., 2., 1., 2.], "b_y": [3.] * 8,
    })


class ReserveHistoryTest(unittest.TestCase):
    def test_named_roster_not_broadcast_side_controls_player_state(self):
        from reserve_data import prepare_history

        frame = prepare_history(contacts())
        self.assertEqual(set(frame.player_a), {"Alice"})
        self.assertEqual(set(frame.player_b), {"Bob"})
        self.assertEqual(frame.actor_a.tolist(), [True, False] * 4)
        self.assertEqual(frame.a_x.tolist(), [1., 2.] * 4)

    def test_only_consecutive_known_rallies_offer_recovery_link(self):
        from reserve_data import prepare_history

        frame = contacts()
        output = prepare_history(frame)
        self.assertEqual(output.rally_link.tolist(), [False, False, True, False, False, False, True, False])
        frame.loc[1, "prior_interval_observed"] = False
        self.assertFalse(prepare_history(frame).loc[2, "rally_link"])
        modified = frame.copy()
        modified.loc[2:, "time"] = np.arange(6) + 150
        self.assertFalse(prepare_history(modified).loc[2, "rally_link"])

    def test_future_clock_and_outcome_fields_do_not_change_prefix_links(self):
        from reserve_data import prepare_history

        frame = contacts()
        changed = frame.copy()
        changed.loc[3:, "time"] = -9999.
        changed["winner"] = "Alice"
        changed["event"] = "L0"
        prefix = prepare_history(frame).loc[:2, "rally_link"]
        pd.testing.assert_series_equal(prefix, prepare_history(changed).loc[:2, "rally_link"])
        pd.testing.assert_series_equal(prefix, prepare_history(frame.loc[:2]).rally_link)

    def test_bfmd_keeps_short_points_and_masks_an_unmatched_manual_contact(self):
        from reserve_data import _bfmd_rally_contacts, prepare_history

        metadata = {"player1_name": "Bob", "player2_name": "Alice", "games": {"game1": {
            "rallies": [{"start": 30, "end": 70}, {"start": 120, "end": 180}, {"start": 240, "end": 280}],
        }}}
        frames = [30, 60, 120, 150, 180, 240, 270]
        hits = [
            {"game": 1, "rally": rally, "frame": t, "player": player, "shot_type": shot}
            for rally, t, player, shot in [
                (0, 30, "Bob", "serve"), (0, 60, "Alice", "drop"), (1, 120, "Bob", "serve"),
                (1, 180, "Bob", "smash"), (2, 240, "Alice", "serve"), (2, 270, "Bob", "drop"),
            ]
        ]
        frame = prepare_history(pd.DataFrame(_bfmd_rally_contacts(metadata, frames, hits, "m")))
        self.assertEqual(frame.rally_ord.tolist(), [0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(frame.rally_link.tolist(), [False, False, True, False, False, False, False])
        self.assertEqual(frame.history_valid.tolist(), [True, True, True, False, True, True, True])
        self.assertEqual(frame.player_a.unique().tolist(), ["Alice"])


if __name__ == "__main__":
    unittest.main()
