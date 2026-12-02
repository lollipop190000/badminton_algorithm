"""Tests for FineBadminton contact origin, chronology, identity and outcome parsing."""

import unittest

import pandas as pd


def hit(frame, player, side, action, zone, point=()):
    return {
        "start_frame": frame,
        "end_frame": frame + 25,
        "player": player,
        "get_point": list(point),
        "Foundational Actions Level": {"hit type": action, "hitter": side, "ball area": zone},
    }


def synthetic_rally(start=100, winner=("lose the point",), unknown_last_action=False):
    return {
        "start_frame": start,
        "end_frame": start + 150,
        "video": "0047.mp4",
        "fps": 25.,
        "playerList": [{"name": "Alice A", "role": "server"}, {"name": "Bob B", "role": "receiver"}],
        "hitting": [
            hit(start, "Alice A", "bottom", "serve", "mid front court"),
            hit(start + 20, "Bob B", "top", "clear", "left backcourt"),
            hit(start + 47, "Alice A", "bottom", "smash", "right mid court"),
            hit(start + 63, "Bob B", "top", None if unknown_last_action else "net", "mid court", winner),
        ],
    }


class FineDataTest(unittest.TestCase):
    def test_contact_grid_is_relative_to_the_current_hitter(self):
        from fine_data import zone_code

        for label, expected in [
            ("left front court", 1), ("mid front court", 2), ("right front court", 3),
            ("left mid court", 4), ("mid court", 5), ("right mid court", 6),
            ("left backcourt", 7), ("mid backcourt", 8), ("right backcourt", 9),
            ("out of court", None), (None, None),
        ]:
            with self.subTest(label=label):
                self.assertEqual(zone_code(label), expected)

    def test_winner_maps_relative_to_last_hitter_even_when_action_missing(self):
        from fine_data import PREDICTOR_COLUMNS, VideoInfo, extract_contacts

        info = VideoInfo("0047", "Alice A", "Bob B", "dyad_test", "train")
        results, audit = extract_contacts([synthetic_rally(unknown_last_action=True)], info)
        self.assertEqual(results.event.tolist(), [2, 2, 2, 0])
        self.assertEqual(results.actor_a.tolist(), [True, False, True, False])
        self.assertEqual(results.actor_zone.tolist(), [2, 7, 6, 5])
        self.assertEqual(results.time.tolist(), [100 / 25., 120 / 25., 147 / 25., 163 / 25.])
        self.assertTrue(pd.isna(results.loc[3, "shot"]))
        self.assertTrue(results.loc[2, "eligible"])
        self.assertFalse(results.loc[3, "eligible"])
        self.assertEqual(len(audit), 1)
        self.assertEqual(set(results.columns) - set(PREDICTOR_COLUMNS),
                         {"group_id", "split", "event", "eligible", "rally_label_verified"})

    def test_explicit_winner_opposite_sign_and_missing_terminal_target(self):
        from fine_data import VideoInfo, extract_contacts

        info = VideoInfo("0047", "Alice A", "Bob B", "dyad_test", "train")
        results, audit = extract_contacts([synthetic_rally(winner=("score the point",)),
                                           synthetic_rally(start=400, winner=())], info)
        self.assertEqual(results.event.iloc[:4].tolist(), [2, 2, 2, 1])
        self.assertEqual(results.event.iloc[4:7].tolist(), [2, 2, 2])
        self.assertTrue(pd.isna(results.event.iloc[7]))
        self.assertTrue(results.eligible.iloc[4:7].all())
        self.assertFalse(results.eligible.iloc[7])
        self.assertTrue(results.rally_label_verified.iloc[:4].all())
        self.assertFalse(results.rally_label_verified.iloc[4:].any())
        self.assertEqual(len(audit), 2)

    def test_overlapping_rallies_and_duplicate_do_not_double_count(self):
        from fine_data import VideoInfo, extract_contacts

        info = VideoInfo("0047", "Alice A", "Bob B", "dyad_test", "train")
        one = synthetic_rally()
        overlap = synthetic_rally(start=190)
        safe = synthetic_rally(start=500)
        results, audit = extract_contacts([one, one, overlap, safe], info)
        self.assertEqual(results.time.tolist(), [500 / 25., 520 / 25., 547 / 25., 563 / 25.])
        self.assertEqual(len(audit), 4)

    def test_identity_flip_within_rally_and_nonmonotone_clock_are_audited(self):
        from fine_data import VideoInfo, extract_contacts

        info = VideoInfo("0047", "Alice A", "Bob B", "dyad_test", "train")
        inconsistent = synthetic_rally()
        inconsistent["hitting"][2]["Foundational Actions Level"]["hitter"] = "top"
        wrong_clock = synthetic_rally(400)
        wrong_clock["hitting"][2]["start_frame"] = wrong_clock["hitting"][1]["start_frame"]
        results, audit = extract_contacts([inconsistent, wrong_clock], info)
        self.assertEqual(len(results), 0)
        self.assertEqual(len(audit), 2)


if __name__ == "__main__":
    unittest.main()
