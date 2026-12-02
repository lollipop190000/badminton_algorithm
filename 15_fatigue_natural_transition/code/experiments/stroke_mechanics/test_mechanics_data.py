"""Tests for native source semantics and chronology-safe technical joins."""

import unittest

import pandas as pd
from pandas.testing import assert_frame_equal


def contact(frame, player, action, tags):
    return {
        "start_frame": frame, "end_frame": frame + 33, "player": player,
        "get_point": ["score the point"],
        "Foundational Actions Level": {"hit type": action, "subtype": tags},
        "Tactical Semantics Level": {"shot characteristics": ["net fault", "out", "straight"]},
    }


def rally(*hits, start=150, end=350):
    return {"video": "0047.mp4", "start_frame": start, "end_frame": end, "fps": 30., "hitting": list(hits)}


class MechanicsDataTest(unittest.TestCase):
    def test_only_explicit_compatible_contact_tags_are_current(self):
        from mechanics_data import extract_fine_native

        source = rally(contact(160, "A", "kill", ["jump smash", "slice smash", "full smash", "stick smash"]),
                       contact(180, "B", "net kill", ["continuous net kills", "slice smash"]),
                       contact(200, "A", "drop shot", ["reverse slice drop shot"]),
                       contact(225, "B", "drive", []))
        table, _ = extract_fine_native([source], "0047")
        self.assertEqual(table.native_jump.tolist(), [1, 0, 0, 0])
        self.assertEqual(table.native_slice.tolist(), [1, 0, 1, 0])
        self.assertEqual(table.native_compact.tolist(), [1, 0, 0, 0])
        self.assertEqual(table.native_net_attack.tolist(), [0, 1, 0, 0])
        self.assertEqual(table.native_swing_available.tolist(), [1, 1, 1, 0])
        self.assertEqual(table.native_current_status.tolist(),
                         ["explicit_contact_tag", "explicit_contact_tag", "explicit_contact_tag", "untagged"])
        self.assertFalse(any("fault" in col or "out" in col for col in table.columns))

    def test_trajectory_metadata_enters_only_one_completed_contact_later(self):
        from mechanics_data import PREDICTOR_COLUMNS, extract_fine_native

        source = rally(contact(160, "A", "drive", ["high drive"]),
                       contact(180, "B", "net shot", ["spinning net"]),
                       contact(200, "A", "push shot", ["flat lift"]),
                       contact(225, "B", "cross-court net shot", []))
        table, _ = extract_fine_native([source], "0047")
        self.assertEqual(table.prior_flight_high.tolist(), [0, 1, 0, 0])
        self.assertEqual(table.prior_flight_spin.tolist(), [0, 0, 1, 0])
        self.assertEqual(table.prior_flight_flat.tolist(), [0, 0, 0, 1])
        self.assertEqual(table.prior_flight_cross.tolist(), [0, 0, 0, 0])
        source["hitting"][-1]["Foundational Actions Level"]["subtype"] = ["flat drive", "attacking clear"]
        source["hitting"][-1]["get_point"] = ["lose the point"]
        rebuilt, _ = extract_fine_native([source], "0047")
        keep = [col for col in PREDICTOR_COLUMNS if col in table]
        assert_frame_equal(table[keep], rebuilt[keep])

    def test_prior_trajectory_and_past_rest_do_not_bridge_unknown_chronology(self):
        from mechanics_data import PREDICTOR_COLUMNS, extract_fine_native

        first = rally(contact(160, "A", "drive", ["flat drive"]),
                      contact(160, "B", "drive", ["high drive"]),
                      contact(190, "B", "net shot", ["spinning net"]))
        next_clip = rally(contact(515, "A", "kill", ["jump smash"]), start=500, end=600)
        table, clock = extract_fine_native([first, next_clip], "0047")
        self.assertEqual(len(clock), 2)
        self.assertFalse(clock[1]["verified_inter_rally_rest"])
        self.assertTrue(clock[1]["nonoverlapping_predecessor"])
        self.assertFalse(any("rest" in col for col in PREDICTOR_COLUMNS))
        self.assertFalse(table.prior_flight_available.any())

    def test_shuttle_binary_unknown_remains_distinct_and_compact_is_native(self):
        from mechanics_data import shuttle_technical

        current, completed = shuttle_technical("wrist_smash", backhand=None, aroundhead="1")
        self.assertEqual(current["native_compact"], 1)
        self.assertEqual(current["native_swing_available"], 1)
        self.assertEqual(current["native_aroundhead"], 1)
        self.assertIsNone(current["native_backhand"])
        self.assertFalse(any(completed.values()))
        current, completed = shuttle_technical("driven_flight", backhand="0", aroundhead="unknown")
        self.assertEqual(current["native_swing_available"], 0)
        self.assertEqual(current["native_backhand"], 0)
        self.assertIsNone(current["native_aroundhead"])
        self.assertEqual(completed["flat"], 1)

    def test_exact_key_join_preserves_baseline_rows_and_excludes_unknown_match(self):
        from mechanics_data import attach_native, extract_fine_native

        source = rally(contact(160, "A", "kill", ["jump smash"]),
                       contact(180, "B", "drive", ["high drive"]))
        native, _ = extract_fine_native([source], "0047")
        keys = ["match_id", "set_id", "rally_id", "stroke_no"]
        frame = native[keys].iloc[::-1].copy().assign(eligible=[True, False], event=["L0", "C2"])
        actual = attach_native(frame, native)
        assert_frame_equal(actual[frame.columns], frame)
        self.assertEqual(actual.native_jump.tolist(), [0, 1])
        with self.assertRaisesRegex(ValueError, "native"):
            attach_native(frame.assign(match_id="not-registered"), native)

    def test_current_clip_opening_uses_first_contact_even_with_later_clock_corruption(self):
        from mechanics_data import _shuttle_clock_bounds

        rows = pd.DataFrame({
            "match_id": ["x"] * 4, "set_id": [1] * 4, "rally_id": ["r"] * 4,
            "_annotation_seconds": [8., 9., 10., 6.],
        })
        opened, closed = _shuttle_clock_bounds(rows)
        self.assertEqual(opened.tolist(), [8.] * 4)
        self.assertEqual(closed.tolist(), [6.] * 4)


if __name__ == "__main__":
    unittest.main()
