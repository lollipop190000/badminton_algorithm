"""Tests for as-of contact zone movement and comparison blocks."""

import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


def contacts():
    n = 12
    return pd.DataFrame({
        "match_id": ["m"] * n, "set_id": [0] * n, "rally_id": ["r"] * 8 + ["s"] * 4,
        "stroke_no": [*range(1, 9), *range(1, 5)],
        "time": [0., .5, 1., 1.5, 2., 2.5, 3., 3.5, 20., 20.5, 21., 21.5],
        "actor_a": [True, False] * 6,
        "shot": ["serve", "drop", "high_clear", "smash", "drop", "drive", "smash", "push",
                 "serve", "drop", "hairpin", "push"],
        "actor_zone": [1, 2, 9, 8, 1, 2, 9, 8, 2, 5, 8, 2],
    })


class ZoneFeatureTest(unittest.TestCase):
    def test_same_player_grid_shift_and_bound(self):
        from zone_features import fit_features, valid_feature_rows

        frame = contacts()
        self.assertEqual(valid_feature_rows(frame).loc[lambda x: x].index.tolist(), [3, 4, 5, 6, 7, 11])
        blocks = fit_features(frame).transform(frame)
        self.assertEqual(blocks["C9"].columns.tolist(), ["shot", "zone_cur", "zone_prev1", "zone_prev2"])
        self.assertEqual(blocks["C9"].loc[4, ["zone_cur", "zone_prev1", "zone_prev2"]].tolist(), ["1", "8", "9"])
        self.assertAlmostEqual(blocks["displacement_rate"].loc[4, "actor_cycle_displacement_rate"], np.sqrt(8))
        self.assertAlmostEqual(blocks["interval_reach"].loc[4, "actor_cell_lower_rate"], np.sqrt(2))
        self.assertAlmostEqual(blocks["interval_reach"].loc[4, "actor_cell_upper_rate"], np.sqrt(18))

    def test_current_score_features_use_only_contact_prefix(self):
        from zone_features import fit_features

        frame = contacts()
        model = fit_features(frame)
        changed = frame.copy()
        changed.loc[5:, ["time", "actor_zone", "shot"]] = [1000, 1, "future_signal"]
        changed["event"] = 99
        changed["event_frame"] = 1000000
        changed["receiver_zone"] = 9
        full, mutated, short = (model.transform(data) for data in (frame, changed, frame.loc[:4]))
        for name, block in full.items():
            assert_frame_equal(block.loc[:4], mutated[name].loc[:4])
            assert_frame_equal(block.loc[:4], short[name])

    def test_role_relabel_clock_offset_and_state_roundtrip(self):
        from zone_features import FeatureTransformer, fit_features

        frame = contacts()
        model = fit_features(frame)
        restored = FeatureTransformer.from_state(json.loads(json.dumps(model.to_state(), allow_nan=False)))
        moved = frame.assign(actor_a=~frame.actor_a, time=frame.time + 102.)
        for name, full in model.transform(frame).items():
            assert_frame_equal(full, restored.transform(moved, models=(name,))[name])

    def test_ablations_share_controls_and_history_resets(self):
        from zone_features import ABLATIONS, BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX, fit_features

        frame = contacts()
        blocks = fit_features(frame).transform(frame)
        for name, ablation in ABLATIONS.items():
            assert_frame_equal(blocks[name][blocks[ablation].columns], blocks[ablation])
            self.assertTrue(np.isfinite(blocks[name].select_dtypes(include="number").to_numpy()).all())
        full = blocks["bilateral_dose"]
        added = set(full) - set(blocks[ABLATIONS["bilateral_dose"]])
        self.assertTrue(added)
        self.assertTrue(all(col.startswith((BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX)) for col in added))
        self.assertGreater(full.loc[6, "actor_memory_fast_dose"], 0.)
        self.assertEqual(full.loc[11, "actor_memory_fast_dose"], 0.)

    def test_missing_or_outside_zone_breaks_cycle_without_changing_shot_order(self):
        from zone_features import fit_features, valid_feature_rows

        frame = contacts()
        frame["actor_zone"] = frame.actor_zone.astype("Int8")
        frame.loc[2, "actor_zone"] = pd.NA
        self.assertFalse(valid_feature_rows(frame).loc[3:5].any())
        self.assertTrue(valid_feature_rows(frame).loc[6])
        self.assertEqual(fit_features(frame).transform(frame)["turn_braking"].loc[6, "actor_turn_reversal"], 0.)


if __name__ == "__main__":
    unittest.main()
