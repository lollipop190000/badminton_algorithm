"""Behavioral tests for the registered contact-time residual features."""

import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


def contacts():
    return pd.DataFrame({
        "match_id": ["m"] * 12, "set_id": [0] * 12, "rally_id": ["r"] * 8 + ["s"] * 4,
        "stroke_no": [*range(1, 9), *range(1, 5)],
        "time": [0., .2, .4, .55, .75, .90, 1.05, 4.2, 20., 20.3, 20.5, 20.8],
        "actor_a": [True, False] * 6,
        "shot": ["serve", "drop", "high_clear", "smash", "drop", "drive", "smash", "push",
                 "serve", "drop", "hairpin", "push"],
        "actor_zone": [1, 2, 9, 8, 1, 2, 9, 8, 2, 5, 8, 2],
    })


class OffsetFeatureTest(unittest.TestCase):
    def test_zero_intercept_timing_control_and_support(self):
        from offset_features import fit_features, valid_feature_rows

        frame = contacts()
        model = fit_features(frame)
        baseline = model.transform(frame, models=("O_time",))["O_time"]
        self.assertEqual(baseline.shape, (len(frame), 1))
        self.assertEqual(baseline.iloc[3, 0], -1.5)
        self.assertAlmostEqual(baseline.iloc[7, 0], np.log(3. / .8))
        self.assertAlmostEqual(baseline.iloc[11, 0], np.log(.3 / .8))
        self.assertEqual(valid_feature_rows(frame).loc[lambda x: x].index.tolist(), [3, 4, 5, 6, 7, 11])

    def test_all_residual_blocks_are_numeric_with_exact_nested_ablations(self):
        from offset_features import ABLATIONS, BILATERAL_COLUMNS, CANDIDATES, fit_features

        frame = contacts()
        outputs = fit_features(frame).transform(frame)
        self.assertEqual(len(CANDIDATES), 10)
        for name, block in outputs.items():
            with self.subTest(name=name):
                self.assertTrue(np.isfinite(block.to_numpy(dtype=float)).all())
                if name in BILATERAL_COLUMNS:
                    actor, receiver = BILATERAL_COLUMNS[name]
                    self.assertLessEqual(len(actor), 4)
                    self.assertLessEqual(len(receiver), 4)
                    self.assertEqual(set(block.columns), {*actor, *receiver})
                    self.assertEqual(set(actor) & set(receiver), set(outputs["O_time"].columns))
                else:
                    self.assertLessEqual(block.shape[1], 4)
                assert_frame_equal(block[outputs["O_time"].columns], outputs["O_time"])
        for name, control in ABLATIONS.items():
            assert_frame_equal(outputs[name][outputs[control].columns], outputs[control])

    def test_prefix_causality_and_outcomes_absent(self):
        from offset_features import fit_features

        frame = contacts()
        changed = frame.copy()
        changed.loc[6:, "time"] = 9e4
        changed.loc[6:, "actor_zone"] = 1
        changed.loc[6:, "shot"] = "different"
        changed["event"] = 0
        changed["landing_zone"] = 8
        changed["end_frame"] = 90000
        model = fit_features(frame)
        base, other, prefix = [model.transform(rows) for rows in (frame, changed, frame.loc[:5])]
        for name, block in base.items():
            assert_frame_equal(block.loc[:5], other[name].loc[:5])
            assert_frame_equal(block.loc[:5], prefix[name])

    def test_state_roundtrip_and_identity_clock_invariance(self):
        from offset_features import FeatureTransformer, fit_features

        frame = contacts()
        model = fit_features(frame)
        restored = FeatureTransformer.from_state(json.loads(json.dumps(model.to_state(), allow_nan=False)))
        moved = frame.assign(actor_a=~frame.actor_a, time=frame.time + 773.)
        expected = model.transform(frame)
        for name, table in expected.items():
            transformed = restored.transform(moved, models=(name,))[name]
            assert_frame_equal(table, transformed, atol=1e-9, rtol=1e-9)

    def test_relative_tempo_crossfit_excludes_all_videos_of_the_held_dyad(self):
        from offset_features import fit_features

        frame = pd.concat([contacts().assign(match_id=name) for name in ("m0", "m1", "m2", "m3")],
                          ignore_index=True)
        groups = frame.match_id.map({"m0": "a", "m1": "a", "m2": "b", "m3": "c"})
        folds = {"a": 0, "b": 1, "c": 2}
        changed = frame.copy()
        hold = groups.eq("a")
        changed.loc[hold, "time"] *= 2.5
        fit = fit_features(frame, groups=groups, group_folds=folds)
        changed_fit = fit_features(changed, groups=groups, group_folds=folds)
        self.assertNotEqual(fit.to_state(), changed_fit.to_state())
        before = fit.transform(frame, models=("relative_tempo",), crossfit=True)["relative_tempo"]
        after = changed_fit.transform(changed, models=("relative_tempo",), crossfit=True)["relative_tempo"]
        np.testing.assert_array_equal(before.loc[hold, "expected_incoming_log_ratio"],
                                      after.loc[hold, "expected_incoming_log_ratio"])
        self.assertGreater(np.abs(before.loc[hold, "incoming_log_ratio"] - after.loc[hold, "incoming_log_ratio"]).sum(), 0.)

    def test_dual_history_excludes_the_current_cycle_and_resets(self):
        from offset_features import fit_features

        x = contacts()
        changed = x.copy()
        changed.loc[4, "actor_zone"] = x.loc[2, "actor_zone"]
        feature = fit_features(x)
        before = feature.transform(x, models=("bilateral_residual",))["bilateral_residual"]
        after = feature.transform(changed, models=("bilateral_residual",))["bilateral_residual"]
        self.assertGreater(before.loc[4, "actor_memory_log_acute_q"], 0.)
        self.assertEqual(after.loc[4, "actor_memory_log_acute_q"], 0.)
        self.assertGreater(before.loc[4, "actor_memory_compartment_dose"], 0.)
        self.assertEqual(before.loc[4, "actor_memory_compartment_dose"], after.loc[4, "actor_memory_compartment_dose"])
        self.assertEqual(before.loc[4, "receiver_memory_compartment_dose"], 0.)
        self.assertEqual(before.loc[11, "actor_memory_compartment_dose"], 0.)


if __name__ == "__main__":
    unittest.main()
