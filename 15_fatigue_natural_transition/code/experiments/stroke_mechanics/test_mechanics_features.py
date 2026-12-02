"""Tests for native-stroke and observed-segment residual feature blocks."""

import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from mechanics_data import NATIVE_COLUMNS


def contacts():
    table = pd.DataFrame({
        "match_id": ["m"] * 12, "set_id": [0] * 12, "rally_id": ["r"] * 8 + ["s"] * 4,
        "stroke_no": [*range(1, 9), *range(1, 5)],
        "time": [0., .6, 1.2, 1.8, 2.4, 3., 3.6, 4.2, 20., 20.7, 21.3, 21.9],
        "actor_a": [True, False] * 6,
        "shot": ["serve", "drop", "smash", "smash", "drop", "drive", "smash", "push",
                 "serve", "drop", "hairpin", "push"],
        "actor_zone": [1, 2, 9, 8, 1, 2, 9, 8, 2, 5, 8, 2],
    })
    for name in NATIVE_COLUMNS:
        table[name] = 0.
    table.loc[2, ["native_jump", "native_swing_available"]] = 1.
    table.loc[3, ["prior_flight_attack", "prior_flight_available"]] = 1.
    return table


class MechanicsFeatureTest(unittest.TestCase):
    def test_numeric_blocks_retain_matched_main_effects_and_availability(self):
        from mechanics_features import ABLATIONS, CANDIDATES, CONTROL, NATIVE_CONTROL, fit_features

        x = contacts()
        result = fit_features(x).transform(x)
        self.assertEqual(len(CANDIDATES), 10)
        self.assertEqual(result[CONTROL].shape[1], 3)
        self.assertEqual(result[NATIVE_CONTROL].shape[1], 17)
        for model, control in ABLATIONS.items():
            assert_frame_equal(result[model][result[control].columns], result[control])
            self.assertTrue(np.isfinite(result[model].to_numpy()).all())
        self.assertEqual(result[CONTROL].loc[3].tolist(), [0., 1., 1.])

    def test_completed_impact_chord_uses_opposing_relative_axes(self):
        from mechanics_features import fit_features

        x = contacts()
        result = fit_features(x).transform(x, models=("impact_chord",))["impact_chord"]
        x_difference = 5.18 / 3.
        y_difference = 6.70 + 2 * (6.70 / 3.)
        chord = np.hypot(x_difference, y_difference)
        self.assertAlmostEqual(result.loc[3, "log_impact_chord"], np.log1p(chord))
        self.assertAlmostEqual(result.loc[3, "incoming_chord_rate"], np.log1p(chord / .6))

    def test_future_targets_and_unavailable_workload_do_not_affect_features(self):
        from mechanics_features import fit_features

        x = contacts()
        changed = x.copy()
        changed["event"] = 99
        changed["end_frame"] = 99
        changed.loc[5:, "actor_zone"] = 1
        changed.loc[5:, "shot"] = "smash"
        changed.loc[5:, "time"] += 20.
        changed.loc[:, "between_gap_s"] = 15.
        changed.loc[:, "between_actor_distance_m"] = 99.
        fit = fit_features(x)
        a, b, prefix = [fit.transform(v) for v in (x, changed, x.loc[:4])]
        for name, block in a.items():
            assert_frame_equal(block.loc[:4], b[name].loc[:4])
            assert_frame_equal(block.loc[:4], prefix[name])

    def test_dose_uses_earlier_own_cycle_and_resets_at_rally_boundary(self):
        from mechanics_features import fit_features

        x = contacts()
        changed = x.copy()
        changed.loc[4, ["native_jump", "native_swing_available"]] = 1.
        model = fit_features(x)
        a = model.transform(x)["repeated_attack"]
        b = model.transform(changed)["repeated_attack"]
        self.assertGreater(a.loc[4, "actor_earlier_attack_load"], 0.)
        self.assertEqual(a.loc[4, "actor_earlier_attack_load"], b.loc[4, "actor_earlier_attack_load"])
        self.assertNotEqual(a.loc[4, "actor_latest_attack"], b.loc[4, "actor_latest_attack"])
        self.assertEqual(a.loc[11, "actor_earlier_attack_load"], 0.)

    def test_mirror_role_clock_and_state_invariance(self):
        from mechanics_features import FeatureTransformer, fit_features

        x = contacts()
        fit = fit_features(x)
        restored = FeatureTransformer.from_state(json.loads(json.dumps(fit.to_state(), allow_nan=False)))
        mirrored = x.assign(actor_a=~x.actor_a, time=x.time + 700.)
        z = x.actor_zone - 1
        mirrored["actor_zone"] = (z // 3) * 3 + (2 - z % 3) + 1
        for name, original in fit.transform(x).items():
            changed = restored.transform(mirrored, models=(name,))[name]
            assert_frame_equal(original, changed, atol=1e-9, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
