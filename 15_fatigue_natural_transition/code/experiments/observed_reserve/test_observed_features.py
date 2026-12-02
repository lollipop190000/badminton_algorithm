"""Verify observed endpoint progress and score-blind training norms."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

try:
    import observed_features as features
except ModuleNotFoundError as error:
    if error.name != "observed_features":
        raise
    features = None


class ObservedProgressTest(unittest.TestCase):
    def test_endpoint_progress_can_be_toward_or_away_from_base(self):
        self.assertIsNotNone(features, "observed features are not implemented")
        starts = np.array([[0., 5.85], [0., 3.85], [0., 3.35]])
        ends = np.array([[0., 3.85], [0., 5.85], [0., 3.35]])
        seconds = np.array([.5, .5, 1.])
        result = features.endpoint_progress(starts, ends, seconds)
        np.testing.assert_allclose(result, [4., -4., 0.])

    def contacts(self):
        parts = []
        for match in range(3):
            frame = pd.DataFrame({
                "match_id": [f"m{match}"] * 7, "set_id": [1] * 7, "rally_id": ["r"] * 7,
                "rally_ord": [1] * 7, "stroke_no": np.arange(1, 8), "time": np.arange(7) * .5,
                "actor_a": [True, False, True, False, True, False, True],
                "shot": ["serve", "drop", "smash", "push", "drive", "drop", "smash"],
                "player_a": ["Alice"] * 7, "player_b": ["Bea"] * 7,
                "history_valid": [True] * 7, "rally_link": [False] * 7,
                "a_x": np.arange(7) * .15, "a_y": 1. + np.arange(7) * .3,
                "b_x": np.arange(7) * -.13, "b_y": 2. + np.arange(7) * .25,
                "ledger_supported": [True] * 7,
            })
            for mode in ("m0", "m3"):
                for role in ("a", "b"):
                    frame[f"{mode}_d_{role}"] = np.arange(7, dtype=float) * (23. + match)
                    frame[f"{mode}_incoming_move_{role}"] = np.where(frame.stroke_no.ge(2), 10., 0.)
            parts.append(frame)
        return pd.concat(parts, ignore_index=True)

    def test_no_load_columns_preserve_the_exact_nonhistory_terms(self):
        x = self.contacts()
        transformer = features.fit_features(x, {"m0": 0, "m1": 1, "m2": 2})
        blocks, _ = transformer.transform(x, crossfit=True)
        for model, no_load in features.ABLATIONS.items():
            with self.subTest(model=model):
                kept = blocks[model].loc[:, [col for col in blocks[model] if "_history" not in col]]
                assert_frame_equal(kept, blocks[no_load])
                self.assertTrue(np.isfinite(blocks[model].to_numpy()).all())

    def test_current_work_is_visible_to_the_boundary_but_not_prior_only_states(self):
        x = self.contacts()
        transformer = features.fit_features(x, {"m0": 0, "m1": 1, "m2": 2})
        original, _ = transformer.transform(x)
        changed = x.copy()
        changed.loc[4, "m3_d_a"] += 15.
        altered, _ = transformer.transform(changed)
        for name in features.CANDIDATES[1:]:
            np.testing.assert_allclose(original[name].loc[4], altered[name].loc[4])
        self.assertNotEqual(original["published_boundary"].loc[4, "actor_history_m3"],
                            altered["published_boundary"].loc[4, "actor_history_m3"])
        for name in features.CANDIDATES:
            assert_frame_equal(original[name].iloc[:4], altered[name].iloc[:4])

    def test_equal_pulses_remain_equal_after_an_unobserved_internal_gap(self):
        x = self.contacts().loc[lambda rows: rows.match_id.eq("m0")].copy()
        x.loc[2, "a_x"] = 20.
        tasks = features.ContactTasks(x)
        _, work, _ = features.work_inputs(tasks)
        unit = work.transpose(0, 2, 1) / features.BUDGETS
        outputs, _, _ = features.dynamic_states(
            tasks, np.zeros(tasks.readout.shape), unit, np.ones((len(x), 2)), np.full(len(x), .1),
        )
        eligible = tasks.feature_eligible().to_numpy()
        self.assertEqual(x.loc[eligible, "stroke_no"].tolist(), [5, 6, 7])
        for name, curve in outputs.items():
            with self.subTest(model=name):
                np.testing.assert_allclose(curve[eligible, :, 0], curve[eligible, :, 1])


if __name__ == "__main__":
    unittest.main()
