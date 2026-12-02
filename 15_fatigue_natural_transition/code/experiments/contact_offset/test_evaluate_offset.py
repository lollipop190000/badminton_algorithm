"""Tests for fixed-anchor movement residuals and training group isolation."""

import json
import unittest

import numpy as np
import pandas as pd

try:
    import evaluate_offset as offset
except ModuleNotFoundError as error:
    if error.name != "evaluate_offset":
        raise
    offset = None


class ContactOffsetTest(unittest.TestCase):
    def test_constant_features_leave_the_anchor_probabilities_unchanged(self):
        self.assertIsNotNone(offset, "offset evaluator is not implemented")
        features = pd.DataFrame({"movement": [2.0] * 4})
        anchor = np.array([[.2, .1, .7], [.1, .2, .7], [.15, .15, .7], [.3, .2, .5]])
        model = offset.fit_offset(features, np.array(["L0", "W1", "C2", "L0"]), anchor)
        np.testing.assert_allclose(offset.predict_offset(model, features, anchor), anchor, atol=1e-14)

    def test_frozen_offsets_shift_the_expected_outcome_without_changing_anchor_input(self):
        self.assertIsNotNone(offset)
        features = pd.DataFrame({"movement": [-2., -2., -2., 2., 2., 2.]})
        outcomes = np.array(["L0", "L0", "L0", "W1", "W1", "W1"])
        anchor = np.repeat([[.25, .25, .5]], len(features), axis=0)
        model = json.loads(json.dumps(offset.fit_offset(features, outcomes, anchor), allow_nan=False))
        probability = offset.predict_offset(model, features, anchor)
        self.assertGreater(probability[0, 0], probability[3, 0])
        self.assertGreater(probability[3, 1], probability[0, 1])
        np.testing.assert_allclose(probability.sum(axis=1), 1)
        np.testing.assert_array_equal(anchor, np.repeat([[.25, .25, .5]], len(features), axis=0))

    def test_crossfit_anchor_for_a_group_excludes_its_labels(self):
        self.assertIsNotNone(offset)
        groups = np.repeat([f"g{i}" for i in range(10)], 3)
        features = pd.DataFrame({
            "shot": np.tile(["smash", "drop", "clear"], 10),
            "zone_cur": np.tile([1, 2, 3], 10),
            "zone_prev1": np.tile([2, 1, 3], 10),
            "zone_prev2": np.tile([3, 2, 1], 10),
        })
        truth = np.tile(["L0", "W1", "C2"], 10)
        alternate = truth.copy()
        changed = groups == "g3"
        alternate[changed] = ["W1", "L0", "W1"]
        _, first, audit = offset.fit_anchor_crossfit(features, truth, groups)
        _, second, _ = offset.fit_anchor_crossfit(features, alternate, groups)
        self.assertEqual(len(audit), 10)
        np.testing.assert_allclose(first[changed], second[changed], atol=1e-14)
        self.assertGreater(np.max(np.abs(first[~changed] - second[~changed])), 1e-6)

    def test_bilateral_centering_does_not_condition_on_the_observed_event(self):
        features = pd.DataFrame({
            "actor": [-1., -2., 0., 0., 1., 2.], "receiver": [-8., -8., 1., 2., 3., 4.],
        })
        outcomes = np.array(["L0", "L0", "W1", "W1", "C2", "C2"])
        anchor = np.repeat([[.2, .2, .6]], len(features), axis=0)
        frozen = offset.fit_bilateral_offset(features, outcomes, anchor, ["actor"], ["receiver"])
        self.assertEqual(frozen["reception"]["center"], [-1.])
        np.testing.assert_allclose(offset.predict_offset(frozen, features, anchor).sum(axis=1), 1)


if __name__ == "__main__":
    unittest.main()
