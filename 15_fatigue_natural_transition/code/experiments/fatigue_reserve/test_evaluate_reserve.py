"""Behavioral checks for grouped no-history anchors and absolute calibration."""

import unittest

import numpy as np
import pandas as pd

try:
    import evaluate_reserve as reserve
except ModuleNotFoundError as error:
    if error.name != "evaluate_reserve":
        raise
    reserve = None


class ReserveEvaluationTest(unittest.TestCase):
    def test_a_held_match_cannot_fit_its_own_instantaneous_anchor(self):
        self.assertIsNotNone(reserve, "reserve evaluator is not implemented")
        groups = np.repeat([f"match-{i}" for i in range(10)], 3)
        base = pd.DataFrame({"current_kind": ["s", "p", "r"] * 10,
                             "instant_demand": np.tile([.3, .6, 1.], 10)})
        outcomes = np.tile(["L0", "W1", "C2"], 10)
        held = groups == "match-4"
        variant = outcomes.copy()
        variant[held] = ["W1", "C2", "C2"]
        _, first, audit = reserve.fit_instant_anchor(base, outcomes, groups)
        _, second, _ = reserve.fit_instant_anchor(base, variant, groups)
        self.assertEqual(len(audit), 10)
        np.testing.assert_allclose(first[held], second[held], atol=1e-14)
        self.assertGreater(np.max(np.abs(first[~held] - second[~held])), 1e-6)

    def test_calibration_keeps_certainty_in_the_last_bin_and_counts_cases(self):
        self.assertIsNotNone(reserve)
        events = np.array(["L0", "W1", "C2", "C2"])
        probabilities = np.array([[1.,0.,0.],[.6,.4,0.],[.1,.1,.8],[0.,0.,1.]])
        summary, bins = reserve.calibration("fixture", "model", events, probabilities)
        loss = next(row for row in summary if row["event"] == "L0")
        self.assertEqual(loss["strokes"], 4)
        self.assertAlmostEqual(loss["observed_frequency"], .25)
        self.assertAlmostEqual(loss["mean_probability"], .425)
        self.assertAlmostEqual(loss["ece"], .175)
        certainty = next(row for row in bins if row["event"] == "L0" and row["bin_lower"] == .9)
        self.assertEqual(certainty["strokes"], 1)
        self.assertEqual(certainty["observed_frequency"], 1.)

    def test_historical_dose_cannot_fit_a_negative_effect(self):
        self.assertIsNotNone(reserve)
        frame = pd.DataFrame({"opportunity": [1.] * 6, "dose": [-3., -2., -1., 1., 2., 3.]})
        probability = np.full(len(frame), 0.5)
        reversed_events = np.array([True, True, True, False, False, False])
        constrained = reserve.fit_head(frame, reversed_events, probability, nonnegative=("dose",))
        self.assertEqual(constrained["coefficient"][1], 0)
        np.testing.assert_allclose(reserve.predict_head(constrained, frame, probability), 0.5)
        aligned = reserve.fit_head(frame, ~reversed_events, probability, nonnegative=("dose",))
        self.assertGreater(aligned["coefficient"][1], 0)


if __name__ == "__main__":
    unittest.main()
