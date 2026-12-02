"""Test held-participant and chronological prediction boundaries."""

import unittest

import numpy as np


def fixture():
    rng = np.random.default_rng(251)
    baseline = rng.uniform(10, 20, (8, 1, 2))
    decline = rng.uniform(.5, 1.9, (8, 1, 2))
    noise = rng.normal(0., .03, (8, 4, 2))
    return baseline - decline * np.arange(4)[None, :, None] + noise


class LaboratoryForecastTest(unittest.TestCase):
    def test_held_current_and_future_performance_cannot_change_current_prediction(self):
        from evaluate_lab import forecast

        observations = fixture()
        before, fits = forecast(observations)
        changed = observations.copy()
        changed[0, 2:] += 100
        after, new_fits = forecast(changed)
        for key, values in before.items():
            np.testing.assert_allclose(values[0, :2], after[key][0, :2])
        self.assertEqual(fits[0], new_fits[0])

    def test_baseline_and_stage_controls_use_only_other_athletes(self):
        from evaluate_lab import forecast

        y = fixture()
        prediction, _ = forecast(y)
        np.testing.assert_allclose(prediction["rested"], np.repeat(y[:, [0], :], 3, axis=1))
        np.testing.assert_allclose(prediction["scheduled"][0], y[0, 0] + (y[1:, 1:] - y[1:, [0]]).mean(axis=0))

    def test_bounded_capacity_only_reduces_matched_history_forecast(self):
        from evaluate_lab import forecast

        predictions, _ = forecast(fixture())
        self.assertTrue(np.less_equal(predictions["bounded_capacity"], predictions["scheduled_prior"]).all())
        np.testing.assert_allclose(predictions["bounded_capacity"][:, 0], predictions["scheduled_prior"][:, 0])


if __name__ == "__main__":
    unittest.main()
