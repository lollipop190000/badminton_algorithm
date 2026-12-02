"""Timing and exact paired-control checks for the completed pose histories."""

import unittest

import numpy as np
import pandas as pd

from pose_state import state_arrays


class RecoveryStateTest(unittest.TestCase):
    @staticmethod
    def events():
        return pd.DataFrame({
            "z": [np.nan, 1.5, np.nan, np.nan, np.nan], "amplitude": [.1] * 5,
            "censored": [0.] * 5, "quality": [.9] * 5, "reference_count": [10.] * 5,
        })

    def test_strict_release_boundary(self):
        arrays = np.array([70, 100, 121, 122, 160])
        starts = np.array([True, False, False, False, False])
        actor = np.array([1, 0, 1, 0, 1])
        q = np.full((5, 2), 2.)
        got = state_arrays(arrays, starts, actor, q, q / 2, self.events())
        np.testing.assert_array_equal(got["mature_count"][:3], np.zeros((3, 2)))
        self.assertEqual(got["mature_count"][3, 0], 1.)
        self.assertGreater(got["history_contrast"][3, 0], 0.)
        self.assertEqual(got["history_contrast"][3, 1], 0.)

    def test_identical_work_replacement_makes_exact_zero_new_column(self):
        frames = np.array([70, 100, 121, 122, 160])
        starts = np.array([True, False, False, False, False])
        actor = np.array([1, 0, 1, 0, 1])
        work = np.full((5, 2), 2.)
        got = state_arrays(frames, starts, actor, work, work, self.events())
        self.assertTrue((got["history_contrast"] == 0.).all())
        self.assertGreater(got["expectation_interaction"][3, 0], 0.)

    def test_broken_observation_segment_discards_unreleased_history(self):
        frames = np.array([70, 100, 121, 122, 160])
        starts = np.array([True, False, False, True, False])
        actor = np.array([1, 0, 1, 0, 1])
        work = np.full((5, 2), 2.)
        got = state_arrays(frames, starts, actor, work, work / 2, self.events())
        self.assertTrue((got["mature_count"] == 0.).all())
        self.assertEqual(got["prior_work"][3, 0], 0.)


if __name__ == "__main__":
    unittest.main()
