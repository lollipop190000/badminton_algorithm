import unittest

import numpy as np

from logged import score_policy


class LoggedPolicyTest(unittest.TestCase):
    def test_dr_corrects_only_the_logged_recommended_shot(self):
        propensities = np.array([[.25, .75], [.5, .5]])
        predictions = np.array([[.4, .5], [.2, .7]])
        result = score_policy(np.array([1., 1.]), np.array([0, 0]), np.array([0, 1]),
                              propensities, predictions)
        np.testing.assert_allclose(result['direct'], [.4, .7])
        np.testing.assert_allclose(result['weight'], [4., 0.])
        np.testing.assert_allclose(result['dr'], [2.8, .7])

    def test_a_clipped_likelihood_ratio_caps_the_correction(self):
        result = score_policy(np.array([0.]), np.array([0]), np.array([0]),
                              np.array([[.01, .99]]), np.array([[.8, .2]]), clip=10.)
        np.testing.assert_allclose(result['dr'], [-7.2])
