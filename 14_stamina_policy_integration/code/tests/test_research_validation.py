import unittest

import numpy as np

from src.research_validation import categorical_scores, terminal_value


class ResearchValidationTests(unittest.TestCase):
    def test_score_uses_probability_of_observed_class(self):
        log_loss, brier = categorical_scores(np.array([[.8, .2], [.25, .75]]), np.array([0, 1]))
        self.assertAlmostEqual(log_loss, -np.log(.8 * .75) / 2)
        self.assertAlmostEqual(brier, (.08 + .125) / 2)

    def test_simultaneous_exhaustion_counts_as_half(self):
        self.assertAlmostEqual(terminal_value(.2, .3, .1), .55)
