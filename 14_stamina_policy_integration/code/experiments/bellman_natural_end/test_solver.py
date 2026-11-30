import unittest

import numpy as np
from scipy.special import expit

from solver import load_values


class LoadValuesTest(unittest.TestCase):
    def test_natural_rally_continues_at_the_load_cap(self):
        terminal = np.full((2, 1, 1), .5)
        odds = np.zeros_like(terminal)
        slopes = np.array([.2])
        one = np.ones(2)
        edges = (np.arange(3), np.zeros(2, int), np.array([1, 0]), one, one, one,
                 np.ones(2, int), np.ones(2, int), np.zeros(2), np.zeros(2))
        values, residual = load_values(terminal, odds, slopes, slopes * 0, edges, 2., 2, 1)
        # At the cap, A's natural wins are .5*sigmoid(-.4) on its own
        # turn and .5*sigmoid(.4) on B's. They alternate until natural end.
        expected = (.5 * expit(-.4) + .25 * expit(.4)) / .75
        self.assertAlmostEqual(values[0, 0, 1, 0], expected, places=9)
        self.assertLess(residual, 1e-10)


if __name__ == '__main__':
    unittest.main()
