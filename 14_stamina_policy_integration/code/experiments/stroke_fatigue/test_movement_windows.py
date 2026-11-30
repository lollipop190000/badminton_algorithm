import unittest

import numpy as np


class MovementWindowTests(unittest.TestCase):
    def test_window_ends_before_immediate_interval_and_prorates_lower_boundary(self):
        from compare_movement_windows import window_distance

        times = np.array([0., 2., 3., 5., 6., 8.])
        incoming = np.array([0., 2., 3., 5., 40., 50.])
        np.testing.assert_allclose(window_distance(times, incoming, 2.), [0, 0, 2, 4, 5, 42.5])
        incoming[4:] = [900, 1000]
        self.assertEqual(window_distance(times, incoming, 2.)[4], 5.)
