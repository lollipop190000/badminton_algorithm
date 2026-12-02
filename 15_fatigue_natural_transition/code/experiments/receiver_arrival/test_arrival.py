import unittest
import numpy as np

from run_arrival import arrival_time


class ArrivalTimeTests(unittest.TestCase):
    def test_reverse_then_accelerate(self):
        distance = np.array([[2., 0.]] * 3)
        velocity = np.array([[2., 0.], [0., 0.], [-2., 0.]])
        time = arrival_time(distance, velocity, 6.)
        self.assertTrue(np.all(np.diff(time) > 0.))
        np.testing.assert_allclose(velocity[:, 0] * time + 3. * time**2, 2.)

    def test_speed_cap_and_reduced_acceleration(self):
        distance = np.array([[9., 0.], [0., 0.]])
        velocity = np.zeros_like(distance)
        np.testing.assert_allclose(arrival_time(distance, velocity, 6.), [2., 0.])
        self.assertGreater(arrival_time(distance, velocity, 3.)[0], 2.)
