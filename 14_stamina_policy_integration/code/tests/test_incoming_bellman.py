from types import SimpleNamespace
import unittest

import numba
import numpy as np

from src.incoming_bellman import IncomingPolicy, sampled_residual, solve_grid
from src.stamina_bellman import solve_value_grid


def kernel_for_test(cost=.6):
    shot_shape = (2, 1, 2)
    cell_shape = (*shot_shape, 1)
    return SimpleNamespace(
        costs=SimpleNamespace(cost_a=np.full(cell_shape, cost), cost_b=np.full(cell_shape, cost)),
        joint=np.array([[[.2, .8]], [[.2, .8]]]),
        masks=np.ones((1, 2), dtype=bool), counts=np.ones((1, 2), dtype=int),
        terminal_mass=np.full(shot_shape, .4), log_odds=np.zeros(shot_shape),
        self_slope=np.zeros(2), opp_slope=np.zeros(2))


class IncomingBellmanTest(unittest.TestCase):
    def setUp(self):
        count = numba.get_num_threads()
        numba.set_num_threads(min(2, count))
        self.addCleanup(numba.set_num_threads, count)

    def test_zero_penalty_recovers_original_grid_at_every_node(self):
        kernel = kernel_for_test()
        original = solve_value_grid(kernel, 2., 3., intervals=(3, 4))
        penalty = np.zeros((1, 2, 2))
        grid = solve_grid(kernel, 2., 3., penalty, intervals=(3, 4))
        for plane, turn in ((0, 1), (1, 1), (2, 0)):
            np.testing.assert_allclose(grid.base.values[:, :, plane], original.values[:, :, turn], rtol=0, atol=1e-10)
        self.assertLess(sampled_residual(kernel, grid, penalty, 7), 1e-10)

    def test_future_penalty_weighted_by_opponents_outgoing_shot(self):
        kernel = kernel_for_test(cost=1.)
        # With only shot zero supported, it costs .2 after shot zero and .1
        # after shot one. At (1,1), all continuing shots exhaust both players.
        kernel.masks[0, 1] = False
        penalty = np.array([[[.2, 0.], [.1, 0.]]])
        grid = solve_grid(kernel, 3., 3., penalty, intervals=3)
        self.assertAlmostEqual(grid.query(0, True, 0, 1., 1.), .3)
        self.assertAlmostEqual(grid.query(0, True, 1, 1., 1.), .4)
        next_opp = .2 + .6 * (.2 * .3 + .8 * .4)
        self.assertAlmostEqual(grid.query(0, False, 0, 2., 2.), next_opp)
        self.assertAlmostEqual(grid.query(0, True, 1, 3., 3.), .2 + .6 * next_opp - .1)
        self.assertLess(sampled_residual(kernel, grid, penalty, 31), 1e-10)

    def test_incoming_changes_action_and_exchanged_budgets(self):
        kernel = kernel_for_test()
        penalty = np.array([[[0., .25], [.25, 0.]]])
        grid = solve_grid(kernel, 2., 3., penalty, intervals=(3, 4))
        for focal, a, b in ((1, 2., 3.), (0, 3., 2.)):
            policy = IncomingPolicy(kernel, grid, penalty, focal)
            np.testing.assert_array_equal(policy.choose([0, 0], focal, a, b, [0, 1]), [0, 1])
            with self.assertRaises(ValueError):
                policy.choose([0], focal, a, b, [-1])

    def test_opponent_responds_to_our_previous_shot_with_profile_support(self):
        kernel = kernel_for_test(cost=1.)
        kernel.joint[0, 0] = [1., 0.]
        kernel.masks[0, 1] = False
        penalty = np.array([[[.2, 0.], [.1, 0.]]])
        profile = np.array([[[1., 0.], [0., 1.]]])
        grid = solve_grid(kernel, 3., 3., penalty, intervals=3, opponent_joint=profile)
        np.testing.assert_allclose(grid.query(0, False, [0, 1], 2., 2.), [.38, .44])
        self.assertAlmostEqual(grid.query(0, True, 1, 3., 3.), .2 + .6 * .38 - .1)
        self.assertLess(sampled_residual(kernel, grid, penalty, 31, opponent_joint=profile), 1e-10)

    def test_zone_only_requires_no_incoming_plane_and_full_action_mask(self):
        kernel = kernel_for_test()
        penalty = np.array([[[.1, 0.]]])
        grid = solve_grid(kernel, 2., 3., penalty, intervals=(3, 4))
        self.assertEqual(grid.base.values.shape[2], 2)
        policy = IncomingPolicy(kernel, grid, penalty)
        np.testing.assert_array_equal(policy.choose([0, 0], 1, 2., 3., [0, 1]), [1, 1])
        self.assertLess(sampled_residual(kernel, grid, penalty, 11), 1e-10)
