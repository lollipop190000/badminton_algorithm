from types import SimpleNamespace
import unittest

import numba
import numpy as np

from src.incoming_bellman import IncomingPolicy, solve_grid
from src.stamina_bellman import solve_value_grid
from src.stamina_bellman_validate import BoundaryExactPolicy
from src.strength_boundary import BoundaryIncomingPolicy


class StrengthBoundaryTest(unittest.TestCase):
    def setUp(self):
        threads = numba.get_num_threads()
        numba.set_num_threads(min(2, threads))
        self.addCleanup(numba.set_num_threads, threads)
        costs = np.ones((2, 1, 2, 1))
        self.kernel = SimpleNamespace(
            costs=SimpleNamespace(cost_a=costs, cost_b=costs),
            joint=np.array([[[.25, .75]], [[.25, .75]]]),
            counts=np.ones((1, 2), dtype=int),
            masks=np.array([[True, False]]),
            terminal_mass=np.full((2, 1, 2), .4), log_odds=np.zeros((2, 1, 2)),
            self_slope=np.zeros(2), opp_slope=np.zeros(2))

    def test_supported_actions_and_successor_incoming_penalty(self):
        penalty = np.array([[[.2, 0.], [.1, 0.]]])
        grid = solve_grid(self.kernel, 3., 3., penalty, intervals=2)
        policy = BoundaryIncomingPolicy(self.kernel, grid, penalty)
        # At (.6, .6) the next hit necessarily exhausts both. The only
        # supported focal action is charged by the opposing shot that led here.
        h, r = np.zeros(3, dtype=int), np.array([1, 1, 0])
        remaining = np.full(3, .6)
        np.testing.assert_allclose(policy._last_hit(h,r,remaining,remaining,np.array([0,1,0])),
                                   [.3,.4,.5], rtol=0, atol=1e-14)
        # At (1.6, 1.6) the opponent sends shot 0 or 1 as a distinct
        # candidate. After each one the focal player must pay the matching fee.
        scores = policy._scores(h[:1], np.array([0]), np.array([1.6]), np.array([1.6]), h[:1])
        np.testing.assert_allclose(scores, [[.2+.6*.3,.2+.6*.4]], rtol=0, atol=1e-14)
        raw = IncomingPolicy(self.kernel, grid, penalty)._scores(
            h[:1], np.array([0]), np.array([1.6]), np.array([1.6]), h[:1])
        self.assertGreater(np.max(np.abs(raw-scores)), 1e-3)

    def test_zero_scores_and_swapped_actions_match_historical_boundary_policy(self):
        penalty = np.zeros((1,2,2))
        grid = solve_grid(self.kernel, 2., 3., penalty, intervals=2)
        original = solve_value_grid(self.kernel, 2., 3., intervals=2)
        reference = BoundaryExactPolicy(self.kernel, original)
        h = np.zeros(3, dtype=int)
        ra, rb = np.array([1.,1.6,2.]), np.array([1.,1.7,3.])
        incoming = np.array([1,0,1])
        for r in (h,1+h):
            policy = BoundaryIncomingPolicy(self.kernel, grid, penalty)
            np.testing.assert_allclose(policy._scores(h,r,ra,rb,incoming),reference.action_values(h,r,ra,rb),
                                       rtol=0,atol=1e-14)
        for focal,a,b in ((1,ra,rb),(0,rb,ra)):
            policy = BoundaryIncomingPolicy(self.kernel, grid, penalty, focal)
            np.testing.assert_array_equal(policy.choose(h,focal,a,b,incoming), reference(h,1+h,ra,rb,None))
