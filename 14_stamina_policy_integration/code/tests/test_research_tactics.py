import unittest

import numpy as np

from src.research_frontier import nondominated
from src.research_tactics import landing_targets, placement


class ResearchTacticsTests(unittest.TestCase):
    def test_corner_targets_exclude_diagonal_and_row_wrap(self):
        self.assertEqual(set(landing_targets(0)), {1, 4})
        self.assertEqual(set(landing_targets(3)), {2, 7})

    def test_pareto_keeps_only_best_at_same_cost_and_removes_dominated_points(self):
        points = [(3., .4), (1., .3), (2., .2), (3., .5), (4., .45), (5., .6)]
        self.assertEqual(nondominated(points), [1, 3, 5])

    def test_placement_changes_focal_location_but_preserves_shot_index(self):
        change = placement(.9)
        result = change(np.array([16, 16, 16]), np.array([True, True, False]), np.array([.89, .99, .99]))
        np.testing.assert_array_equal(result, [16, 17, 16])
