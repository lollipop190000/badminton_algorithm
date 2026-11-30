import unittest

import pandas as pd

from src.research_paper_figures import budget_gap_grid


class ManuscriptFigureTests(unittest.TestCase):
    def test_budget_grid_aligns_each_players_budget_to_the_focal_role(self):
        rows = []
        for own in (25, 50, 75, 90):
            for other in (25, 50, 75, 90):
                common = dict(model='M0_v2', cohort='domain', environment='C',
                              policy='bellman53', comparator='updated_mean')
                rows.append(dict(**common, focal='A', qa=own, qb=other, difference=own/1000))
                rows.append(dict(**common, focal='B', qa=other, qb=own, difference=other/1000))
        result = budget_gap_grid(pd.DataFrame(rows), 'M0_v2')
        self.assertAlmostEqual(result.loc[25, 90], 5.75)
        self.assertAlmostEqual(result.loc[75, 75], 7.5)
