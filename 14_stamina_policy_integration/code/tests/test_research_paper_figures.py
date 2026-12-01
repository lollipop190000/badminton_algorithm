import unittest

import pandas as pd

from matplotlib import pyplot as plt
from matplotlib.transforms import Bbox

from src.research_paper_figures import budget_gap_grid, path_error, rally_state, set_style


class ManuscriptFigureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(plt.rc_context())
        set_style()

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


    def test_distance_label_clears_the_dashed_path(self):
        metrics = pd.DataFrame([
            dict(model_id='straight_ridge_0.0', selected=False, mae=.45, rmse=.69),
            dict(model_id='gamma', selected=True, mae=.27, rmse=.41),
        ])
        fig = path_error(metrics)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        ax = fig.axes[0]
        dashed = next(line for line in ax.lines if line.get_linestyle() == '--')
        label = next(text for text in ax.texts if text.get_text().startswith('Straight distance'))
        area = label.get_window_extent(fig.canvas.get_renderer())
        clearance = fig.dpi / 72
        area = Bbox.from_extents(area.x0 - clearance, area.y0 - clearance,
                                 area.x1 + clearance, area.y1 + clearance)
        display_path = dashed.get_transform().transform_path(dashed.get_path())
        self.assertFalse(display_path.intersects_bbox(area, filled=False))

    def test_state_transition_arrow_clears_row_heading(self):
        fig = rally_state()
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        ax = fig.axes[1]
        renderer = fig.canvas.get_renderer()
        headings = [text.get_window_extent(renderer) for text in ax.texts
                    if text.get_text().startswith('Before shot')]
        arrows = [text.arrow_patch for text in ax.texts if getattr(text, 'arrow_patch', None)]
        self.assertTrue(arrows)
        for arrow in arrows:
            path = arrow.get_transform().transform_path(arrow.get_path())
            for area in headings:
                if path.get_extents().overlaps(area):
                    self.assertFalse(path.intersects_bbox(area, filled=False))
