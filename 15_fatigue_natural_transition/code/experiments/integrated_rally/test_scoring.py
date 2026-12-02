import unittest

import numpy as np
import pandas as pd

from rally_scores import length_scores, metrics, paired, score
from serve_forecast import forecast_at_service


class ScoringTest(unittest.TestCase):
    def test_crps_counts_far_tail_and_orders_correct_winner(self):
        self.assertEqual(length_scores([0, 1], 4), (3., 1.))
        self.assertEqual(length_scores([0, .5, .5], 2), (.25, 1.5))
        t = pd.DataFrame([{"match_id": "a", "set_id": 1, "rally_id": "x", "remaining": 1, "actual_win_a": 1},
                          {"match_id": "b", "set_id": 1, "rally_id": "z", "remaining": 3, "actual_win_a": 0}])
        forecasts = t.iloc[:, :3].assign(model="a", p_a_win=[.9, .1], remaining_pmf=[[0, 1], [0, 0, 0, 1]])
        worse = forecasts.assign(model="b", p_a_win=.5, remaining_pmf=[[0, 0, 1], [0, 0, 1]])
        s = score(pd.concat([forecasts, worse]), t)
        self.assertAlmostEqual(metrics(s).set_index("model").at["a", "brier"], .01)
        self.assertTrue((paired(s, ["a"], ["b"], draws=100).upper < 0).all())

    def test_service_integrates_short_and_long_without_target_information(self):
        train = pd.DataFrame({"match_id": ["t"]*4, "set_id": [1]*4, "rally_id": list("abcd"),
                              "server": ["A"]*4, "server_a": [True]*4,
                              "remaining": [2, 2, 7, 6], "actual_win_a": [1, 1, 1, 1]})
        bank = train.iloc[2:].assign(bank_weight=1.)
        simulation = bank[["match_id", "set_id", "rally_id"]].assign(
            model="fake", p_a_win=0., remaining_pmf=[[0, 1], [0, 1]])
        starts = pd.DataFrame({"match_id": ["held","held"], "set_id":[1,1], "rally_id":["u","v"],
                               "server":["A","A"], "server_a":[True,False]})
        result = forecast_at_service(bank, simulation, starts, train)
        np.testing.assert_allclose(result.p_a_win, .5)
        np.testing.assert_allclose(result.remaining_pmf.iloc[0], [0,0,.5,0,.5])
        result2 = forecast_at_service(bank, simulation.assign(p_a_win=1.), starts, train)
        np.testing.assert_allclose(result2.p_a_win, [1., 0.])
