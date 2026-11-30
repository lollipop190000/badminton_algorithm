import unittest

import numpy as np
import pandas as pd


class PriorMovementTests(unittest.TestCase):
    def test_two_earlier_intervals_stay_with_the_correct_players_and_rally(self):
        from compare_prior_movement import earlier_distance

        strokes = pd.DataFrame({
            "match_id": [1] * 6,
            "set_id": [1] * 6,
            "rally_id": [1, 1, 1, 1, 1, 2],
            "stroke_no": [1, 2, 3, 4, 5, 1],
            "frame_num": [0, 30, 60, 90, 120, 300],
            "fps": [30] * 6,
            "hitter": ["A", "B", "A", "B", "A", "A"],
            "player_movement_distance": [0, 1, 2, 3, 50, 0],
            "opponent_movement_distance": [0, 4, 5, 6, 60, 0],
        })
        measured = earlier_distance(strokes)
        np.testing.assert_allclose(np.expm1(measured.earlier_dist_actor), [0, 0, 1, 9, 5, 0])
        np.testing.assert_allclose(np.expm1(measured.earlier_dist_receiver), [0, 0, 4, 3, 11, 0])

    def test_smash_error_probability_combines_net_and_out(self):
        from compare_prior_movement import smash_error

        strokes = pd.DataFrame({"cause": [0, 3, 4, 5],
                                "p_net_loss": [.02, .2, .05, .3],
                                "p_out_loss": [.03, .05, .5, .1]})
        event, probability = smash_error(strokes)
        np.testing.assert_array_equal(event, [False, True, True, False])
        np.testing.assert_allclose(probability, [.05, .25, .55, .4])
