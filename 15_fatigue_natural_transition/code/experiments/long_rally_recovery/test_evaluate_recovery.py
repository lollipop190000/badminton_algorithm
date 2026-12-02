"""Test temporal source aliases and causal landmark construction."""

import unittest

import numpy as np
import pandas as pd


class LongRallyRecoveryTest(unittest.TestCase):
    def test_tournament_aliases_merge_across_sexes_and_rounds(self):
        from evaluate_recovery import canonical_tournament

        self.assertEqual(canonical_tournament("Spain"), "spain")
        self.assertEqual(canonical_tournament("Thaihot China Open"), canonical_tournament("China Open 2015"))
        self.assertEqual(canonical_tournament("Australia Open"), canonical_tournament("Australian Open 2015"))
        self.assertEqual(canonical_tournament("Dubai Super Series"), canonical_tournament("Dubai SuperSeries"))
        self.assertEqual(canonical_tournament(" BWF World Champions "), canonical_tournament("World Championships"))

    def test_landmark_ends_only_when_total_equals_current_stroke(self):
        from evaluate_recovery import landmark_rows

        source = pd.DataFrame({"next_count": [3, 4, 5, 8], "audit_row": list("abcd")})
        risk = landmark_rows(source, (4, 6))
        self.assertEqual(risk["audit_row"].tolist(), ["b", "c", "d", "d"])
        self.assertEqual(risk["stroke"].tolist(), [4, 4, 4, 6])
        self.assertEqual(risk["end"].tolist(), [True, False, False, False])
        self.assertNotIn("next_count", risk)

    def test_recovery_term_tracks_completed_work_and_not_next_result(self):
        from evaluate_recovery import design, fit_design

        rows = pd.DataFrame({
            "work_seconds": [20., 20.], "work_count": [20., 20.], "rest_seconds": [30., 60.],
            "sex": ["men", "men"], "set_number": [1, 1], "round_raw": ["Final", "Final"],
            "previous_rally_number": [3, 3], "preceding_score_a": [2, 2], "preceding_score_b": [1, 1],
            "stroke": [4, 4], "next_count": [6, 6], "end": [False, False],
        })
        state = fit_design(rows)
        original = design(rows, state)
        changed = design(rows.assign(next_count=999, end=True, POINTOUTCOME2=-42), state)
        for name in original:
            pd.testing.assert_frame_equal(original[name], changed[name])
        pd.testing.assert_frame_equal(original["B_add_U_H"].drop(columns="work_remaining"), original["B_add_U"])
        np.testing.assert_allclose(original["B_add_U_H"]["work_remaining"], np.exp([-1., -2.]))

    def test_negative_work_association_cannot_fit_the_depletion_arm(self):
        from evaluate_recovery import fit_logistic, predict_logistic

        work = pd.DataFrame({"work_remaining": np.linspace(0., 2., 100)})
        earlier_end_when_fresh = work["work_remaining"].lt(1.)
        fit = fit_logistic(work, earlier_end_when_fresh, sign_constrained=True)
        self.assertEqual(fit["coefficient"], [0.])
        np.testing.assert_allclose(predict_logistic(fit, work), .5)


if __name__ == "__main__":
    unittest.main()
