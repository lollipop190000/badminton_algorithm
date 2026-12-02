"""Matched fatigue and tactical comparisons."""

import unittest

import numpy as np
import pandas as pd


class FatigueContextTest(unittest.TestCase):
    def test_factorial_arms_change_only_the_registered_terms(self):
        from evaluate_context import ARMS, arm_features, role_columns

        common = pd.DataFrame({"clock": [1., 2.], "actor_opportunity": [.1, .3],
                               "receiver_opportunity": [.2, .4]})
        tactics = pd.DataFrame({"tactical_pressure": [.2, .8]})
        dose = pd.DataFrame({"actor_history": [.3, .5], "receiver_history": [.4, .7]})
        frames = arm_features(common, tactics, dose)
        self.assertEqual(tuple(frames), ARMS)
        pd.testing.assert_frame_equal(frames["tactics_dose"].drop(columns=list(dose)), frames["tactics"])
        pd.testing.assert_frame_equal(frames["tactics_dose"].drop(columns=list(tactics)), frames["dose"])
        pd.testing.assert_frame_equal(frames["context"], common)
        actor, responder = role_columns(frames["tactics_dose"])
        self.assertIn("tactical_pressure", actor)
        self.assertIn("tactical_pressure", responder)
        self.assertNotIn("receiver_history", actor)
        self.assertNotIn("actor_history", responder)

    def test_base_categories_are_frozen_on_train(self):
        from evaluate_context import encode_base

        first = pd.DataFrame({"shot": ["serve", "clear"], "work": [.1, .3]})
        second = pd.DataFrame({"shot": ["new", "clear"], "work": [.2, .4]})
        train = encode_base(first)
        future = encode_base(second, train.columns)
        self.assertListEqual(list(train), list(future))
        self.assertEqual(future.loc[0, "work"], .2)
        self.assertFalse(future.loc[0, [c for c in future if c.startswith("shot_")]].any())

    def test_interaction_on_per_contact_losses(self):
        from evaluate_context import interaction_losses

        values = {"context": [1., 2.], "tactics": [.9, 1.5],
                  "dose": [.8, 1.7], "tactics_dose": [.5, 1.4]}
        losses = {arm: {"nll": np.array(loss)} for arm, loss in values.items()}
        np.testing.assert_allclose(interaction_losses(losses, "nll"), [-.2, .2], atol=1e-12)

    def test_measured_endpoint_work_is_role_correct_and_uses_no_future_positions(self):
        from evaluate_context import MeasuredTransformer, reserve
        from test_reserve_features import contacts

        x = contacts()
        reference = reserve.fit_features(x)
        x = x.loc[:5].copy()
        original = MeasuredTransformer(reference, x).dose_diagnostics(x)
        changed = x.copy()
        changed.loc[4:, ["a_x", "b_x"]] = 200.
        future = MeasuredTransformer(reference, changed).dose_diagnostics(changed)
        pd.testing.assert_frame_equal(original.loc[:3], future.loc[:3])
        a = np.hypot(.4, .2)
        b = np.hypot(.25, .35)
        # Row 1 is hitter B; receiver A. Each first completed contact gap is one second.
        self.assertAlmostEqual(original.loc[1, "actor_current_work"], b / 2 + .5 * (b / 3)**2)
        self.assertAlmostEqual(original.loc[1, "receiver_current_work"], a / 2 + .5 * (a / 3)**2)


if __name__ == "__main__":
    unittest.main()
