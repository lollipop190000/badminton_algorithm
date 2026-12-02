"""Checks for joint endpoint/time donors and capacity interaction arithmetic."""

import unittest

import numpy as np
import pandas as pd

try:
    import challenge_features as challenge
except ModuleNotFoundError as error:
    if error.name != "challenge_features":
        raise
    challenge = None


class JointChallengeTest(unittest.TestCase):
    def test_joint_bank_preserves_pairs_and_uses_the_parent_for_unknown_context(self):
        self.assertIsNotNone(challenge, "challenge features are not implemented")
        donors = pd.DataFrame({
            "family": ["overhead", "overhead", "flat"], "actor_cell": [4, 4, 0],
            "receiver_depth": [1, 1, 0], "target_x": [-1.5, -1.6, 1.5],
            "target_y": [1., 1.2, 6.], "duration": [.35, .45, 1.4],
        })
        bank = challenge.fit_joint_bank(donors)
        query = pd.DataFrame({"family": ["unseen"], "actor_cell": [2], "receiver_depth": [2]})
        weights, atoms = challenge.joint_weights(query, bank)
        seen = weights[0] > 0
        self.assertEqual(int(seen.sum()), 2)
        np.testing.assert_allclose(weights[0, seen], [2/3, 1/3])
        np.testing.assert_allclose(atoms[seen], [[-1.55, 1.1, .4], [1.5, 6., 1.4]])

    def test_excess_demand_is_zero_at_healthy_capacity_and_grows_with_dose(self):
        self.assertIsNotNone(challenge)
        nominal = challenge.shortfall(np.array([1.]), np.array([2.]), np.array([3.]))
        fatigued = challenge.shortfall(np.array([1.]), np.array([2.]), np.array([2.]))
        self.assertGreater(fatigued[0], nominal[0])
        self.assertAlmostEqual(challenge.shortfall(np.array([1.]), np.array([2.]), np.array([2.]))[0], .5)


class ProspectiveFeaturesTest(unittest.TestCase):
    @staticmethod
    def example(matches):
        rng = np.random.default_rng(713)
        rows = []
        for match in matches:
            time = 10.
            for rally in range(1, 7):
                time += 12.
                names = (f"A_{match}", f"B_{match}")
                points = np.array([[-.2, 3.], [.2, 3.]], dtype=float)
                for stroke in range(1, 8):
                    time += .50 + .20 * rng.random()
                    if stroke > 1:
                        points += rng.uniform(-.6, .6, (2, 2))
                        points[:, 0] = np.clip(points[:, 0], -2.5, 2.5)
                        points[:, 1] = np.clip(points[:, 1], .2, 6.5)
                    rows.append({
                        "match_id": match, "set_id": 1, "rally_id": rally, "rally_ord": rally,
                        "stroke_no": stroke, "time": time, "actor_a": stroke % 2 == 1,
                        "shot": ["serve", "smash", "drive", "drop", "hairpin"][((stroke - 1) % 5)],
                        "player_a": names[0], "player_b": names[1], "history_valid": True,
                        "rally_link": stroke == 1 and rally > 1,
                        "a_x": points[0, 0], "a_y": points[0, 1],
                        "b_x": points[1, 0], "b_y": points[1, 1],
                    })
        return pd.DataFrame(rows)

    @classmethod
    def setUpClass(cls):
        cls.train = cls.example(("m1", "m2", "m3", "m4", "m5"))
        cls.folds = dict(zip(("m1", "m2", "m3", "m4", "m5"), range(5)))
        cls.fit = challenge.fit_features(cls.train, group_folds=cls.folds)
        cls.test = cls.example(("never-trained",))

    def test_frozen_future_inputs_cannot_change_current_forecasts(self):
        required = self.test.index[:5]
        original, audit = self.fit.materials(self.test)
        altered = self.test.assign(event=2, hypothetical_future_target_x=999.)
        altered.loc[5:, "time"] *= 7.
        altered.loc[5:, "b_x"] = 1.5
        altered.loc[5:, "shot"] = "drop"
        retested, after = self.fit.materials(altered)
        for name in original:
            pd.testing.assert_frame_equal(original[name].loc[required], retested[name].loc[required])
        pd.testing.assert_frame_equal(audit.loc[required], after.loc[required])

    def test_fold_held_match_cannot_define_its_own_donors_or_motion_reference(self):
        match = self.train["match_id"].eq("m1")
        tampered = self.train.copy()
        tampered.loc[match, "a_x"] += .7
        updated = challenge.fit_features(tampered, group_folds=self.folds)
        self.assertEqual(self.fit.fold_references[0], updated.fold_references[0])
        self.assertNotEqual(self.fit.train_all["bank"], updated.train_all["bank"])

    def test_exact_ablations_and_json_inference(self):
        import json

        blocks = self.fit.transform(self.test)
        rebuilt = challenge.ChallengeTransformer.from_state(json.loads(json.dumps(self.fit.to_state())))
        reproduced = rebuilt.transform(self.test)
        for name in challenge.CANDIDATES:
            expected = blocks[name].drop(columns=list(challenge.HISTORY_COLUMNS))
            pd.testing.assert_frame_equal(expected, blocks[challenge.ABLATIONS[name]])
            pd.testing.assert_frame_equal(blocks[name], reproduced[name])
            self.assertTrue(np.isfinite(blocks[name]).all(axis=None))
        self.assertEqual(challenge.CANDIDATES[-1], challenge.PRIMARY)

    def test_current_work_is_booked_only_for_following_contact(self):
        a = challenge.ChallengeTasks(self.test)
        altered = self.test.copy()
        altered.loc[3, "a_x"] += .2
        b = challenge.ChallengeTasks(altered)
        typical_a = challenge.typical_effort(a, self.fit.train_all["effort"])
        typical_b = challenge.typical_effort(b, self.fit.train_all["effort"])
        x, _, _ = challenge.exposure_history(a, typical_a, self.fit.train_all["q50"])
        y, _, _ = challenge.exposure_history(b, typical_b, self.fit.train_all["q50"])
        self.assertGreater(abs(a.work[3, 0] - b.work[3, 0]), 1e-10)
        np.testing.assert_allclose(x[:4], y[:4])
        self.assertNotEqual(x[4, 0, 0], y[4, 0, 0])

    def test_first_contact_after_unknown_break_never_carries_work(self):
        altered = self.test.copy()
        altered.loc[altered["rally_ord"].eq(2), "rally_link"] = False
        _, audit = self.fit.materials(altered)
        entry = altered.index[(altered["rally_ord"].eq(2) & altered["stroke_no"].eq(1))][0]
        self.assertEqual(audit.loc[entry, "actor_prior_work_fraction"], 0.)
        self.assertEqual(audit.loc[entry, "receiver_prior_work_fraction"], 0.)

    def test_physical_identity_role_swap_preserves_prediction(self):
        flipped = self.test.copy()
        flipped["actor_a"] = ~flipped["actor_a"]
        for left, right in (("a_x", "b_x"), ("a_y", "b_y"), ("player_a", "player_b")):
            flipped[[left, right]] = self.test[[right, left]].to_numpy()
        prior, prior_audit = self.fit.materials(self.test)
        changed, changed_audit = self.fit.materials(flipped)
        for name in prior:
            pd.testing.assert_frame_equal(prior[name], changed[name])
        pd.testing.assert_frame_equal(prior_audit, changed_audit)

    def test_same_work_equal_doses_and_zero_kappa_zero_capacity_penalty(self):
        from copy import deepcopy

        tasks = challenge.ChallengeTasks(self.test)
        q50 = self.fit.train_all["q50"]
        dose, _, _ = challenge.exposure_history(tasks, tasks.work, q50)
        np.testing.assert_allclose(dose[..., 0], dose[..., 1])
        reference = deepcopy(self.fit.train_all)
        for table in reference["capacity"].values():
            table["high"] = table["low"]
        x = challenge.ChallengeTransformer.from_state(reference).transform(self.test)
        for name in challenge.CANDIDATES:
            if name == "loaded_smash_execution":
                continue
            np.testing.assert_allclose(x[name][list(challenge.HISTORY_COLUMNS)], 0.)


if __name__ == "__main__":
    unittest.main()
