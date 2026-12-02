"""Checks that contact-zone comparisons keep dyads intact."""

import unittest

import numpy as np
import pandas as pd

try:
    import evaluate_contact_zone as contact
except ModuleNotFoundError as error:
    if error.name != "evaluate_contact_zone":
        raise
    contact = None


class ContactZoneEvaluationTest(unittest.TestCase):
    def test_grouping_preserves_contacts_from_different_videos_of_the_same_dyad(self):
        self.assertIsNotNone(contact, "the contact-zone evaluator is not implemented")
        scores = pd.DataFrame({
            "match_id": ["long-1", "long-2", "long-2", "short-1"],
            "group_id": ["a--b", "a--b", "a--b", "c--d"],
        })
        losses = {
            "hypothesis": {"nll": np.array([0.5, 0.5, 0.5, 0.9]), "brier": np.array([.1] * 4)},
            "control": {"nll": np.array([0.6, 0.6, 0.6, 0.8]), "brier": np.array([.1] * 4)},
        }
        summaries, matches = contact.compare_dyads("validation", scores, losses, "hypothesis", "control")
        self.assertEqual(summaries[0]["dyads"], 2)
        self.assertEqual(summaries[0]["dyad_wins"], 1)
        self.assertAlmostEqual(summaries[0]["delta"], -0.05)
        self.assertAlmostEqual(summaries[0]["ci_low"], -0.1)
        self.assertAlmostEqual(summaries[0]["ci_high"], 0.1)
        self.assertEqual([row["strokes"] for row in matches if row["metric"] == "nll"], [3, 1])

    def test_split_rejects_a_dyad_even_if_its_videos_have_different_names(self):
        self.assertIsNotNone(contact)
        frame = pd.DataFrame({
            "split": ["train", "validation"], "group_id": ["a--b", "a--b"],
            "match_id": ["one", "another"],
        })
        with self.assertRaisesRegex(ValueError, "dyad"):
            contact.check_group_splits(frame, ("train", "validation"))

    def test_categorical_backoff_is_frozen_and_omits_unseen_detail(self):
        self.assertIsNotNone(contact)
        train = pd.DataFrame({
            "shot": ["smash", "smash", "clear"],
            "zone_cur": [2, 2, 1], "zone_prev1": [1, 1, 2], "zone_prev2": [1, 2, 3],
        })
        frozen = contact.fit_c9(train, np.array(["L0", "L0", "W1"]))
        contacts = pd.DataFrame({
            "shot": ["unknown", "smash", "smash"],
            "zone_cur": [1, 2, 2], "zone_prev1": [1, 1, 1], "zone_prev2": [1, 3, 1],
        })
        probability = contact.predict_c9(frozen, contacts)
        np.testing.assert_allclose(probability[0], [0.5, 1/3, 1/6])
        self.assertGreater(probability[1, 0], probability[0, 0])
        self.assertGreater(probability[2, 0], probability[1, 0])
        np.testing.assert_allclose(probability.sum(axis=1), 1.)


if __name__ == "__main__":
    unittest.main()
