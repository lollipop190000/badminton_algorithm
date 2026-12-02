"""Checks for the movement-ending comparison and its frozen probabilities."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import evaluate
except ModuleNotFoundError as error:
    if error.name != "evaluate":
        raise
    evaluate = None


class MovementEvaluationTest(unittest.TestCase):
    def test_bootstrap_pools_strokes_after_resampling_matches(self):
        self.assertIsNotNone(evaluate, "movement comparison is not implemented")
        delta = np.array([1.0, -0.2, -0.2, -0.2])
        result = evaluate.paired_interval(
            delta, ["one", "three", "three", "three"], seed=17, draws=1000
        )
        self.assertAlmostEqual(result["delta"], 0.1)
        self.assertAlmostEqual(result["ci_low"], -0.2)
        self.assertAlmostEqual(result["ci_high"], 1.0)
        self.assertEqual(result["matches"], 2)
        self.assertEqual(result["match_wins"], 1)
        self.assertFalse(evaluate.clears_gate(result))

    def test_candidate_must_clear_both_effect_size_and_uncertainty(self):
        self.assertIsNotNone(evaluate, "movement comparison is not implemented")
        for delta, upper, expected in [
            (-0.001, -0.00001, True),
            (-0.00099, -0.00001, False),
            (-0.006, 0.0, False),
        ]:
            with self.subTest(delta=delta, upper=upper):
                self.assertEqual(
                    evaluate.clears_gate({"delta": delta, "ci_high": upper}), expected
                )

    def test_multiclass_losses_keep_actor_relative_event_order(self):
        self.assertIsNotNone(evaluate, "movement comparison is not implemented")
        outcomes = np.array(["W1", "C2", "L0"])
        probabilities = np.array([[0.2, 0.7, 0.1], [0.1, 0.3, 0.6], [1, 0, 0]])
        nll, brier = evaluate.stroke_losses(outcomes, probabilities)
        np.testing.assert_allclose(nll, [0.3566749439, 0.5108256238, 0.0])
        np.testing.assert_allclose(brier, [0.14, 0.26, 0.0])

    def test_frozen_model_roundtrip_keeps_column_identity_and_probabilities(self):
        self.assertIsNotNone(evaluate, "movement comparison is not implemented")
        import json

        train = pd.DataFrame(
            {"x": [-2.0, -2.2, 0.1, 0.2, 2.1, 2.3], "constant": [1.0] * 6}
        )
        outcomes = np.array(["L0", "L0", "W1", "W1", "C2", "C2"])
        model = evaluate.fit_model(train, outcomes)
        checkpoint = json.loads(json.dumps(model, allow_nan=False))
        probabilities = evaluate.predict(checkpoint, train[["constant", "x"]])
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        self.assertGreater(probabilities[0, 0], probabilities[0, 2])
        self.assertGreater(probabilities[-1, 2], probabilities[-1, 0])
        with self.assertRaises(KeyError):
            evaluate.predict(checkpoint, train[["x"]])

    def test_bilateral_factorization_keeps_own_loss_and_reception_separate(self):
        training = pd.DataFrame({
            "geometry": [0.0] * 6,
            "actor_reserve": [-2.0, -2.0, 0.0, 0.0, 1.0, 1.0],
            "receiver_reserve": [0.0, 0.0, -2.0, -2.0, 2.0, 2.0],
        })
        outcomes = np.array(["L0", "L0", "W1", "W1", "C2", "C2"])
        model = evaluate.fit_bilateral(training, outcomes, ("actor_reserve", "receiver_reserve"))
        contacts = pd.DataFrame({
            "geometry": [0.0, 0.0, 0.0],
            "actor_reserve": [-1.0, -1.0, 1.0],
            "receiver_reserve": [-1.0, 1.0, -1.0],
        })
        probabilities = evaluate.predict(model, contacts)
        loss, win, continuation = probabilities.T
        reception = continuation / (win + continuation)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        self.assertAlmostEqual(loss[0], loss[1])
        self.assertGreater(loss[0], loss[2])
        self.assertAlmostEqual(reception[0], reception[2])
        self.assertGreater(reception[1], reception[0])

    def test_frozen_shot_vocabulary_handles_unseen_categories_without_refitting(self):
        train = pd.DataFrame({"contact_speed": [1.0] * 6, "shot": ["one", "two", "three"] * 2})
        outcomes = np.array(["L0", "W1", "C2"] * 2)
        model = evaluate.fit_model(train, outcomes)
        contacts = pd.DataFrame({
            "shot": ["two", "one", "unseen_a", "unseen_b"], "contact_speed": [1.0] * 4
        })
        probability = evaluate.predict(model, contacts)
        self.assertGreater(probability[0, 1], probability[0, 0])
        self.assertGreater(probability[1, 0], probability[1, 1])
        np.testing.assert_allclose(probability[2], probability[3])

    def test_prediction_rows_keep_input_provenance_out_of_parquet_metadata(self):
        contacts = pd.DataFrame({
            "match_id": ["m"], "set_id": [1], "rally_id": [1], "stroke_no": [4],
            "event": ["C2"],
        })
        contacts.attrs["inputs"] = [Path("source.csv")]
        _, _, _, predictions = evaluate.summarize("validation", contacts, {
            "B": np.array([[0.1, 0.2, 0.7]]),
        })
        self.assertEqual(predictions["B_C"].tolist(), [0.7])
        self.assertEqual(predictions.attrs, {})
        self.assertEqual(contacts.attrs["inputs"], [Path("source.csv")])


if __name__ == "__main__":
    unittest.main()
