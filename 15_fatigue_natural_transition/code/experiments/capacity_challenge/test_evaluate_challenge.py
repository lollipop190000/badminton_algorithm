"""Exercise frozen inference and the registered two-comparator decision."""

import unittest

import numpy as np

import evaluate_challenge as run
from challenge_features import ABLATIONS, CONTROL, PRIMARY, fit_features, portable_prior_matrix
import test_challenge_features as fixtures


class EvaluationTest(unittest.TestCase):
    def test_votes_from_subordinate_mechanisms_do_not_change_primary(self):
        null = ABLATIONS[PRIMARY]
        intervals = [
            {"model": PRIMARY, "reference": CONTROL, "metric": "nll", "delta": -.025, "ci_high": -.007},
            {"model": PRIMARY, "reference": null, "metric": "nll", "delta": -.010, "ci_high": -.005},
            {"model": "marginal_reach", "reference": null, "metric": "nll", "delta": -.100, "ci_high": -.004},
        ]
        nll = [{"model": CONTROL, "nll": .75}, {"model": null, "nll": .75}]
        self.assertFalse(run.gate_rows(intervals, nll, {"met": True})["met"])

    def test_frozen_predictor_only_path_fits_all_models_and_scores_primary_arms(self):
        x = fixtures.ProspectiveFeaturesTest.example(tuple("abcdef"))
        full = x.assign(
            event=np.asarray(run.common.EVENTS)[np.arange(len(x)) % 3], score_eligible=True,
        )
        x, rows, _ = run.score_cohort(full, "synthetic")
        _, audit = run.reserve.offset.assign_folds(x.match_id)
        tf = fit_features(x, group_folds={r["group_id"]: r["anchor_fold"] for r in audit})
        blocks = tf.transform(x, crossfit=True)
        prior, oof, _ = run.reserve.fit_instant_anchor(
            portable_prior_matrix(x).loc[rows.index], rows.event, rows.match_id,
        )
        arms, layout = run.fit_arms(rows, blocks, oof)
        state = {"portable_prior": prior, "arms": arms, "design": layout, "feature_transform": tf.to_state()}
        keep, probabilities, _ = run.predict_frozen(state, x)
        self.assertEqual(len(arms), 21)
        self.assertCountEqual(probabilities, run.PRIMARY_ARMS)
        self.assertTrue(keep.equals(rows.index))
        for p in probabilities.values():
            np.testing.assert_allclose(p.sum(axis=1), 1.)
        tables, _, predictions = run.reserve.summarize("synthetic", rows, probabilities)
        self.assertEqual(len(tables["metrics"]), 4)
        self.assertEqual(len(predictions), len(rows))
        for model in run.PRIMARY_ARMS:
            self.assertTrue(all(f"{model}_{suffix}" in predictions for suffix in run.common.PROBABILITY_SUFFIXES))


if __name__ == "__main__":
    unittest.main()
