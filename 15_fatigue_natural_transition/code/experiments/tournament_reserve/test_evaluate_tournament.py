"""Run the tournament reserve decision without turning near-ties into a headline."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import evaluate_tournament as run


class DecisionTest(unittest.TestCase):
    def test_both_matched_comparisons_have_to_clear_the_practical_gate(self):
        primary = "registered"
        alternatives = [
            {"model": primary, "reference": "base", "metric": "nll", "delta": -.010, "ci_high": -.004},
            {"model": primary, "reference": "twin", "metric": "nll", "delta": -.002, "ci_high": -.001},
            {"model": "alternative", "reference": "twin", "metric": "nll", "delta": -.100, "ci_high": -.050},
        ]
        metrics = [{"model": "base", "nll": .40}, {"model": "twin", "nll": .40}]
        gate = run.primary_gate(alternatives, metrics, primary, ("base", "twin"), {"met": True})
        self.assertFalse(gate["met"])
        self.assertEqual([r["met"] for r in gate["absolute_and_relative"]], [True, False])

    def test_valid_intervals_still_require_empirical_variation(self):
        intervals = [
            {"model": "full", "reference": ref, "metric": "nll", "delta": -.010, "ci_high": -.004}
            for ref in ("base", "twin")
        ]
        metrics = [{"model": ref, "nll": .40} for ref in ("base", "twin")]
        no_support = run.primary_gate(intervals, metrics, "full", ("base", "twin"), {"met": False})
        with_support = run.primary_gate(intervals, metrics, "full", ("base", "twin"), {"met": True})
        self.assertFalse(no_support["met"])
        self.assertTrue(with_support["met"])

    def test_independent_units_are_tournament_editions(self):
        rows = pd.DataFrame({"match_id": ["m1", "m1", "m2", "m3", "m4"]})
        names = pd.DataFrame({
            "match_id": ["m1", "m2", "m3", "m4"], "tournament_id": ["t1", "t1", "t2", "t3"],
        })
        array = np.arange(5) / 10.
        loss = {
            "arm": {"nll": array, "brier": array * 2},
            "base": {"nll": np.zeros(5), "brier": np.zeros(5)},
        }
        intervals, editions, matches = run.compare_clusters("synthetic", rows, names, loss, [("arm", "base")])
        self.assertEqual(intervals[0]["tournaments"], 3)
        self.assertEqual(intervals[0]["matches"], 4)
        self.assertEqual(len(editions), 6)
        self.assertEqual(len(matches), 8)
        self.assertAlmostEqual(intervals[0]["delta"], array.mean())

    def test_fitted_model_deploys_using_contact_types_and_schedule_only(self):
        from tournament_features import ACTIONS, ARMS, PRIMARY, TWIN, attach_exposures
        import sys

        sys.path.insert(0, str(run.SOURCE.parent / "capacity_challenge"))
        from test_challenge_features import ProspectiveFeaturesTest

        names = list("abcdef")
        x = ProspectiveFeaturesTest.example(names)
        x["event"] = np.array(run.common.EVENTS)[np.arange(len(x)) % 3]
        x["score_eligible"] = True
        focal = pd.DataFrame({
            "match_id": names, "tournament_id": ["2019:t1", "2019:t1", "2019:t2", "2019:t2", "2019:t3", "2019:t3"],
            "source": "shuttle", "tier": "300", "round_group": "QF", "sex": "M",
            "a_elo": 1500., "b_elo": 1500., "a_rank": 10, "b_rank": np.nan, "calendar_verified": True,
        })
        histories = pd.DataFrame({
            "match_id": names, "role": ["a", "b", "a", "b", "a", "b"],
            "days_before": 1, "status": "played", "minutes": np.arange(6) + 61., "typical_minutes": 45.,
        })
        calendar = attach_exposures(focal, histories)
        frozen, _, accepted = run.fit_development(x, calendar)
        matchups, probabilities, audit = run.predictor_cohort(x.loc[:, list(ACTIONS)], calendar, frozen)
        self.assertEqual(tuple(frozen["arms"]), ARMS)
        self.assertTrue(matchups.equals(accepted.index))
        self.assertEqual(len(audit), len(x))
        self.assertTrue(np.isfinite(probabilities[PRIMARY]).all())
        np.testing.assert_allclose(probabilities[PRIMARY].sum(axis=1), 1.)
        all_norm = histories.assign(minutes=histories.typical_minutes)
        standardized = attach_exposures(focal, all_norm)
        self.assertFalse(run.history_support(standardized, accepted)["support_without_coefficient_met"])

    def test_negative_development_blocks_access_to_the_external_sources(self):
        with TemporaryDirectory() as tmp, patch.object(run, "audit_external_sources") as accesses:
            out = Path(tmp)
            state = out / "selection_frozen.json"
            run.common.write_json(state, {"development_gate": {"met": False}})
            with self.assertRaisesRegex(ValueError, "development gate"):
                run.confirm_external(out, out, run.common.file_digest(state), out / "absent")
            accesses.assert_not_called()


if __name__ == "__main__":
    unittest.main()
