"""Check that the proactive P50 evaluation cannot choose cases by outcome availability."""

import unittest

import pandas as pd

from evaluate_observed import p50_first_entry


class ObservedEvaluationTest(unittest.TestCase):
    def test_first_at_risk_is_selected_before_the_outcome_is_revealed(self):
        rows = pd.DataFrame({
            "match_id": ["m"] * 5, "set_id": [1] * 5,
            "rally_id": ["crosses"] * 3 + ["starts_high"] * 2,
            "stroke_no": [4, 5, 6, 4, 5], "time": [1., 2., 3., 5., 6.],
            "event": ["C2", None, "W1", None, "W1"],
        })
        support = pd.Series(True, index=rows.index)
        audit = pd.DataFrame({"p50_m3_ratio": [.7, .8, 1., .8, 1.]}, index=rows.index)
        first = p50_first_entry(rows, support, audit).set_index("rally_id")
        self.assertEqual(first.loc["crosses", "stroke_no"], 5)
        self.assertFalse(first.loc["crosses", "entry_already_at_risk"])
        self.assertEqual(first.loc["starts_high", "stroke_no"], 4)
        self.assertTrue(first.loc["starts_high", "entry_already_at_risk"])


if __name__ == "__main__":
    unittest.main()
