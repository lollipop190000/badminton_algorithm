import unittest

import pandas as pd

from replay import aligned_rallies, replay


class BudgetReplayTests(unittest.TestCase):
    def test_first_continuing_crossing_and_natural_priority(self):
        rows = []
        for rally, costs_a, costs_b in (("early", [2., 5., 1.], [1., 2., 1.]),
                                        ("tie", [2., 2.], [2., 3.]), ("natural", [1., 1.], [0., 2.])):
            da = db = 3.
            for hit, (a, b) in enumerate(zip(costs_a, costs_b, strict=True), start=4):
                rows.append({"match_id": "m", "set_id": 1, "rally_id": rally, "stroke_no": hit,
                             "terminal": int(hit == 3 + len(costs_a)), "actual_rally_winner": "A",
                             "state_D_A": da, "state_D_B": db, "state_cost_A": a, "state_cost_B": b,
                             "opening_A": 3., "opening_B": 3.})
                da += a
                db += b
        events = aligned_rallies(pd.DataFrame(rows))
        result = replay(events, 5.).set_index("rally_id")
        self.assertEqual(result.at["early", "first_cut_hit"], 4)
        self.assertEqual(result.at["early", "missing_later_contacts"], 2)
        self.assertTrue(result.at["early", "exhausted_side_won"])
        self.assertEqual(result.at["tie", "exhausted_side"], "both")
        self.assertFalse(result.at["natural", "early_stop"])
        self.assertTrue(result.at["natural", "natural_at_charge_boundary"])
        excluded = replay(events, 3.)
        self.assertFalse(excluded.eligible.any())
        self.assertFalse(excluded.early_stop.any())


if __name__ == "__main__":
    unittest.main()
