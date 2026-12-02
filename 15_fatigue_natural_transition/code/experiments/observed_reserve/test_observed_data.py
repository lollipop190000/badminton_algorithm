"""Checks for physical athlete mapping of observed energy records."""

import unittest

import numpy as np
import pandas as pd

try:
    import observed_data
except ModuleNotFoundError as error:
    if error.name != "observed_data":
        raise
    observed_data = None


class ObservedLedgerTest(unittest.TestCase):
    def test_ledger_is_reoriented_to_stable_athlete_names(self):
        self.assertIsNotNone(observed_data, "observed data implementation is missing")
        contacts = pd.DataFrame({
            "match_id": ["m"] * 3, "set_id": [1] * 3,
            "rally_id": ["r"] * 3, "stroke_no": [1, 2, 3],
            "player_a": ["Alice"] * 3, "player_b": ["Bea"] * 3,
        })
        keys = ["match_id", "set_id", "rally_id", "stroke_no"]
        roster = contacts[keys].assign(player_A=["Alice", "Bea", "Alice"],
                                       player_B=["Bea", "Alice", "Bea"])
        amounts = {"A": [1., 2.], "B": [10., 20.]}
        ledger = contacts.loc[:1, keys].assign(**{
            f"{mode}_{term}_{role}": amount
            for mode in ("M0", "M3") for term in ("D", "incoming_move")
            for role, amount in amounts.items()
        })
        merged = observed_data.attach_ledger(contacts, roster, ledger)
        np.testing.assert_allclose(merged["m0_d_a"], [1., 20., np.nan])
        np.testing.assert_allclose(merged["m3_incoming_move_b"], [10., 2., np.nan])
        self.assertEqual(merged["ledger_supported"].tolist(), [True, True, False])


if __name__ == "__main__":
    unittest.main()
