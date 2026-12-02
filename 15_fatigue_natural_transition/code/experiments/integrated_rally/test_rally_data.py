import unittest

import numpy as np
import pandas as pd

from rally_data import KEY, RALLY_KEY, make_openings, make_targets


def fixture():
    n = 5
    columns = {
        "match_id": ["fixture"] * n, "set_id": [1] * n, "rally_id": ["one"] * n,
        "stroke_no": range(1, n+1), "split": ["validation"] * n,
        "time": [10., 10.5, 11.25, 12., 12.75], "actor_a": [True, False, True, False, True],
        "shot": ["short_service", "drive", "hairpin", "smash", "defensive_shot"], "zone": [5, 9, 7, 11, 0],
        "a_x": [0., .2, .4, .7, .9], "a_y": [3., 3.1, 3.2, 3.5, 3.3],
        "b_x": [.3, .2, .5, .7, 1.2], "b_y": [4., 4.4, 4.9, 5.1, 5.],
        "player_a": ["Alpha"] * n, "player_b": ["Bravo"] * n, "event": ["C2", "C2", "C2", "C2", "W1"],
        "actual_win_a": [True]*n,
    }
    contacts = pd.DataFrame(columns)
    archived = contacts[RALLY_KEY].iloc[[0]].assign(state_i=(5-1)*256+(9-1)*16+7-1, parity=0)
    pulses = contacts[KEY].iloc[:3].copy()
    for model in ("m0", "m3"):
        for role in ("a", "b"):
            pulses[f"swing_{model}_{role}"] = [4., 5., 6.]
            pulses[f"move_{model}_{role}"] = [1., 2., 99.]
    return contacts, archived, pulses


class RallyDataTest(unittest.TestCase):
    def test_opening_ignores_prospective_contact_and_incomplete_third_transit(self):
        contacts, archive, pulses = fixture()
        open0 = make_openings(contacts, archive, pulses)
        contacts.loc[contacts.stroke_no.ge(4), ["time", "a_x", "b_x", "zone", "shot", "event"]] = [123., 4., -4., 16, "drop", "L0"]
        pulses.loc[pulses.stroke_no.eq(3), "move_m0_b"] = 9999.
        open1 = make_openings(contacts, archive, pulses)
        pd.testing.assert_frame_equal(open0, open1)
        row, = open0.itertuples(index=False)
        self.assertAlmostEqual(row.open_m0_b, 18.)
        self.assertEqual(row.opening_dt_3, .75)
        self.assertEqual(row.a_x, .4)
        self.assertFalse(row.actor_a)

    def test_archive_expected_role_and_history(self):
        contacts, archive, pulses = fixture()
        with self.assertRaises(ValueError):
            make_openings(contacts, archive.assign(parity=1), pulses)
        with self.assertRaises(ValueError):
            make_openings(contacts, archive.assign(state_i=42), pulses)

    def test_a_reached_budget_boundary_is_retained_at_entry(self):
        contacts, archive, pulses = fixture()
        archive = archive.assign(arch_open_m0_a=18., arch_open_m0_b=19., arch_open_m3_a=20., arch_open_m3_b=21.)
        entries = make_openings(contacts, archive, pulses, budgets={"m0":18., "m3":20.})
        row, = entries.itertuples(index=False)
        self.assertEqual(row.entry_id, "one")
        self.assertEqual(row.open_m0_a, 18.)
        self.assertFalse(row.causal_affordable_m0)
        self.assertFalse(row.archive_affordable_m3)

    def test_truth_is_separate_and_counts_fourth_hit(self):
        contacts, archive, pulses = fixture()
        entries = make_openings(contacts, archive, pulses)
        truth = make_targets(contacts, entries)
        row, = truth.itertuples(index=False)
        self.assertTrue(row.actual_win_a)
        self.assertEqual((row.remaining,row.first_shot,row.first_zone), (2,"smash",11))
        self.assertAlmostEqual(row.actor_distance, np.hypot(.5,-.1))
        self.assertAlmostEqual(row.receiver_distance, np.hypot(.2,-.2))
        self.assertAlmostEqual(row.first_dt, .75)
        self.assertNotIn("event", entries.columns)
        self.assertNotIn("first_shot", entries.columns)

    def test_archive_label_swap_preserves_server_relative_state_and_truth(self):
        contacts, archive, pulses = fixture()
        entry = make_openings(contacts, archive, pulses)
        truth = make_targets(contacts, entry)
        contacts["actor_a"] = ~contacts.actor_a
        contacts["actual_win_a"] = ~contacts.actual_win_a
        for field in ("x", "y"):
            contacts[[f"a_{field}", f"b_{field}"]] = contacts[[f"b_{field}", f"a_{field}"]]
        contacts[["player_a", "player_b"]] = contacts[["player_b", "player_a"]]
        for mode in ("m0", "m3"):
            for field in ("swing", "move"):
                pulses[[f"{field}_{mode}_a", f"{field}_{mode}_b"]] = pulses[
                    [f"{field}_{mode}_b", f"{field}_{mode}_a"]]
        swapped = make_openings(contacts, archive.assign(parity=1), pulses)
        ignore = ["source_a_is_server", "legacy_parity"]
        pd.testing.assert_frame_equal(entry.drop(columns=ignore), swapped.drop(columns=ignore))
        pd.testing.assert_frame_equal(truth, make_targets(contacts, swapped))

    def test_mixed_rally_winner_is_not_scored(self):
        contacts, _, _ = fixture()
        contacts.loc[contacts.stroke_no.eq(1), "actual_win_a"] = False
        self.assertTrue(make_targets(contacts).empty)

    def test_early_rally_can_still_be_a_serve_truth_row(self):
        contacts, _, _ = fixture()
        contacts = contacts.iloc[:2].copy()
        contacts.loc[contacts.stroke_no.eq(2), "event"] = "L0"
        truth = make_targets(contacts, start_stroke=1)
        self.assertEqual(truth.remaining.to_list(), [2])
        self.assertEqual(truth.first_shot.to_list(), ["short_service"])


if __name__ == "__main__":
    unittest.main()
