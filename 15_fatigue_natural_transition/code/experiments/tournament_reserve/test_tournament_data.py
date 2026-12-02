"""Coverage for causal date cutoffs and named player-role alignment."""

import unittest

import numpy as np
import pandas as pd


def fixtures():
    return pd.DataFrame({
        "date": pd.to_datetime(["2022-01-01", "2022-01-02", "2022-01-03", "2022-01-03", "2022-01-04"]),
        "sex": ["M"] * 5, "tier": ["S500"] * 5, "round_group": ["QF", "SF", "F", "F", "F"],
        "round": ["Quarter-final", "Semi-final", "Final", "Final", "Final"],
        "elo_gap": ["under_75"] * 5, "status": ["played"] * 5,
        "lower_id": [1., 2., 1., 1., 1.], "upper_id": [3., 4., 2., 5., 6.],
        "minutes": [55., 75., 51., 57., 65.], "source_match_row": np.arange(5),
        "lower_pre_elo": [1500., 1530., 1550., 1600., 1660.],
        "upper_pre_elo": [1520., 1450., 1560., 1610., 1680.],
        "lower_pre_rank": [30., 15., 18., 18., 16.], "upper_pre_rank": [32., 91., 15., 12., 11.],
    })


class TournamentDataTest(unittest.TestCase):
    def test_symmetric_pair_and_named_role_history(self):
        from tournament_data import DurationReference, ordered_names, prior_episode, symmetric_match

        archive = fixtures()
        focal, _ = symmetric_match(archive, 1, 2, "M", 2022, "F")
        swapped, _ = symmetric_match(archive, 2, 1, "M", 2022, "F")
        self.assertEqual(focal.source_match_row, swapped.source_match_row)
        reference = DurationReference(archive)
        forward, reason = prior_episode(archive, (1., 2.), focal, reference)
        reverse, _ = prior_episode(archive, (2., 1.), focal, reference)
        self.assertEqual(reason, "")
        self.assertEqual([row["minutes"] for row in forward], [55., 75.])
        self.assertEqual([row["days_before"] for row in forward], [2, 1])
        self.assertEqual([row["player_id"] for row in reverse], [2., 1.])
        self.assertEqual([row["minutes"] for row in reverse], [75., 55.])
        self.assertEqual(ordered_names("z Person", "A Person"), ("A Person", "z Person"))

    def test_later_and_same_day_durations_do_not_change_prior_typical_or_exposures(self):
        from tournament_data import DurationReference, prior_episode

        archive = fixtures()
        focal = archive.iloc[2]
        previous, _ = prior_episode(archive, (1., 2.), focal, DurationReference(archive))
        archive.loc[2:, "minutes"] = 999.
        changed, _ = prior_episode(archive, (1., 2.), focal, DurationReference(archive))
        self.assertEqual(previous, changed)
        # The 2 Jan expected duration cannot use the participant's actual 2 Jan duration.
        self.assertLess(previous[1]["typical_minutes"], 50.)

    def test_latest_earlier_rating_cannot_use_current_day_results(self):
        from tournament_data import prior_ratings

        archive = fixtures()
        joined = prior_ratings(archive)
        np.testing.assert_allclose(joined.loc[[2, 3], "lower_asof_elo"], [1500., 1500.])
        self.assertEqual(joined.loc[2, "upper_asof_elo"], 1530.)
        self.assertEqual(joined.loc[4, "lower_asof_elo"], 1575.)
        self.assertTrue(np.isnan(joined.loc[0, "lower_asof_elo"]))

    def test_unconfirmed_rounds_and_duplicate_pairs_are_rejected(self):
        from tournament_data import symmetric_match

        archive = fixtures()
        self.assertEqual(symmetric_match(archive, 1, 2, "M", 2022, "QF")[1], "round_not_verified")
        archive = pd.concat([archive, archive.iloc[[2]]], ignore_index=True)
        self.assertEqual(symmetric_match(archive, 1, 2, "M", 2022, "F")[1], "multiple_same_edition_pair_round")

    def test_documented_group_fixture_requires_the_exact_group_and_day(self):
        from tournament_data import symmetric_match

        archive = fixtures()
        archive.loc[2, ["round_group", "round"]] = ("RR", "Group B")
        date = pd.Timestamp("2022-01-03")
        row, reason = symmetric_match(archive, 2, 1, "M", 2022, "RR",
                                      expected_group="Group B", expected_date=date)
        self.assertEqual(reason, "")
        self.assertEqual(row.source_match_row, 2)
        for group, day in (("Group A", date), ("Group B", date - pd.Timedelta(days=1))):
            _, reason = symmetric_match(archive, 2, 1, "M", 2022, "RR",
                                        expected_group=group, expected_date=day)
            self.assertEqual(reason, "documented_group_date_not_verified")


if __name__ == "__main__":
    unittest.main()
