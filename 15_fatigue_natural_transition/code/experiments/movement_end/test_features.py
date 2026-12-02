"""Checks for contact-time movement features without outcome data."""

import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


def contacts():
    return pd.DataFrame(
        {
            "match_id": ["m"] * 9,
            "set_id": [1] * 9,
            "rally_id": [1] * 6 + [2] * 3,
            "stroke_no": [1, 2, 3, 4, 5, 6, 1, 2, 3],
            "time": [0., .5, 1.2, 1.8, 2.7, 3.2, 12.4, 13., 13.8],
            "actor_a": [True, False, True, False, True, False, False, True, False],
            "shot": ["serve", "net", "lift", "smash", "drop", "net", "serve", "clear", "drop"],
            "a_x": [-1., -.3, .3, 1.2, .2, -.8, 0., .9, -.7],
            "a_y": [2., 2.4, 3.1, 2.7, 4.2, 3.3, 2.1, 2.5, 3.1],
            "b_x": [.1, 1.1, -.9, -.3, -.6, 1., 0., -.2, .7],
            "b_y": [3., 4., 2.2, 4.2, 1.8, 3.9, 3., 2.7, 4.7],
        },
        index=pd.Index(range(110, 119), name="row"),
    )


class ContactFeatureTest(unittest.TestCase):
    def test_common_mask_uses_only_adjacent_observed_contacts(self):
        from features import valid_feature_rows

        frame = contacts().drop(index=112)
        frame.loc[115, "a_x"] = np.nan
        frame.loc[118, "time"] = frame.loc[117, "time"]
        self.assertEqual(valid_feature_rows(frame).index.tolist(), frame.index.tolist())
        self.assertEqual(valid_feature_rows(frame).loc[lambda row: row].index.tolist(), [111, 114, 117])

    def test_base_distances_follow_fixed_player_before_assigning_contact_roles(self):
        from features import fit_features

        frame = contacts()
        base = fit_features(frame).transform(frame, models=("B",))["B"]
        self.assertEqual(base.loc[111, "prev_shot"], "serve")
        self.assertEqual(base.loc[111, "shot"], "net")
        self.assertAlmostEqual(base.loc[111, "log_stroke"], np.log(2))
        self.assertAlmostEqual(base.loc[111, "recent_dt"], np.log1p(.5))
        self.assertAlmostEqual(base.loc[113, "rally_elapsed"], np.log1p(1.8))
        self.assertAlmostEqual(base.loc[117, "rally_elapsed"], np.log1p(.6))
        self.assertAlmostEqual(base.loc[111, "dist_actor"], np.log1p(np.hypot(1, 1)))
        self.assertAlmostEqual(base.loc[111, "distance_speed_actor"], np.log1p(np.hypot(1, 1) / .5))
        self.assertAlmostEqual(base.loc[111, "dist_receiver"], np.log1p(np.hypot(.7, .4)))

    def test_unobserved_rally_start_clock_is_missing_neutral(self):
        from features import fit_features

        frame = contacts()
        frame.loc[110, "time"] = np.nan
        base = fit_features(frame).transform(frame, models=("B",))["B"]
        self.assertEqual(base.loc[113, "rally_elapsed"], 0.)
        self.assertAlmostEqual(base.loc[117, "rally_elapsed"], np.log1p(.6))

    def test_prefix_invariant_to_future_contacts_and_outcomes(self):
        from features import fit_features

        frame = contacts()
        model = fit_features(frame)
        expected = model.transform(frame)
        mutated = frame.copy()
        mutated.loc[114:, ["a_x", "b_y", "time"]] += 20.
        mutated.loc[114:, "shot"] = "different"
        mutated.loc[114:, "actor_a"] = ~mutated.loc[114:, "actor_a"]
        mutated["event"] = 0
        mutated["split"] = "unused"
        mutated["eligible"] = False
        mutated["landing_x"] = -30.
        actual = model.transform(mutated)
        prefix = model.transform(frame.loc[:113])
        for name, block in expected.items():
            with self.subTest(model=name):
                assert_frame_equal(block.loc[:113], actual[name].loc[:113])
                assert_frame_equal(block.loc[:113], prefix[name])

    def test_lateral_reflection_role_relabeling_and_clock_offset(self):
        from features import fit_features

        frame = contacts()
        mirrored = frame.copy()
        mirrored[["a_x", "b_x"]] *= -1
        swapped = frame.rename(columns={"a_x": "b_x", "a_y": "b_y", "b_x": "a_x", "b_y": "a_y"})
        swapped["actor_a"] = ~swapped["actor_a"]
        shifted = frame.assign(time=frame["time"] + 600.)
        for transform in (mirrored, swapped, shifted):
            model = fit_features(frame)
            expected = model.transform(frame)
            actual = model.transform(transform)
            for name, block in expected.items():
                with self.subTest(model=name):
                    assert_frame_equal(block, actual[name], atol=1e-10, rtol=1e-10)

    def test_candidate_outputs_are_complete_on_shared_mask(self):
        from features import ABLATIONS, CANDIDATES, fit_features, valid_feature_rows

        frame = contacts()
        frame.loc[112, "a_x"] = np.nan
        base = fit_features(frame).transform(frame)
        mask = valid_feature_rows(frame)
        self.assertEqual(len(CANDIDATES), 10)
        self.assertEqual(set(base), {"B", *CANDIDATES, *ABLATIONS.values()})
        self.assertTrue(mask.loc[114])
        for name, block in base.items():
            with self.subTest(model=name):
                assert_frame_equal(block[base["B"].columns], base["B"])
                self.assertFalse(block.loc[mask].isna().any(axis=None))
                self.assertTrue(np.isfinite(block.loc[mask].select_dtypes(include="number")).all(axis=None))

    def test_state_round_trip_and_model_subset(self):
        from features import CANDIDATES, FeatureTransformer, fit_features

        frame = contacts()
        model = fit_features(frame)
        restored = FeatureTransformer.from_state(json.loads(json.dumps(model.to_state())))
        name = CANDIDATES[0]
        expected = model.transform(frame)[name]
        selected = restored.transform(frame, models=(name,))
        self.assertEqual(set(selected), {name})
        assert_frame_equal(expected, selected[name])

    def test_previous_effort_recovers_without_booking_latest_movement(self):
        from features import fit_features

        frame = contacts().loc[:112].assign(time=[0., 1., 2.], a_x=[0., 1., 2.], a_y=1.)
        farther = frame.copy()
        farther.loc[112, "a_x"] = 4.
        model = fit_features(frame)
        blocks = model.transform(frame, models=("recovering_workload", "repeated_effort"))
        farther_blocks = model.transform(farther, models=("recovering_workload", "repeated_effort"))
        expected_load = 1.04 * (-np.expm1(-.1) / .1) * np.exp(-.1)
        for name, column, expected in (
            ("recovering_workload", "actor_recovering_workload", expected_load),
            ("repeated_effort", "actor_repeat_effort", 1.04),
        ):
            self.assertAlmostEqual(blocks[name].loc[112, column], np.log1p(expected))
            self.assertAlmostEqual(farther_blocks[name].loc[112, column], np.log1p(expected))

    def test_prior_movement_resets_at_rally_boundary(self):
        from features import fit_features

        frame = contacts().assign(rally_id=[1] * 5 + [2] * 4, stroke_no=[1, 2, 3, 4, 5, 1, 2, 3, 4])
        blocks = fit_features(frame).transform(frame)
        self.assertEqual(blocks["repeated_effort"].loc[116, "actor_repeat_effort"], 0.)
        self.assertEqual(blocks["recovering_workload"].loc[116, "receiver_recovering_workload"], 0.)
        self.assertEqual(blocks["directional_load"].loc[116, "receiver_lateral_load"], 0.)
        self.assertEqual(blocks["bounded_reserve"].loc[116, "actor_reserve_fraction_depleted"], 0.)

    def test_projection_has_declared_braking_and_reach_behavior(self):
        from features import REACTION_SECONDS, _travel_seconds

        distance = np.array([0., 1., 1., 1.])
        delay = _travel_seconds(distance, np.array([-5., 2., 0., -2.]))
        self.assertEqual(delay[0], REACTION_SECONDS)
        self.assertGreater(delay[3], delay[2])
        self.assertGreater(delay[2], delay[1])

    def test_ablations_preserve_matching_instantaneous_controls(self):
        from features import ABLATIONS, BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX, fit_features

        frame = contacts()
        blocks = fit_features(frame).transform(frame)
        for name, ablation in ABLATIONS.items():
            without = blocks[ablation]
            assert_frame_equal(blocks[name][without.columns], without)
        bilateral = blocks["bilateral"]
        added = set(bilateral) - set(blocks["bilateral_no_memory"])
        self.assertEqual(len(added), 4)
        self.assertTrue(all(col.startswith((BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX)) for col in added))


if __name__ == "__main__":
    unittest.main()
