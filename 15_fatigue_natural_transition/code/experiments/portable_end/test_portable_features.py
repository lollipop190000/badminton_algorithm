"""Behavioral tests for cross-fitted contact-time movement proxies."""

import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


def training_contacts():
    rows = []
    for match in range(7):
        for rally in (1, 2):
            for i, (shot, time) in enumerate(zip(
                ("short_service", "hairpin", "high_clear", "smash", "defensive_shot", "smash", "drop"),
                (0., .7, 1.5, 2.2, 2.7, 3.3, 4.5),
            )):
                rows.append({
                    "match_id": f"m{match}", "set_id": 1, "rally_id": rally,
                    "stroke_no": i + 1, "time": time + 10 * rally, "actor_a": (i % 2 == 0),
                    "shot": shot, "a_x": .3 * (i % 3), "a_y": 2 + .4 * (i % 4),
                    "b_x": -.4 * (i % 4), "b_y": 3 + .2 * (i % 3),
                })
    return pd.DataFrame(rows)


class PortableFeatureTest(unittest.TestCase):
    def test_common_mask_and_serve_alias(self):
        from portable_features import fit_features, valid_feature_rows

        frame = training_contacts()
        sample = frame.loc[:13].copy()
        sample.loc[0, "shot"] = "long_service"
        sample.loc[1, "time"] = sample.loc[0, "time"]
        sample = sample.drop(index=4)
        mask = valid_feature_rows(sample)
        self.assertEqual(mask.loc[lambda x: ~x].index.tolist(), [0, 1, 5, 7])
        model = fit_features(frame)
        blocks = model.transform(sample)
        self.assertEqual(blocks["Bp"].loc[0, "shot"], "serve")
        self.assertEqual(blocks["Bp"].loc[1, "prev_shot"], "serve")
        self.assertEqual(blocks["Bp"].loc[8, "prev_shot"], "serve")

    def test_deployment_ignores_positions_targets_and_future_contacts(self):
        from portable_features import PREDICTOR_COLUMNS, fit_features

        train = training_contacts()
        sample = train.loc[:6, list(PREDICTOR_COLUMNS)].assign(match_id="independent")
        model = fit_features(train)
        comparator = sample.copy()
        comparator["event"] = -999
        comparator["a_y"] = 999.
        comparator["landing"] = 999.
        comparator.loc[4:, "time"] += 15
        comparator.loc[4:, "shot"] = "drive"
        blocks = model.transform(sample)
        changed = model.transform(comparator)
        truncated = model.transform(sample.loc[:3])
        for name, block in blocks.items():
            with self.subTest(name=name):
                assert_frame_equal(block.loc[:3], changed[name].loc[:3])
                assert_frame_equal(block.loc[:3], truncated[name])

    def test_crossfit_excludes_every_observation_from_same_match(self):
        from portable_features import fit_features

        sample = training_contacts()
        changed = sample.copy()
        selected = sample.match_id.eq("m0")
        changed.loc[selected, ["a_x", "b_y"]] *= 500
        original = fit_features(sample)
        perturbed = fit_features(changed)
        audit = pd.DataFrame(original.training_audit())
        self.assertEqual(audit.match_id.nunique(), 7)
        self.assertEqual(audit.feature_fold.nunique(), 5)
        self.assertTrue(audit.training_dictionary_matches.lt(7).all())
        self.assertNotEqual(original.to_state(), perturbed.to_state())
        names = ("acceleration_requirement", "excess_power_history")
        a = original.transform(sample, models=names, crossfit=True)
        b = perturbed.transform(changed, models=names, crossfit=True)
        for name in names:
            assert_frame_equal(a[name].loc[selected], b[name].loc[selected])
        with self.assertRaisesRegex(ValueError, "training match"):
            original.transform(sample.loc[selected].assign(match_id="new"), crossfit=True)

    def test_left_right_and_fixed_player_relabel_invariance(self):
        from portable_features import fit_features

        frame = training_contacts()
        renamed = frame.rename(columns={"a_x": "b_x", "a_y": "b_y", "b_x": "a_x", "b_y": "a_y"}).copy()
        renamed["actor_a"] = ~renamed["actor_a"]
        renamed[["a_x", "b_x"]] *= -1
        renamed["time"] += 600.
        blocks = fit_features(frame).transform(frame)
        changed = fit_features(renamed).transform(renamed)
        for name, block in blocks.items():
            assert_frame_equal(block, changed[name], atol=1e-9, rtol=1e-9)

    def test_action_only_control_and_history_ablation_preserve_schema(self):
        from portable_features import ABLATIONS, CANDIDATES, PREDICTOR_COLUMNS, fit_features

        frame = training_contacts()
        sample = frame.loc[:13, list(PREDICTOR_COLUMNS)].assign(match_id="new")
        model = fit_features(frame)
        blocks = model.transform(sample)
        stretched = model.transform(sample.assign(time=sample.time * 2), models=("A0",))
        assert_frame_equal(blocks["A0"], stretched["A0"])
        self.assertEqual(len(CANDIDATES), 10)
        for name, ablation in ABLATIONS.items():
            without = blocks[ablation]
            assert_frame_equal(blocks[name][without.columns], without)
            self.assertTrue(np.isfinite(blocks[name].select_dtypes(include="number").to_numpy()).all())
        self.assertEqual(blocks["excess_power_history"].loc[8, "actor_memory_excess_power"], 0.)
        self.assertEqual(blocks["prior_excursion"].loc[8, "actor_prior_excursion_demand"], 0.)

    def test_deployment_state_roundtrip_with_unseen_pair(self):
        from portable_features import FeatureTransformer, PREDICTOR_COLUMNS, fit_features

        frame = training_contacts()
        sample = frame.loc[:6, list(PREDICTOR_COLUMNS)].assign(match_id="independent")
        sample.loc[3, "shot"] = "drive"
        original = fit_features(frame)
        restored = FeatureTransformer.from_state(json.loads(json.dumps(original.to_state(), allow_nan=False)))
        results = original.transform(sample)
        other = restored.transform(sample)
        for name, block in results.items():
            assert_frame_equal(block, other[name])
        with self.assertRaisesRegex(ValueError, "cross-fitted"):
            restored.transform(frame, crossfit=True)

    def test_action_history_does_not_depend_on_future_label_length(self):
        from portable_features import fit_features

        train = training_contacts()
        sample = train.loc[:3].copy()
        sample["shot"] = ["serve", "drop", "smash", "defensive_shot"]
        model = fit_features(train)
        prefix = model.transform(sample.loc[:2], models=("A0",))["A0"]
        full = model.transform(sample, models=("A0",))["A0"]
        self.assertEqual(prefix.loc[0, "previous_own_shot"], "unknown")
        assert_frame_equal(prefix, full.loc[:2])


if __name__ == "__main__":
    unittest.main()
