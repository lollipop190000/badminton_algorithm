"""Exercise causal held-edition prediction and paired whole-edition inference."""

import unittest

import numpy as np
import pandas as pd

import evaluate_pose as run
from pose_state import BASE, HISTORY, PRIMARY, TWIN, Contacts, blocks_for_event, fit_references


class PoseExposureEvaluationTest(unittest.TestCase):
    @staticmethod
    def synthetic_contacts():
        observations = []
        for edition, name in enumerate(run.REGISTERED_EDITIONS):
            for game in range(3):
                for t in range(1, 10):
                    frame = 40 + 32 * t
                    key = f"{name}-2025-artificial-match-{game}"
                    actor = "A" if t % 2 else "B"
                    right = t % 3 == 0
                    a_pos = [-.3 + .17 * t, 1.2 + .55 * t * (.82 if game == 0 else 1)]
                    b_pos = [1.4 - .19 * t, 6.4 - .56 * t]
                    current, other = (a_pos, b_pos) if actor == "A" else (b_pos, a_pos)
                    row = {
                        "match_id": key, "set_id": 1, "rally_ord": 1, "rally_id": f"{key}:1:1",
                        "stroke_no": t, "frame": frame, "player": actor,
                        "side": "top" if actor == "A" else "bottom", "shot_type": "smash" if right else "drive",
                        "response_seconds": .22 + .02 * ((t + edition + game) % 5),
                        "response_valid": t > 1, "censored": False, "reason": "observed",
                        "amplitude": .2, "pre_count": 5, "trough_count": 8, "recovery_count": 15,
                        "actor_court_x": current[0], "actor_court_y": current[1],
                        "receiver_court_x": other[0], "receiver_court_y": other[1],
                    }
                    for role in ("actor", "receiver"):
                        row.update({
                            f"{role}_distance_m": .6, f"{role}_left_extension": .9,
                            f"{role}_right_extension": .86, f"{role}_box_height": 100.,
                            f"{role}_ground_pose_frame": frame - 3, f"{role}_pose_age_frames": 3,
                        })
                    observations.append(row)
        return run.attached_editions(pd.DataFrame(observations))

    def test_after_contact_recovery_data_affect_only_later_eligible_forecasts(self):
        raw = self.synthetic_contacts()
        hold = raw[run.EDITION].eq(run.REGISTERED_EDITIONS[0])
        match = raw.loc[hold, "match_id"].unique()[1]
        query = raw.loc[raw.match_id.eq(match)].copy()
        fit = fit_references(raw.loc[~hold])
        original, _ = blocks_for_event(query, fit)
        row = query.index[2]
        query.loc[row, "response_seconds"] = .5
        changed, _ = blocks_for_event(query, fit)
        pd.testing.assert_frame_equal(original[PRIMARY].loc[:row], changed[PRIMARY].loc[:row])
        self.assertGreater(
            float((original[PRIMARY][list(HISTORY)] - changed[PRIMARY][list(HISTORY)]).abs().sum().sum()), .0,
        )

    def test_missing_or_unverified_serve_does_not_carry_history_across_points(self):
        raw = self.synthetic_contacts()
        name = raw.match_id.iloc[0]
        earlier = raw.loc[raw.match_id.eq(name)].copy()
        later = earlier.assign(
            rally_ord=2, rally_id=f"{name}:1:2", frame=earlier.frame + 450,
            actor_ground_pose_frame=earlier.actor_ground_pose_frame + 450,
            receiver_ground_pose_frame=earlier.receiver_ground_pose_frame + 450,
        )
        branch = pd.concat([earlier, later], ignore_index=True)
        first_second = len(earlier)
        self.assertTrue(Contacts(branch).starts[first_second])
        self.assertFalse(Contacts(branch).between[first_second])
        branch.loc[first_second, "shot_type"] = "serve"
        self.assertFalse(Contacts(branch).starts[first_second])
        self.assertTrue(Contacts(branch).between[first_second])

    def test_four_event_predictions_fit_only_other_editions(self):
        raw = self.synthetic_contacts()
        folds = run.build_predictors(raw)
        scored = raw.assign(event=np.asarray(run.common.EVENTS)[np.arange(len(raw)) % 3])
        fit, result, gate, probability, support = run.conduct(raw, folds, scored)
        self.assertEqual(len(probability), len(raw))
        self.assertEqual(len(support), len(raw))
        for held, model in fit.items():
            self.assertTrue(all(not name.startswith(held) for name in model["training_matches"]))
            self.assertEqual(len(model["scored_matches"]), 3)
        paired = [row for row in result["paired_intervals"] if row["model"] == PRIMARY]
        self.assertEqual({row["reference"] for row in paired}, {BASE, TWIN})
        self.assertTrue(all(row["exact_compositions"] == 35 for row in paired))
        self.assertTrue(all(row["sign_flip_assignments"] == 16 for row in paired))
        self.assertFalse(gate["fresh_confirmatory_evidence"])


if __name__ == "__main__":
    unittest.main()
