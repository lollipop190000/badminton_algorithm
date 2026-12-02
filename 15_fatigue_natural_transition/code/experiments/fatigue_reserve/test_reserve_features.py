"""Tests for pre-contact reserve, named roles and grouped movement calibration."""

import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


def contacts():
    rows = []
    for match in ("m0", "m1", "m2"):
        for r, start in ((1, 10.), (2, 25.), (4, 50.)):
            for i in range(6):
                rows.append({
                    "match_id": match, "set_id": 1, "rally_id": str(r), "rally_ord": r,
                    "stroke_no": i + 1, "time": start + i, "actor_a": (i % 2 == 0),
                    "shot": ["serve", "drop", "high_clear", "smash", "push", "hairpin"][i],
                    "player_a": "A", "player_b": "B", "history_valid": True, "rally_link": i == 0 and r == 2,
                    "a_x": .4 * i, "b_x": .25 * i, "a_y": .2 * i, "b_y": .35 * i,
                })
    return pd.DataFrame(rows)


class ReserveFeatureTest(unittest.TestCase):
    def test_registered_controls_drop_only_history_coefficients(self):
        from reserve_features import ABLATIONS, CANDIDATES, HISTORY_COLUMNS, fit_features

        x = contacts()
        fit = fit_features(x)
        matrices = fit.transform(x, crossfit=True)
        self.assertEqual(len(CANDIDATES), 10)
        for model, no_load in ABLATIONS.items():
            assert_frame_equal(matrices[model].drop(columns=list(HISTORY_COLUMNS)), matrices[no_load])
            self.assertTrue(np.isfinite(matrices[model].to_numpy()).all())

    def test_current_work_does_not_enter_its_prior_reserve(self):
        from reserve_features import CANDIDATES, _Sequence, _history

        x = contacts().loc[:17]
        seq = _Sequence(x)
        effort = np.where(seq.live[:,None], np.ones((len(x),2)), 0.)
        full = _history(seq, effort)
        effort[4] = [4., 4.]
        changed = _history(seq, effort)
        for model in CANDIDATES[:-1]:
            np.testing.assert_array_equal(full[model][4], changed[model][4])
        self.assertNotEqual(full["fatigue_susceptibility"][4,0,0], changed["fatigue_susceptibility"][4,0,0])
        self.assertGreater(changed["rally_ledger"][5,0,0], full["rally_ledger"][5,0,0])

    def test_certified_break_carries_state_and_unknown_break_censors_it(self):
        from reserve_features import _Sequence, _history

        x = contacts().loc[:17]
        seq = _Sequence(x)
        effort = np.where(seq.live[:,None], np.ones((len(x),2)), 0.)
        result = _history(seq, effort)
        self.assertEqual(result["rally_ledger"][6,0,0], 0.)
        self.assertGreater(result["work_rest_recovery"][6,0,0], 0.)
        self.assertGreater(result["previous_bout"][6,0,0], 0.)
        self.assertEqual(result["work_rest_recovery"][12,0,0], 0.)
        self.assertEqual(result["previous_bout"][12,0,0], 0.)

    def test_coordinate_proxy_is_cross_fitted_by_whole_match(self):
        from reserve_features import INSTANT_CONTROL, fit_features

        x = contacts()
        changed = x.copy()
        held = x.match_id.eq("m0")
        changed.loc[held, ["a_x", "b_x"]] *= 20.
        fit = fit_features(x)
        other = fit_features(changed)
        self.assertNotEqual(fit.to_state(), other.to_state())
        expected = fit.transform(x, models=(INSTANT_CONTROL,), crossfit=True)[INSTANT_CONTROL]
        actual = other.transform(changed, models=(INSTANT_CONTROL,), crossfit=True)[INSTANT_CONTROL]
        assert_frame_equal(expected.loc[held], actual.loc[held])

    def test_score_blind_prefix_and_deployment_roundtrip(self):
        from reserve_features import FeatureTransformer, PREDICTOR_COLUMNS, fit_features

        x = contacts()
        predictor = x.loc[:10, list(PREDICTOR_COLUMNS)]
        model = fit_features(x)
        restored = FeatureTransformer.from_state(json.loads(json.dumps(model.to_state(), allow_nan=False)))
        changed = predictor.copy()
        changed.loc[9:, "time"] *= 500
        changed.loc[9:, "shot"] = "other"
        changed["event"] = "W1"
        changed["a_x"] = 99999.
        a, b, prefix = (restored.transform(data) for data in (predictor, changed, predictor.loc[:8]))
        for name, matrix in a.items():
            assert_frame_equal(matrix.loc[:8], b[name].loc[:8])
            assert_frame_equal(matrix.loc[:8], prefix[name])


if __name__ == "__main__":
    unittest.main()
