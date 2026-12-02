import unittest

import numpy as np
import pandas as pd

from rally_data import SHOT_NAMES
from transition_kernel import fit_kernel, training_transitions


def training_fixture():
    rows = []
    for i, shot in enumerate(SHOT_NAMES):
        for repeat in range(2):
            for t in range(1, 6):
                rows.append(dict(match_id="fit-only", set_id=1, rally_id=f"{i}:{repeat}", stroke_no=t,
                                 split="train", time=t*(.25+.07*i), actor_a=t%2==1,
                                 shot=shot if t in (4,5) else "drive", zone=1+i if t==4 else 4,
                                 a_x=.1*t, a_y=.4*t, b_x=.3*t, b_y=.2*t, event="W1" if t==5 else "C2"))
    return pd.DataFrame(rows)


class TransitionKernelTest(unittest.TestCase):
    def test_training_requires_train_only(self):
        frame = training_fixture()
        frame.loc[0,"split"] = "validation"
        with self.assertRaises(ValueError):
            fit_kernel(frame, include_published=False)

    def test_transition_does_not_cross_boundaries(self):
        frame = training_fixture()
        rows = training_transitions(frame)
        self.assertEqual(len(rows), 32)
        donor = rows.loc[rows.event.eq(2)]
        self.assertEqual(len(donor), 16)
        np.testing.assert_allclose(donor.receiver_dx, .1)
        np.testing.assert_allclose(donor.actor_dx, .3)

    def test_donor_is_a_coherent_shot_specific_patch(self):
        fit = fit_kernel(training_fixture(), include_published=False)
        shots = np.arange(8)
        step = fit.draw_movement(np.zeros(8,int), shots, np.linspace(0.,.9,8))
        np.testing.assert_array_equal(step.zone, np.arange(1,9))
        np.testing.assert_allclose(step.dt, .25 + .07 * shots)
        np.testing.assert_allclose(step.actor_end_x-step.actor_start_x, step.actor_dx)
        np.testing.assert_allclose(fit.action_prob(np.array([0,4095]), np.array([4,20])).sum(axis=1), 1.)
        np.testing.assert_allclose(fit.event_prob(np.zeros(8,int), shots).sum(axis=1), 1.)

    def test_forced_unsupported_zone_cannot_change_action(self):
        fit = fit_kernel(training_fixture(), include_published=False)
        with self.assertRaises(ValueError):
            fit.draw_movement(np.array([0]), np.array([0]), np.array([.2]), np.array([2]))


if __name__ == "__main__":
    unittest.main()
