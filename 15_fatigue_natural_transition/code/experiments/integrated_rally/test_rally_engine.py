"""Synthetic checks for natural stop precedence, common draws and uncensored lengths."""

import unittest

import numpy as np
import pandas as pd

from rally_engine import (
    counter_uniform, fixed_player_payoff, histogram, initialize, probabilities_action, probabilities_zone,
    sample_categorical, simulate_many,
)
from mechanisms import CANDIDATES, NATURAL, advance, signals
from transition_kernel import Movement


class RolloutArithmeticTest(unittest.TestCase):
    def test_random_counter_is_case_replica_and_channel_specific(self):
        key = np.array([14, 18, 28, 14], dtype=np.uint64)
        replicas = np.array([0, 1, 0, 0], dtype=np.uint64)
        shared = counter_uniform(key, replicas, 7, 2, 20261202)
        other = counter_uniform(key, replicas, 7, 3, 20261202)
        self.assertEqual(shared[0], shared[3])
        self.assertFalse(np.array_equal(shared, other))
        np.testing.assert_array_equal(shared[[2, 0]], counter_uniform(key[[2, 0]], replicas[[2, 0]], 7, 2, 20261202))
        self.assertTrue(((shared >= 0.) & (shared < 1.)).all())

    def test_probabilities_with_zero_mass_are_sampled_in_order(self):
        p = np.array([[0., 1., 0.], [.2, .2, .6], [0., 0., 1.]])
        np.testing.assert_array_equal(sample_categorical(p, np.array([0., .4, 0.])), [1, 2, 2])

    def test_actor_loss_and_win_relabel_to_fixed_side(self):
        out = fixed_player_payoff(np.array([0, 1, 0, 1]), np.array([True, True, False, False]))
        np.testing.assert_array_equal(out, [0., 1., 1., 0.])

    def test_histogram_retains_pre_hit_exhaustion_bin(self):
        self.assertEqual(histogram([0, 3, 3, 7]), [.25, 0., 0., .50, 0., 0., 0., .25])


class Deterministic:
    def __init__(self, events=(0., 1., 0.), cost=0.):
        self.event = np.array(events)
        self.cost = cost

    def action_prob(self, states, stage=None):
        return np.full((len(states), 8), .125)

    def event_prob(self, states, shots):
        return np.broadcast_to(self.event, (len(states), 3))

    def zone_prob(self, states, shots):
        return np.full((len(states), 16), .0625)

    def zone_distance(self, states, shots):
        reference = np.column_stack((np.linspace(2., .2, 16), np.linspace(.20, 2., 16)))
        return np.broadcast_to(reference, (len(states), 16, 2))

    def motion_pressure(self, states, shots):
        return np.column_stack((np.ones(len(states)), .25 * shots))

    def draw_movement(self, states, shots, u, zones=None):
        col = np.zeros(len(states))
        coast = col + 3.
        return Movement(zones, col + .55, col, col - 1., col, col + 1.,
                        col, coast, col, coast - 1., col, coast, col, coast + 1.,
                        *(col + self.cost for _ in range(4)), col.astype(int) + 10)


def opening():
    return pd.DataFrame({
        "match_id": ["match"], "set_id": [1], "rally_id": ["match:1"], "entry_id": ["case-key"],
        "split": ["synthetic"], "player_a": ["a"], "player_b": ["b"], "state_i": [0],
        "actor_a": [False], "source_a_is_server": [False], "elapsed": [2.],
        "a_x": [0.], "a_y": [3.], "b_x": [0.], "b_y": [3.],
        "open_m0_a": [10.], "open_m0_b": [10.], "open_m3_a": [10.], "open_m3_b": [10.],
    })


class MechanicsRolloutTest(unittest.TestCase):
    def test_every_model_changes_both_policy_and_physical_destination_at_fixed_geometry(self):
        common = initialize(opening(), Deterministic(), NATURAL, 1, {})
        kernel = Deterministic()
        row = np.array([6])
        intensity = {"u": [0.], "x": [1.], "u_scale": [1.], "x_scale": [1.]}
        for name in CANDIDATES:
            fitted = {"receiver_distance_reference": 1.,
                      name: {"pacing": intensity, "movement": intensity}}
            base_shots = probabilities_action(common, name, kernel, fitted, None)
            base_zones = probabilities_zone(common, row, name, kernel, fitted, None)
            strained = common.take([0])
            strained.actual_memory[:] = .7
            altered_shots = probabilities_action(strained, name, kernel, fitted, None)
            altered_zones = probabilities_zone(strained, row, name, kernel, fitted, None)
            self.assertLess(altered_shots[0, 6], base_shots[0, 6], name)
            self.assertLess(altered_zones[0, -1], base_zones[0, -1], name)
            np.testing.assert_allclose(altered_shots.sum(axis=1), 1.)
            np.testing.assert_allclose(altered_zones.sum(axis=1), 1.)

    def test_integrated_receiver_motion_reads_the_shot_challenge(self):
        memory = np.full((2, 2, 4), .5)
        signal = signals("integrated_capacity", memory, np.zeros((2, 2, 2)),
                         np.array([True, True]), np.ones(2), np.array([0., 2.]))
        self.assertEqual(signal[0, 2], signal[1, 2])
        self.assertEqual(2. * signal[0, 3], signal[1, 3])
        np.testing.assert_array_equal(signal[:, 1], signal[:, 3])

    def test_budget_boundary_recovers_over_generated_rest(self):
        memory = np.full((1, 2, 4), 1.)
        motion = np.zeros((1, 2, 2))
        advance("budget_boundary", memory, [180.], np.zeros((1, 2, 2)), motion, motion,
                np.array([True]), np.array([False]), np.ones((1, 2)), 1.)
        np.testing.assert_allclose(memory[:, :, :2], np.exp(-1.))

    def test_natural_stop_has_priority_and_cannot_become_budget_loss(self):
        bands = {"hard_M0_P50": 12.}
        origin = opening()
        event = simulate_many(origin, Deterministic((0., 1., 0.), 60.),
                              [NATURAL, "hard_M0_P50"], budgets=bands, replicas=16)
        self.assertTrue(event.p_a_win.eq(0.).all())  # fourth striker is the returner.
        self.assertTrue(event.p_yes_tie.eq(0.).all())
        self.assertTrue(event.expected_remaining.eq(1.).all())
        hard = simulate_many(origin, Deterministic((0., 0., 1.), 60.),
                             ["hard_M0_P50"], budgets=bands, replicas=16)
        self.assertEqual(hard.p_yes_tie.iloc[0], 1.)
        self.assertEqual(hard.p_a_win.iloc[0], .5)
        self.assertEqual(hard.first_continuations.iloc[0], 16)
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            simulate_many(origin, Deterministic((0., 0., 1.)), [NATURAL], replicas=16, max_turns=2)

    def test_archived_policy_events_and_draw_share_original_nonserver_parity(self):
        class Locked(Deterministic):
            def __init__(self):
                super().__init__((0., 0., 1.), 60.)
                self.calls = []

            def published_action_prob(self, states, actor_a):
                self.calls.append(("act", np.asarray(actor_a).all()))
                return self.action_prob(states)

            def published_event_prob(self, states, shots, actor_a, spent_a, spent_b, model_id, *, environment):
                self.calls.append(("event", np.asarray(actor_a).all()))
                self.assert_order(spent_a, spent_b)
                self.environment = environment
                return self.event_prob(states, shots)

            def published_zone_prob(self, states, shots, actor_a):
                self.calls.append(("zone", np.asarray(actor_a).all()))
                return self.zone_prob(states, shots)

            def published_draw(self, states, shots, actor_a, u, model_id):
                self.calls.append(("draw", np.asarray(actor_a).all()))
                return self.draw_movement(states, shots, u, zones=np.ones(len(shots), dtype=int))

            @staticmethod
            def assert_order(spent_a, spent_b):
                np.testing.assert_array_equal(spent_a, 14.)
                np.testing.assert_array_equal(spent_b, 11.)

        kernel = Locked()
        entries = opening().assign(arch_open_m0_a=11., arch_open_m0_b=14.)
        records = simulate_many(entries, kernel, ["archived_C_hard_M0_P50"],
                                budgets={"hard_M0_P50": 40.}, replicas=16)
        self.assertTrue(all(flag for _, flag in kernel.calls))
        self.assertCountEqual({kind for kind, _ in kernel.calls}, {"act", "event", "zone", "draw"})
        self.assertEqual(kernel.environment, "C")
        self.assertEqual(records.p_yes_tie.iloc[0], 1.)


if __name__ == "__main__":
    unittest.main()
