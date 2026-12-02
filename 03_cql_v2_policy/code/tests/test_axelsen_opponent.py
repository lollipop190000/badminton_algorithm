import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.axelsen_opponent import load_profile, with_axelsen_opponent


@dataclass
class Kernel:
    joint: np.ndarray
    hazards: object
    masks: object
    costs: object


class AxelsenOpponentTests(unittest.TestCase):
    def test_replaces_one_roles_probabilities_without_changing_the_environment(self):
        pi = np.full((2, 4096, 8), 1 / 8)
        target = np.full((2, 4096, 8, 16), 1 / 16)
        axelsen_pi = pi[0].copy()
        axelsen_pi[:, 0] = 0.25
        axelsen_pi[:, 1] = 0
        axelsen_target = target[0].copy()
        axelsen_target[:, :, 0] = 0.125
        axelsen_target[:, :, 1] = 0
        system = SimpleNamespace(transition=SimpleNamespace(pi=pi, T=target))
        kernel = Kernel((pi[..., None] * target).reshape(2, 4096, 128), object(), object(), object())

        left_system, left = with_axelsen_opponent(system, kernel, (axelsen_pi, axelsen_target), 0)
        right_system, right = with_axelsen_opponent(system, kernel, (axelsen_pi, axelsen_target), 1)
        np.testing.assert_array_equal(left.joint, right.joint[::-1])
        np.testing.assert_array_equal(left.joint[1], kernel.joint[1])
        np.testing.assert_array_equal(left_system.transition.pi[0], axelsen_pi)
        np.testing.assert_array_equal(right_system.transition.T[1], axelsen_target)
        np.testing.assert_array_equal(system.transition.pi, pi)
        self.assertIs(left.hazards, kernel.hazards)
        self.assertIs(right.masks, kernel.masks)
        self.assertIs(right.costs, kernel.costs)

    def test_load_rejects_probabilities_that_do_not_sum_to_one(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "profile.npz"
            np.savez(path, pi=np.zeros((4096, 8)), target=np.full((4096, 8, 16), 1 / 16))
            with self.assertRaisesRegex(ValueError, "Invalid shot"):
                load_profile(path)
