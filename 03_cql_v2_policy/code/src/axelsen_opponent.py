"""Inject a fixed, player-specific shot and destination table into the comparison."""
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np


def load_profile(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"pi", "target"}:
            raise ValueError("Unexpected Axelsen profile arrays")
        pi = archive["pi"]
        target = archive["target"]
    for name, array, shape in (
        ("shot", pi, (4096, 8)),
        ("destination", target, (4096, 8, 16)),
    ):
        if array.dtype != np.float64 or array.shape != shape:
            raise ValueError(f"Unexpected {name} profile type or shape")
        if not np.isfinite(array).all() or (array < 0).any() or not np.allclose(array.sum(axis=-1), 1, atol=1e-12, rtol=0):
            raise ValueError(f"Invalid {name} profile probabilities")
    return pi, target


def with_axelsen_opponent(system, kernel, profile, opponent_parity):
    if opponent_parity not in (0, 1):
        raise ValueError("Opponent parity must be 0 or 1")
    pi, target = profile
    transition = copy(system.transition)
    transition.pi = transition.pi.copy()
    transition.T = transition.T.copy()
    transition.pi[opponent_parity] = pi
    transition.T[opponent_parity] = target

    personalized_system = copy(system)
    personalized_system.transition = transition
    joint = (transition.pi[..., None] * transition.T).reshape(kernel.joint.shape)
    return personalized_system, replace(kernel, joint=joint)
