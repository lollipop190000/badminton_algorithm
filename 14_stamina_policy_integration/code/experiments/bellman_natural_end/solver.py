"""Natural-end Bellman values with capped accumulated load."""

from math import exp

import numpy as np
from numba import njit, prange


@njit(inline='always')
def _sigmoid(x):
    if x >= 0:
        return 1 / (1 + exp(-x))
    y = exp(x)
    return y / (1 + y)


@njit
def _update(values, i, j, terminal, immediate, edges, focal):
    offsets, shots, successors, probabilities, ca, cb, floor_a, floor_b, frac_a, frac_b = edges
    histories = terminal.shape[1]
    updated = np.empty(2 * histories)
    for state in range(len(updated)):
        turn, history = state // histories, state % histories
        controlled = turn == focal
        value = -1. if controlled else 0.
        for e in range(offsets[state], offsets[state + 1]):
            a, b = max(0, i - floor_a[e]), max(0, j - floor_b[e])
            fa, fb = frac_a[e], frac_b[e]
            aa, bb = min(i, max(0, i - floor_a[e] + 1)), min(j, max(0, j - floor_b[e] + 1))
            nxt = successors[e]
            following = ((1 - fa) * ((1 - fb) * values[a, b, nxt, 0] + fb * values[a, bb, nxt, 0])
                         + fa * ((1 - fb) * values[aa, b, nxt, 0] + fb * values[aa, bb, nxt, 0]))
            shot = shots[e]
            score = immediate[state, shot] + (1 - terminal[turn, history, shot]) * following
            if controlled:
                value = max(value, score)
            else:
                value += probabilities[e] * score
        updated[state] = value
    return updated


@njit(parallel=True)
def _diagonal(values, diagonal, terminal, odds, own_slope, other_slope, edges, cap, focal):
    n = values.shape[0] - 1
    lo, hi = max(0, diagonal - n), min(n, diagonal)
    residuals = np.full(hi - lo + 1, np.inf)
    histories = terminal.shape[1]
    for i in prange(lo, hi + 1):
        j = diagonal - i
        load_a, load_b = cap * (1 - i / n), cap * (1 - j / n)
        immediate = np.empty((2 * histories, terminal.shape[2]))
        for state in range(2 * histories):
            turn, history = state // histories, state % histories
            own, other = (load_a, load_b) if turn == 1 else (load_b, load_a)
            sign = 1. if turn == focal else -1.
            for shot in range(terminal.shape[2]):
                logit = odds[turn, history, shot] - own_slope[shot] * own + other_slope[shot] * other
                immediate[state, shot] = terminal[turn, history, shot] * _sigmoid(sign * logit)
        current = values[i, j, :, 0]
        if i > 0:
            current[:] = values[i - 1, j, :, 0]
        elif j > 0:
            current[:] = values[i, j - 1, :, 0]
        for _ in range(10000):
            updated = _update(values, i, j, terminal, immediate, edges, focal)
            delta = np.max(np.abs(updated - current))
            current[:] = updated
            if delta <= 1e-11:
                checked = _update(values, i, j, terminal, immediate, edges, focal)
                residuals[i - lo] = np.max(np.abs(checked - current))
                break
    return np.max(residuals)


def load_values(terminal, odds, own_slope, other_slope, edges, cap, intervals, focal):
    """Indices measure distance to the load cap. At zero, play still continues."""
    values = np.full((intervals + 1, intervals + 1, 2 * terminal.shape[1], 1), .5)
    maximum = 0.
    for diagonal in range(2 * intervals + 1):
        residual = _diagonal(values, diagonal, terminal, odds, own_slope, other_slope, edges, cap, focal)
        if not np.isfinite(residual) or residual > 1e-10:
            raise RuntimeError(f'Natural-end Bellman residual at diagonal {diagonal}: {residual}')
        maximum = max(maximum, residual)
    return values, maximum
