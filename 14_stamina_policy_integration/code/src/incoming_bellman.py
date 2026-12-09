"""M0 Bellman recursion with a per-recommendation penalty in terminal reward units.

Canonical A is the focal player. Its value has one plane per incoming shot.
The fixed opponent's value has a single plane because its response distribution
and hazards are independent of its incoming shot. Only continuing edges carry
their chosen shot into the next decision.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit, prange
from scipy.special import expit

from src.budget_value_grid import ensure_grid_space
from src.energy_strategy import _choose
from src.stamina_bellman import StaminaValueGrid, _grid_edges, _sigmoid


def _check_penalty(kernel, penalty):
    penalty = np.ascontiguousarray(penalty, dtype=np.float64)
    shots, zones = kernel.costs.cost_a.shape[-2:]
    if (penalty.ndim != 3 or penalty.shape[0] != zones or penalty.shape[2] != shots
            or penalty.shape[1] not in (1, shots) or not np.isfinite(penalty).all()
            or np.any(penalty < 0.)):
        raise ValueError('Expected nonnegative finite penalties [zone, 1 or shots, response shot]')
    return penalty


@njit(cache=True)
def _incoming_cell(values, ia, ib, step_a, step_b, total_a, total_b, model, edges, penalty):
    terminal, odds, self_slope, opp_slope = model
    offsets, shots, successors, probabilities, ca, cb, floor_a, floor_b, frac_a, frac_b = edges
    histories = terminal.shape[1]
    zones, contexts, nshots = penalty.shape
    a, b = ia * step_a, ib * step_b
    spent_a, spent_b = max(0., total_a - a), max(0., total_b - b)
    opponent_contexts = probabilities.shape[1]
    result = np.empty((contexts + opponent_contexts) * histories)
    immediate = np.empty(nshots)
    best = np.empty(nshots)
    expectation = np.empty(opponent_contexts)
    for state in range(2 * histories):
        turn, history = state // histories, state % histories
        own, opp = (spent_a, spent_b) if turn else (spent_b, spent_a)
        for shot in range(nshots):
            logit = odds[turn, history, shot] - self_slope[shot] * own + opp_slope[shot] * opp
            immediate[shot] = terminal[turn, history, shot] * _sigmoid(logit if turn else -logit)
            best[shot] = -np.inf
        expectation[:] = 0.
        for e in range(offsets[state], offsets[state + 1]):
            shot = shots[e]
            if a <= ca[e] and b <= cb[e]:
                continuation = .5
            elif a <= ca[e] or b <= cb[e]:
                continuation = 1. if a > ca[e] else 0.
            else:
                i, j = max(0, ia - floor_a[e]), max(0, ib - floor_b[e])
                i1, j1 = min(i + 1, ia), min(j + 1, ib)
                fa, fb = frac_a[e], frac_b[e]
                index = successors[e]
                continuation = ((1. - fa) * ((1. - fb) * values[i, j, index, 0]
                                               + fb * values[i, j1, index, 0])
                                + fa * ((1. - fb) * values[i1, j, index, 0]
                                        + fb * values[i1, j1, index, 0]))
            score = immediate[shot] + (1. - terminal[turn, history, shot]) * continuation
            if turn:
                best[shot] = max(best[shot], score)
            else:
                for incoming in range(opponent_contexts):
                    expectation[incoming] += probabilities[e, incoming] * score
        if turn:
            zone = history % zones
            for incoming in range(contexts):
                value = -np.inf
                for shot in range(nshots):
                    value = max(value, best[shot] - penalty[zone, incoming, shot])
                result[incoming * histories + history] = value
        else:
            for incoming in range(opponent_contexts):
                result[(contexts + incoming) * histories + history] = expectation[incoming]
    return result


@njit(cache=True, parallel=True)
def _diagonal(values, diagonal, step_a, step_b, total_a, total_b, model, edges, penalty, implicit):
    lo, hi = max(1, diagonal - (values.shape[1] - 1)), min(diagonal - 1, values.shape[0] - 1)
    residuals = np.zeros(hi - lo + 1)
    for ia in prange(lo, hi + 1):
        ib = diagonal - ia
        current = values[ia, ib, :, 0]
        for _ in range(10000):
            updated = _incoming_cell(values, ia, ib, step_a, step_b, total_a, total_b, model, edges, penalty)
            difference = np.max(np.abs(updated - current))
            current[:] = updated
            if not implicit or difference <= 1e-11:
                break
        else:
            residuals[ia - lo] = np.inf
            continue
        if implicit:
            check = _incoming_cell(values, ia, ib, step_a, step_b, total_a, total_b, model, edges, penalty)
            residuals[ia - lo] = np.max(np.abs(check - current))
    return np.max(residuals)


@dataclass
class IncomingGrid:
    base: StaminaValueGrid
    histories: int
    contexts: int
    shots: int
    opponent_contexts: int = 1

    def query(self, history, controlled, previous_shot, own_remaining, opp_remaining):
        history, controlled, previous_shot = np.broadcast_arrays(history, controlled, previous_shot)
        if (not np.issubdtype(history.dtype, np.integer) or (history < 0).any()
                or (history >= self.histories).any() or not np.issubdtype(previous_shot.dtype, np.integer)
                or (previous_shot < 0).any() or (previous_shot >= self.shots).any()):
            raise ValueError('Invalid history or incoming mid-rally shot')
        own_plane = previous_shot if self.contexts > 1 else 0
        opponent_plane = self.contexts + (previous_shot if self.opponent_contexts > 1 else 0)
        index = np.where(controlled, own_plane, opponent_plane)
        return self.base.query(index * self.histories + history, own_remaining, opp_remaining)[..., 0]


def solve_grid(kernel, total_self, total_opp, penalty, intervals, storage_path=None, *,
               opponent_joint=None, progress=None):
    penalty = _check_penalty(kernel, penalty)
    n_a, n_b = (intervals, intervals) if isinstance(intervals, (int, np.integer)) else intervals
    if (min(n_a, n_b) < 2 or not np.isfinite([total_self, total_opp]).all()
            or min(total_self, total_opp) <= 0. or not getattr(kernel, 'exhaust', True)
            or getattr(kernel, 'strict_hazards', None) is not None):
        raise ValueError('Expected positive budgets and a fixed-Q exhaustion kernel')
    histories = kernel.joint.shape[1]
    _, contexts, shots = penalty.shape
    zones = penalty.shape[0]
    opponent_contexts = 1
    edge_kernel = kernel
    if opponent_joint is not None:
        opponent_joint = np.asarray(opponent_joint, dtype=np.float64)
        if (opponent_joint.shape != (zones**2, shots, shots * zones)
                or not np.isfinite(opponent_joint).all() or (opponent_joint < 0.).any()):
            raise ValueError('Invalid opponent response probabilities')
        np.testing.assert_allclose(opponent_joint.sum(axis=-1), 1., atol=1e-12, rtol=0)
        opponent_contexts = shots
        joint = kernel.joint.copy()
        # Compile the union of possible opponent actions across all incoming shots.
        joint[0] = opponent_joint.mean(axis=1)[np.arange(histories) % (zones**2)]
        edge_kernel = SimpleNamespace(joint=joint, masks=kernel.masks, costs=kernel.costs,
                                      terminal_mass=kernel.terminal_mass)
    states = (contexts + opponent_contexts) * histories
    shape = (n_a + 1, n_b + 1, states, 1)
    if storage_path is None:
        values = np.zeros(shape, dtype=np.float64)
    else:
        path = Path(storage_path)
        if path.exists():
            raise FileExistsError(path)
        short = min(n_a, n_b)
        extra = ((n_a + 1) * (n_b + 1) - (short + 1)**2) * states * 8
        ensure_grid_space(path.parent, short, states, additional_bytes=extra)
        values = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=shape)
    values[0, 0] = .5
    values[1:, 0] = 1.
    values[0, 1:] = 0.
    step_a, step_b = total_self / n_a, total_opp / n_b
    edges = list(_grid_edges(edge_kernel, 1, step_a, step_b))
    next_turn, next_history = np.divmod(edges[2], histories)
    next_plane = np.where(next_turn == 1, edges[1] if contexts > 1 else 0,
                          contexts + (edges[1] if opponent_contexts > 1 else 0))
    edges[2] = next_plane * histories + next_history
    if opponent_joint is None:
        edges[3] = np.ascontiguousarray(edges[3][:, None])
    else:
        opponent_edges = edges[0][histories]
        source = np.repeat(np.arange(histories), np.diff(edges[0][:histories + 1]))
        action = edges[1][:opponent_edges] * zones + next_history[:opponent_edges] % zones
        edges[3] = np.ascontiguousarray(opponent_joint[source % (zones**2), :, action])
    edges = tuple(edges)
    model = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in
                  (kernel.terminal_mass, kernel.log_odds, kernel.self_slope, kernel.opp_slope))
    implicit = bool(((edges[4] < step_a) & (edges[5] < step_b)).any())
    maximum = 0.
    try:
        for diagonal in range(2, n_a + n_b + 1):
            residual = _diagonal(values, diagonal, step_a, step_b, total_self, total_opp,
                                 model, edges, penalty, implicit)
            if not np.isfinite(residual) or residual > 1e-10:
                raise RuntimeError(f'Bellman residual {residual} on diagonal {diagonal}')
            maximum = max(maximum, residual)
            if progress is not None and (diagonal == 2 or diagonal % 10 == 0 or diagonal == n_a + n_b):
                progress(diagonal, n_a + n_b)
    except BaseException:
        if isinstance(values, np.memmap):
            values._mmap.close()
        raise
    base = StaminaValueGrid(values, float(total_self), float(total_opp), 'A', maximum, 'incoming')
    return IncomingGrid(base, histories, contexts, shots, opponent_contexts)


class IncomingPolicy:
    def __init__(self, kernel, grid, penalty, focal_parity=1):
        self.kernel = kernel
        self.grid = grid
        self.penalty = _check_penalty(kernel, penalty)
        if focal_parity not in (0, 1) or grid.contexts != self.penalty.shape[1]:
            raise ValueError('Invalid focal player or penalty shape')
        self.focal_parity = focal_parity

    def _scores(self, history, turn, a, b, previous):
        """Vectorized action values in canonical (self=A, opponent=B) orientation."""
        kernel, grid = self.kernel, self.grid
        own_load, opp_load = grid.base.budget_a - a, grid.base.budget_b - b
        hitter_load = np.where(turn == 1, own_load, opp_load)
        other_load = np.where(turn == 1, opp_load, own_load)
        odds = kernel.log_odds[turn, history] - hitter_load[:, None] * kernel.self_slope + other_load[:, None] * kernel.opp_slope
        mass = kernel.terminal_mass[turn, history]
        win = mass * expit(np.where(turn[:, None] == 1, odds, -odds))
        ca, cb = kernel.costs.cost_a[turn, history], kernel.costs.cost_b[turn, history]
        aa, bb = a[:, None, None] - ca, b[:, None, None] - cb
        shots, zones = ca.shape[-2:]
        dest = (history % (zones**2))[:, None, None] * zones + np.arange(zones)
        next_value = grid.query(dest, (turn == 0)[:, None, None], np.arange(shots)[None, :, None],
                                np.maximum(0., aa), np.maximum(0., bb))
        continuation = np.where((aa <= 0.) | (bb <= 0.), np.where((aa <= 0.) & (bb <= 0.), .5, aa > 0.), next_value)
        values = win[:, :, None] + (1. - mass[:, :, None]) * continuation
        adjustment = self.penalty[history % zones, previous if grid.contexts > 1 else 0]
        return (values - (turn == 1)[:, None, None] * adjustment[:, :, None]).reshape(len(a), shots * zones)

    def choose(self, history, parity, remaining_a, remaining_b, previous_shot):
        arrays = np.broadcast_arrays(history, parity, remaining_a, remaining_b, previous_shot)
        h, r, a, b, prev = [np.asarray(x).ravel() for x in arrays]
        if (not np.issubdtype(h.dtype, np.integer) or np.any((h < 0) | (h >= self.grid.histories))
                or not np.issubdtype(prev.dtype, np.integer) or np.any((prev < 0) | (prev >= self.grid.shots))
                or np.any(r != self.focal_parity)):
            raise ValueError('Expected supported focal-turn history and incoming shot')
        if self.focal_parity == 0:
            a, b = b, a
        if (not np.isfinite(a).all() or not np.isfinite(b).all() or np.any((a <= 0) | (a > self.grid.base.budget_a))
                or np.any((b <= 0) | (b > self.grid.base.budget_b))):
            raise ValueError('Remaining budgets outside positive scenario domain')
        result = np.empty(h.size, dtype=np.int32)
        for start in range(0, h.size, 256):
            sl = slice(start, start + 256)
            scores = self._scores(h[sl], np.ones(len(h[sl]), dtype=int), a[sl], b[sl], prev[sl])
            costs = self.kernel.costs.cost_a[1, h[sl]].reshape(scores.shape)
            result[sl] = [_choose(v, self.kernel.masks[i], cost, self.kernel.counts[i])
                          for v, i, cost in zip(scores, h[sl], costs)]
        return result.reshape(arrays[0].shape)


def sampled_residual(kernel, grid, penalty, seed, samples=128, *, opponent_joint=None):
    """Independent full-action Bellman operator at randomly sampled positive grid nodes."""
    rng = np.random.default_rng(seed)
    h = rng.integers(grid.histories, size=samples)
    turn = rng.integers(2, size=samples)
    prev = rng.integers(grid.shots, size=samples)
    na, nb = np.array(grid.base.values.shape[:2]) - 1
    a = rng.integers(1, na + 1, size=samples) * (grid.base.budget_a / na)
    b = rng.integers(1, nb + 1, size=samples) * (grid.base.budget_b / nb)
    a, b = np.minimum(a, grid.base.budget_a), np.minimum(b, grid.base.budget_b)
    scores = IncomingPolicy(kernel, grid, penalty)._scores(h, turn, a, b, prev)
    probabilities = kernel.joint[turn, h]
    if opponent_joint is not None:
        probabilities = opponent_joint[h % (penalty.shape[0]**2), prev]
    expected = np.where(turn == 1, np.where(kernel.masks[h], scores, -np.inf).max(axis=-1),
                        (probabilities * scores).sum(axis=-1))
    return float(np.max(np.abs(grid.query(h, turn == 1, prev, a, b) - expected)))
