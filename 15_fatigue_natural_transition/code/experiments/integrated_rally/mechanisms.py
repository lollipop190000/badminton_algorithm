"""Registered bilateral work, recovery, and action-selection mechanisms."""

import numpy as np
from scipy.special import expit, logit

P50 = np.array([348.25612593448403, 353.9675190394225])
NATURAL = "no_state"
CANDIDATES = (
    "budget_boundary", "coupled_stores", "critical_power", "direction_repeat",
    "braking_eccentric", "repeated_attack", "individual_capacity",
    "asymmetric_execution_reach", "protective_pacing", "integrated_capacity",
)
PAIRED = {name: f"{name}_typical" for name in CANDIDATES}
PACING = CANDIDATES
PACING_ONLY = "protective_pacing"
COUPLED = ("coupled_stores", "integrated_capacity")


def fill(load, impulse):
    return 1. - (1. - load) * np.exp(-impulse)


def advance(model, memory, dt, cost, displacement, previous, actor_a, attack, capacity, critical_rate):
    """Record a completed continuing movement; sides 0/1 always refer to fixed players."""
    work = cost / P50
    q0, q3 = work[:, :, 0], work[:, :, 1]
    dt = np.asarray(dt)[:, None]
    fatigue = memory[:, :, 0]
    if model == "budget_boundary":
        memory[:, :, :2] = memory[:, :, :2] * np.exp(-dt[:, :, None] / 180.) + work
    elif model in COUPLED:
        slow = memory[:, :, 1]
        fast_next = fill(fatigue * np.exp(-dt / 25.), q3 / (.45 * (1. - .5 * slow)))
        slow_next = fill(slow * np.exp(-dt / 150.), q3 * (.25 + .75 * fatigue) / 1.5)
        memory[:, :, 0], memory[:, :, 1] = fast_next, slow_next
    elif model == "critical_power":
        sustainable = critical_rate * dt
        recovery = np.maximum(0., 1. - q3 / np.maximum(sustainable, 1e-15))
        memory[:, :, 0] = fill(fatigue * np.exp(-dt * recovery / 30.), np.maximum(0., q3 - sustainable) / .45)
    elif model == "direction_repeat":
        x, y = displacement[:, :, 0], displacement[:, :, 1]
        direction = np.where(np.abs(x) >= np.abs(y), np.where(x < 0, 0, 1), np.where(y >= 0, 2, 3))
        has_move = np.hypot(x, y) > 1e-9
        impulse = (direction[:, :, None] == np.arange(4)[None, None, :]) * (q3 * has_move)[:, :, None]
        memory[:] = fill(memory * np.exp(-dt[:, :, None] / 45.), impulse / .45)
    elif model == "braking_eccentric":
        denominator = np.linalg.norm(displacement, axis=2) * np.linalg.norm(previous, axis=2)
        similarity = np.divide(np.sum(displacement * previous, axis=2), denominator,
                               out=np.ones_like(denominator), where=denominator > 1e-9)
        brake = (1. - np.clip(similarity, -1., 1.)) / 2.
        memory[:, :, 0] = fill(fatigue * np.exp(-dt / 75.), q3 * brake / .45)
    elif model == "repeated_attack":
        acting = np.column_stack((actor_a, ~actor_a))
        effort = q3 * acting * attack[:, None]
        memory[:, :, 0] = fill(fatigue * np.exp(-dt / 45.), effort / .35)
    elif model == "individual_capacity":
        memory[:, :, 0] = fill(fatigue * np.exp(-dt / 60.), q3 / capacity)
    elif model == "asymmetric_execution_reach":
        acting = np.column_stack((actor_a, ~actor_a))
        memory[:, :, 0] = fill(fatigue * np.exp(-dt / 35.), q0 * acting / .45)
        memory[:, :, 1] = fill(memory[:, :, 1] * np.exp(-dt / 75.), q3 * ~acting / .70)
    elif model == PACING_ONLY:
        memory[:, :, 0] = fill(fatigue * np.exp(-dt / 50.), q3 / .60)
    elif model not in (NATURAL, "budget_boundary"):
        raise ValueError(f"Unregistered fatigue dynamics: {model}")
    return memory


def by_role(values, actor_a):
    mask = np.asarray(actor_a, dtype=bool).reshape((-1,) + (1,) * (values.ndim - 1))
    return np.where(mask, values, values[:, ::-1])


def signals(model, memory, totals, actor_a, execution_pressure, receiving_pressure):
    """Use the controlling athlete's execution, the receiver's reach, and actor pacing."""
    if model == NATURAL:
        return np.zeros((len(memory), 4))
    if model == "budget_boundary":
        normalized = memory[:, :, :2]
        distance_to_boundary = .15 * np.logaddexp(0., (normalized - 1.) / .15)
        e, r = distance_to_boundary[..., 0], distance_to_boundary[..., 1]
    elif model in COUPLED:
        e = r = memory[:, :, 0] + .5 * memory[:, :, 1]
    elif model == "direction_repeat":
        e = r = .5 * memory.max(axis=2) + .5 * memory.mean(axis=2)
    elif model == "repeated_attack":
        e, r = memory[:, :, 0], np.zeros_like(memory[:, :, 0])
    elif model == "asymmetric_execution_reach":
        e, r = memory[:, :, 0], memory[:, :, 1]
    else:
        e = r = memory[:, :, 0]
    pacing = by_role(e, actor_a)[:, 0]
    movement = by_role(e if model == "repeated_attack" else r, actor_a)[:, 1]
    e = pacing.copy()
    r = by_role(r, actor_a)[:, 1]
    if model == "integrated_capacity":
        e = e * (1. + .5 * np.clip(execution_pressure, 0., 2.))
        r = r * (1. + .5 * np.clip(receiving_pressure, 0., 2.))
        movement = r
    if model == PACING_ONLY:
        e, r = np.zeros_like(e), np.zeros_like(r)
    return np.column_stack((e, r, pacing, movement))


def outcome_shift(baseline, shift):
    l, w, c = np.maximum(np.asarray(baseline), 1e-14).T
    loss = expit(logit(l / (l + w + c)) + shift[:, 0])
    receive = expit(np.log(w / c) + shift[:, 1])
    return np.column_stack((loss, (1. - loss) * receive, (1. - loss) * (1. - receive)))


def adjusted_policy(pi, reduction, attack):
    log_shift = -np.asarray(reduction)[:, None] * np.asarray(attack)[None, :]
    stable = np.exp(log_shift - log_shift.max(axis=1, keepdims=True)) * pi
    return stable / stable.sum(axis=1, keepdims=True)


def adjusted_zones(reference, reduction, movement_challenge):
    """Reweight longer-demand case actions, preserving supported zone targets."""
    baseline = np.asarray(reference)
    boost = -np.asarray(reduction)[:, None] * movement_challenge
    weighted = np.exp(boost - boost.max(axis=1, keepdims=True)) * baseline
    return weighted / weighted.sum(axis=1, keepdims=True)
