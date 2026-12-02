"""Batched, coupled simulations of complete rallies from a shared pre-action opening."""

from dataclasses import dataclass, fields
import hashlib

import numpy as np
import pandas as pd

from mechanisms import (
    CANDIDATES, NATURAL, PACING, PAIRED, adjusted_policy, adjusted_zones, advance, by_role, outcome_shift, signals,
)

DEFAULT_SEED = 20261202
DEFAULT_REPLICAS = 1024
OPERATIONAL_LIMIT = 10000
ATTACK_NAMES = {"smash", "push", "push_rush", "rush"}
KEY = ["match_id", "set_id", "rally_id"]
LIMIT_X, LIMIT_Y = 2.59, 6.7


def counter_uniform(case, trial, step, stream, seed=DEFAULT_SEED):
    case = np.asarray(case, dtype=np.uint64)
    trial = np.asarray(trial, dtype=np.uint64)
    mask = 2 ** 64 - 1
    counter = (case ^ ((trial + np.uint64(1)) * np.uint64(0xD2B74407B1CE6E93))
               ^ np.uint64(((step + 1) * 0xBA5EDB01ABFD93E3) & mask)
               ^ np.uint64(((stream + 1) * 0x9E3779B97F4A7C15) & mask)
               ^ np.uint64(seed & mask))
    counter = (counter ^ (counter >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    counter = (counter ^ (counter >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    counter = counter ^ (counter >> np.uint64(31))
    return (counter >> np.uint64(11)).astype(float) / 2 ** 53


def sample_categorical(distribution, draw):
    cdf = np.cumsum(distribution, axis=1)
    cdf[:, -1] = 1.
    return np.sum(draw[:, None] >= cdf, axis=1)


def fixed_player_payoff(terminal, actor_a):
    """L0 loses the rally for the current actor and W1 wins it."""
    return ((terminal == 1) == np.asarray(actor_a, dtype=bool)).astype(float)


def histogram(values):
    values = np.asarray(values, dtype=np.int64)
    return (np.bincount(values) / len(values)).tolist()


def case_key(value):
    return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:8], "little")


def budgets_from_table(table):
    keep = table.loc[table.definition.eq("hybrid"), ["model_id", "percentile", "budget_J_per_kg"]]
    return {f"hard_{model[:2]}_P{int(q)}": float(cost) for model, q, cost in keep.itertuples(index=False, name=None)
            if q in (25, 50, 90)}


@dataclass
class PathState:
    i: np.ndarray
    actor_a: np.ndarray
    source_a_is_server: np.ndarray
    case: np.ndarray
    trial: np.ndarray
    turns: np.ndarray
    elapsed: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    previous_pressure: np.ndarray
    actual_total: np.ndarray
    usual_total: np.ndarray
    actual_memory: np.ndarray
    usual_memory: np.ndarray
    capacity: np.ndarray

    def take(self, index):
        return PathState(*(getattr(self, f.name)[index] for f in fields(self)))

    def put(self, index, subset):
        for f in fields(self):
            getattr(self, f.name)[index] = getattr(subset, f.name)


def hard_identity(model, budgets):
    archived = model.startswith("archived_")
    name = model.removeprefix("archived_").removeprefix("C_")
    if name not in budgets:
        return None
    cost_col = 0 if name.startswith("hard_M0_") else 1
    return archived, ("M0_v2" if cost_col == 0 else "M3_v2"), cost_col, budgets[name]


def reference_model(name):
    original = name.removesuffix("_typical")
    return original if original in CANDIDATES else NATURAL


def attacks(kernel):
    from rally_data import SHOT_NAMES
    return np.asarray([name in ATTACK_NAMES for name in SHOT_NAMES], dtype=bool)


def prefix_vector(openings, field, step, default=0.):
    name = f"{field}_{step}"
    return openings[name].to_numpy(dtype=float) if name in openings else np.full(len(openings), default)


def initialize(openings, kernel, technique, replicas, fitting):
    selector = np.repeat(np.arange(len(openings)), replicas)
    rows = openings.iloc[selector]
    n = len(rows)
    zero_cost = np.zeros((n, 2, 2))
    both_players = openings[["player_a", "player_b"]].astype(str).to_numpy()
    fit_capacity = fitting.get("capacities", {})
    known = np.asarray([[fit_capacity.get(name, 1.) for name in pair] for pair in both_players])
    capacity = np.repeat(known, replicas, axis=0)
    state = PathState(
        rows.state_i.to_numpy(dtype=int, copy=True), rows.actor_a.to_numpy(dtype=bool, copy=True),
        rows.source_a_is_server.to_numpy(dtype=bool, copy=True), np.repeat(np.asarray([case_key(v) for v in openings.entry_id], dtype=np.uint64), replicas),
        np.tile(np.arange(replicas, dtype=np.uint64), len(openings)),
        np.zeros(n, dtype=int), rows.elapsed.to_numpy(dtype=float, copy=True),
        rows[["a_x", "a_y", "b_x", "b_y"]].to_numpy(dtype=float, copy=True).reshape(-1, 2, 2),
        np.zeros((n, 2, 2)), np.zeros((n, 2)),
        zero_cost.copy(), zero_cost.copy(), np.zeros((n, 2, 4)), np.zeros((n, 2, 4)), capacity,
    )
    if technique == NATURAL:
        for j, mode in enumerate(("m0", "m3")):
            state.actual_total[:, :, j] = rows[[f"open_{mode}_a", f"open_{mode}_b"]].to_numpy(dtype=float)
        return state

    typical_prefix = np.asarray(fitting["prefix_typical"])
    for step in (1, 2, 3):
        prior_actor = np.full(n, step % 2 == 1, dtype=bool)
        shot = rows[f"opening_shot_{step}"].astype(str).isin(ATTACK_NAMES).to_numpy()
        incoming = np.stack([prefix_vector(rows, f"opening_{side}_d{axis}", step + 1) for side in ("a", "b")
                             for axis in ("x", "y")], axis=1).reshape(-1, 2, 2)
        work = np.stack([prefix_vector(rows, f"opening_{mode}_{side}", step) for side in ("a", "b")
                         for mode in ("m0", "m3")], axis=1).reshape(-1, 2, 2)
        typical = np.broadcast_to(typical_prefix[step - 1], work.shape)
        time = prefix_vector(rows, "opening_dt", step + 1)
        flag = f"opening_motion_valid_{step + 1}"
        if flag in rows:
            incoming = np.where(rows[flag].to_numpy(dtype=bool)[:, None, None], incoming, 0.)
        last = state.velocity
        advance(technique, state.actual_memory, time, work, incoming, last, prior_actor,
                shot, capacity, fitting["critical_rate"])
        advance(technique, state.usual_memory, time, typical, incoming, last, prior_actor,
                shot, capacity, fitting["critical_rate"])
        state.actual_total += work
        state.usual_total += typical
        state.velocity = np.where((time > 0.)[:, None, None], incoming, last)
        scaled_pressure = np.linalg.norm(incoming, axis=2) / np.maximum(time[:, None], .15)
        state.previous_pressure = np.where((time > 0.)[:, None], scaled_pressure, state.previous_pressure)
    expected = rows[["open_m0_a", "open_m3_a", "open_m0_b", "open_m3_b"]].to_numpy(dtype=float).reshape(-1, 2, 2)
    if not np.allclose(state.actual_total, expected, atol=1e-7, rtol=1e-8):
        raise ValueError("The measured pre-fourth prefix increments do not sum to the declared opening ledger")
    return state


def attack_signals(state, technique, kernel, shots=None):
    if technique == NATURAL:
        return np.zeros((len(state.i), 4)), np.zeros((len(state.i), 4))
    preceding = by_role(state.previous_pressure, state.actor_a)[:, 0]
    requested = np.zeros_like(preceding)
    if technique == "integrated_capacity" and shots is not None:
        requested = np.asarray(kernel.motion_pressure(state.i, shots))
        if requested.ndim == 2:
            requested = requested[:, 1]
        scale = np.asarray(getattr(kernel, "_pressure", [[1., 1.]]))
        requested = requested / max(.10, float(np.median(scale[:, 1])))
        preceding = preceding / max(.10, float(np.median(scale[:, 0])))
    actual = signals(technique, state.actual_memory, state.actual_total, state.actor_a, preceding, requested)
    median = signals(technique, state.usual_memory, state.usual_total, state.actor_a, preceding, requested)
    return actual, median


def adjust_signals(model, fitted, actual, median, channel):
    """Only the signed contrast X=actual−typical differs from the exact paired arm."""
    coef = fitted.get(model, {}).get(channel)
    if coef is None:
        count = 2 if channel == "terminal" else 1
        return np.zeros((len(actual), count))
    scope = {"terminal": slice(0, 2), "pacing": slice(2, 3), "movement": slice(3, 4)}[channel]
    u = median[:, scope] / coef["u_scale"]
    x = ((actual - median)[:, scope]) / coef["x_scale"]
    return u * coef["u"] + x * coef["x"]


def archival_actor(state):
    """Published policies use original source A/B, including their asymmetric focal mask."""
    return state.actor_a == state.source_a_is_server


def probabilities_action(state, model, kernel, fitted, hard):
    if hard is not None and hard[0]:
        return kernel.published_action_prob(state.i, archival_actor(state))
    pi = kernel.action_prob(state.i, 4 + state.turns)
    mechanism = reference_model(model)
    if mechanism in PACING:
        actual, median = attack_signals(state, mechanism, kernel)
        reduction = adjust_signals(model, fitted, actual, median, "pacing")[:, 0]
        pi = adjusted_policy(pi, reduction, attacks(kernel))
    return pi


def probabilities_event(state, shots, model, kernel, fitted, hard):
    if hard is not None and hard[0]:
        _, identity, cost_column, _ = hard
        source = by_role(state.actual_total[:, :, cost_column], state.source_a_is_server)
        environment = "C" if model.startswith("archived_C_") else "A"
        return kernel.published_event_prob(
            state.i, shots, archival_actor(state), source[:, 0], source[:, 1], identity, environment=environment,
        )
    base = kernel.event_prob(state.i, shots)
    mechanism = reference_model(model)
    if mechanism == NATURAL:
        return base
    actual, median = attack_signals(state, mechanism, kernel, shots)
    shift = adjust_signals(model, fitted, actual, median, "terminal")
    return outcome_shift(base, shift)


def zone_pressure(distances, reference):
    receiver_distance = np.asarray(distances)[:, :, 1]
    return np.clip(receiver_distance / max(float(reference), .10), 0., 3.)


def probabilities_zone(state, shots, model, kernel, fitted, hard):
    if hard is not None and hard[0]:
        return kernel.published_zone_prob(state.i, shots, archival_actor(state))
    base = kernel.zone_prob(state.i, shots)
    mechanism = reference_model(model)
    if mechanism == NATURAL:
        return base
    actual, median = attack_signals(state, mechanism, kernel, shots)
    reduction = adjust_signals(model, fitted, actual, median, "movement")[:, 0]
    movement = zone_pressure(kernel.zone_distance(state.i, shots), fitted["receiver_distance_reference"])
    return adjusted_zones(base, reduction, movement)


def forecast_first(state, model, kernel, fitted, hard):
    action = probabilities_action(state, model, kernel, fitted, hard)
    zones = np.zeros((len(action), 16))
    expected_distance = np.zeros((len(action), 2))
    for shot in range(action.shape[1]):
        row = np.full(len(action), shot)
        p_continue = probabilities_event(state, row, model, kernel, fitted, hard)[:, 2]
        given = probabilities_zone(state, row, model, kernel, fitted, hard)
        mass = given * (p_continue * action[:, shot])[:, None]
        zones += mass
        if hard is None or not hard[0]:
            expected_distance += (kernel.zone_distance(state.i, row) * mass[:, :, None]).sum(axis=1)
    total = zones.sum(axis=1, keepdims=True)
    zones = np.divide(zones, total, out=np.zeros_like(zones), where=total > 0.)
    if hard is not None and hard[0]:
        expected_distance[:] = np.nan
    else:
        expected_distance = np.divide(expected_distance, total, out=np.zeros_like(expected_distance), where=total > 0.)
    return action, zones, expected_distance


def continued_costs(movement):
    by_columns = [
        np.asarray(getattr(movement, f"{role}_cost_{measure}"), dtype=float)
        for role in ("actor", "receiver") for measure in ("m0", "m3")
    ]
    return np.column_stack(by_columns).reshape(-1, 2, 2)


def destination(movement):
    return np.column_stack([getattr(movement, f"{who}_end_{axis}")
                            for who in ("actor", "receiver") for axis in ("x", "y")]).reshape(-1, 2, 2)


def usual_edge_cost(kernel, shots):
    return np.stack([kernel.typical_cost(shots, m) for m in ("m0", "m3")], axis=2)


def update_continuation(state, shots, move, model, kernel, fitted, hard):
    actual_cost = by_role(continued_costs(move), state.actor_a)
    state.actual_total += actual_cost
    if hard is None or not hard[0]:
        target = by_role(destination(move), state.actor_a)
        # These are donor endpoints, not a free translation of a whole segment.
        relative = np.column_stack([getattr(move, f"{role}_d{axis}") for role in ("actor", "receiver")
                                    for axis in ("x", "y")]).reshape(-1, 2, 2)
        new_velocity = by_role(relative, state.actor_a)
        dt = np.asarray(move.dt, dtype=float)
        if (dt <= 0).any() or not np.isfinite(dt).all() or not np.isfinite(target).all():
            raise ValueError("Continuing transitions must supply coherent time and two visible endpoints")
        mechanism = reference_model(model)
        if mechanism != NATURAL:
            typical = by_role(usual_edge_cost(kernel, shots), state.actor_a)
            state.usual_total += typical
            attack = attacks(kernel)[shots]
            advance(mechanism, state.actual_memory, dt, actual_cost, new_velocity, state.velocity,
                    state.actor_a, attack, state.capacity, fitted["critical_rate"])
            advance(mechanism, state.usual_memory, dt, typical, new_velocity, state.velocity,
                    state.actor_a, attack, state.capacity, fitted["critical_rate"])
        state.previous_pressure = np.linalg.norm(new_velocity, axis=2) / dt[:, None]
        state.velocity = new_velocity
        state.position = target
        state.elapsed += dt
    state.i[:] = (state.i % 256) * 16 + np.asarray(move.zone, dtype=int) - 1
    state.actor_a[:] = ~state.actor_a


def on_hard_boundary(total, identity):
    if identity is None:
        return np.full(len(total), False), np.zeros(len(total))
    _, _, b, budget = identity
    a, opponent = (total[:, :, b] >= budget).T
    return a | opponent, np.where(a & opponent, .5, ~a).astype(float)


def paired_length_term(length):
    n = len(length)
    sorted_len = np.sort(length).astype(float)
    return float((2. * np.arange(n) - n + 1.) @ sorted_len / (n * (n - 1)))


def summarize(openings, model, winner, length, first_p, first_zone, distance, continued, natural):
    rows = []
    for index, row in enumerate(openings.itertuples(index=False)):
        w, n = winner[index], length[index]
        first_half, second_half = (slice(None, len(w)//2), slice(len(w)//2, None))
        rows.append({
            **{key: getattr(row, key) for key in KEY}, "entry_id": row.entry_id,
            "split": row.split, "model": model,
            "replicas": len(w), "unresolved": 0, "initial_hard_mass": float((n == 0).mean()),
            "natural_termination_mass": float(natural[index].mean()),
            "p_a_win": float(w.mean()), "p_b_win": float(1. - w.mean()), "p_yes_tie": float(np.mean(w == .5)),
            "p_a_win_0": float(w[first_half].mean()), "p_a_win_1": float(w[second_half].mean()),
            "mc_se_a_win": float(w.std(ddof=1) / np.sqrt(len(w))),
            "expected_remaining": float(n.mean()), "mc_se_remaining": float(n.std(ddof=1) / np.sqrt(len(n))),
            "expected_remaining_0": float(n[first_half].mean()), "expected_remaining_1": float(n[second_half].mean()),
            "remaining_pmf": histogram(n), "remaining_pmf_0": histogram(n[first_half]),
            "remaining_pmf_1": histogram(n[second_half]),
            "length_fair_pair_penalty": paired_length_term(n),
            "first_action_prob": first_p[index].tolist(), "first_zone_prob": first_zone[index].tolist(),
            "expected_actor_distance": float(distance[index, 0]),
            "expected_receiver_distance": float(distance[index, 1]),
            "first_continuations": int(continued[index].sum()),
            "n_generated_hits": int(n.sum()),
        })
    return rows


def rollout_batch(openings, kernel, model, fitted, budgets, replicas, seed, limit, trace=None):
    hard = hard_identity(model, budgets)
    initial = initialize(openings, kernel, reference_model(model), 1, fitted)
    if hard is not None and hard[0]:
        _, model_id, column, _ = hard
        cost = model_id[:2].lower()
        initial.actual_total[:, :, column] = openings[[f"arch_open_{cost}_a", f"arch_open_{cost}_b"]].to_numpy()
    first_p, first_zone, distance = forecast_first(initial, model, kernel, fitted, hard)
    repeated = np.repeat(np.arange(len(openings)), replicas)
    state = initial.take(repeated)
    state.trial[:] = np.tile(np.arange(replicas, dtype=np.uint64), len(openings))
    winner = np.full(len(state.i), np.nan)
    natural = np.zeros(len(state.i), dtype=bool)
    continued = np.zeros(len(state.i), dtype=bool)
    stop, value = on_hard_boundary(state.actual_total, hard)
    winner[stop] = value[stop]
    trace_entry = None if trace is None else openings.iloc[0]
    if trace_entry is not None and stop[0]:
        trace.append({"entry_id": trace_entry.entry_id, "model": model, "replica": 0,
                      "remaining_hit": 0, "termination": "opening_budget", "a_win": float(winner[0])})
    for step in range(limit):
        indices = np.flatnonzero(~np.isfinite(winner))
        if not len(indices):
            break
        pending = state.take(indices)
        observe = trace_entry is not None and indices[0] == 0
        shots = sample_categorical(probabilities_action(pending, model, kernel, fitted, hard),
                                   counter_uniform(pending.case, pending.trial, step, 0, seed))
        outcome = sample_categorical(probabilities_event(pending, shots, model, kernel, fitted, hard),
                                     counter_uniform(pending.case, pending.trial, step, 1, seed))
        state.turns[indices] += 1
        ended = outcome < 2
        affected = indices[ended]
        natural[affected] = True
        winner[affected] = fixed_player_payoff(outcome[ended], pending.actor_a[ended])
        if observe:
            from rally_data import SHOT_NAMES

            event = int(outcome[0])
            record = {"entry_id": trace_entry.entry_id, "model": model, "replica": 0, "remaining_hit": step + 1,
                      "state_i": int(pending.i[0]), "actor_a": bool(pending.actor_a[0]), "shot": SHOT_NAMES[shots[0]],
                      "event": ("L0", "W1", "C2")[event], "elapsed_before": float(pending.elapsed[0]),
                      "work_m0_a_before": float(pending.actual_total[0, 0, 0]),
                      "work_m0_b_before": float(pending.actual_total[0, 1, 0]),
                      "work_m3_a_before": float(pending.actual_total[0, 0, 1]),
                      "work_m3_b_before": float(pending.actual_total[0, 1, 1])}
            if event < 2:
                record.update(termination="natural", a_win=float(winner[0]))
            trace.append(record)
        next_rows = np.flatnonzero(~ended)
        if step == 0:
            continued[indices[next_rows]] = True
        if len(next_rows):
            ongoing = pending.take(next_rows)
            ongoing.turns[:] = state.turns[indices[next_rows]]
            old_actor = ongoing.actor_a.copy()
            draw = counter_uniform(ongoing.case, ongoing.trial, step, 2, seed)
            if hard is not None and hard[0]:
                movement = kernel.published_draw(ongoing.i, shots[next_rows], archival_actor(ongoing), draw, hard[1])
            else:
                p_zone = probabilities_zone(ongoing, shots[next_rows], model, kernel, fitted, hard)
                zone = sample_categorical(p_zone, draw) + 1
                donor_draw = counter_uniform(ongoing.case, ongoing.trial, step, 3, seed)
                movement = kernel.draw_movement(ongoing.i, shots[next_rows], donor_draw, zones=zone)
            update_continuation(ongoing, shots[next_rows], movement, model, kernel, fitted, hard)
            if not np.array_equal(ongoing.actor_a, ~old_actor):
                raise ValueError("The continuing physical striker must alternate")
            boundary, value = on_hard_boundary(ongoing.actual_total, hard)
            winner[indices[next_rows][boundary]] = value[boundary]
            if observe and outcome[0] == 2:
                record.update(
                    next_zone=int(movement.zone[0]), generated_dt=float(movement.dt[0]),
                    actor_start_x=float(movement.actor_start_x[0]), actor_start_y=float(movement.actor_start_y[0]),
                    actor_end_x=float(movement.actor_end_x[0]), actor_end_y=float(movement.actor_end_y[0]),
                    receiver_start_x=float(movement.receiver_start_x[0]), receiver_start_y=float(movement.receiver_start_y[0]),
                    receiver_end_x=float(movement.receiver_end_x[0]), receiver_end_y=float(movement.receiver_end_y[0]),
                    work_m0_a_after=float(ongoing.actual_total[0, 0, 0]),
                    work_m0_b_after=float(ongoing.actual_total[0, 1, 0]),
                    work_m3_a_after=float(ongoing.actual_total[0, 0, 1]),
                    work_m3_b_after=float(ongoing.actual_total[0, 1, 1]),
                )
                if boundary[0]:
                    record.update(termination="hard_budget", a_win=float(winner[0]))
            state.put(indices[next_rows], ongoing)
    left = ~np.isfinite(winner)
    if left.any():
        keys = openings.entry_id.iloc[np.unique(repeated[left])].tolist()
        raise RuntimeError(f"{len(keys)} rally origins have {int(left.sum())} unresolved paths at the operational limit: {keys[:5]}")
    shape = len(openings), replicas
    return summarize(openings, model, winner.reshape(shape), state.turns.reshape(shape), first_p, first_zone,
                     distance, continued.reshape(shape), natural.reshape(shape))


def simulate_many(start_rows, kernel, model_ids, *, fitted=None, budgets=None, replicas=DEFAULT_REPLICAS,
                  seed=DEFAULT_SEED, batch_size=32, max_turns=OPERATIONAL_LIMIT, trace=None):
    """Run every trajectory to a natural or registered hard boundary, paired by entry and trial."""
    if replicas < 4 or replicas % 2 or not len(start_rows) or batch_size < 1 or max_turns < 1:
        raise ValueError("Expected nonempty openings, even replicas and positive operational limits")
    if start_rows.entry_id.duplicated().any():
        raise ValueError("Each forecast must have its own unique deterministic entry draw key")
    budgets = {} if budgets is None else budgets
    fitted = {} if fitted is None else fitted
    names = tuple(model_ids)
    unknown = [name for name in names
               if name not in (NATURAL, *CANDIDATES, *PAIRED.values()) and hard_identity(name, budgets) is None]
    if unknown:
        raise ValueError(f"Unknown requested rollout arms: {unknown}")
    absent = [name for name in names if reference_model(name) != NATURAL and name not in fitted]
    if absent:
        raise ValueError(f"Unfitted workload arms: {absent}")
    results = []
    for batch in range(0, len(start_rows), batch_size):
        part = start_rows.iloc[batch:batch + batch_size]
        for model in names:
            results.extend(rollout_batch(part, kernel, model, fitted, budgets, replicas, seed, max_turns,
                                         trace=trace if batch == 0 else None))
    return pd.DataFrame(results)
