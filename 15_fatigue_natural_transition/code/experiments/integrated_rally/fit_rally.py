"""Training-only calibration of the registered natural hazards and movement policy tilts."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from mechanisms import CANDIDATES, PACING_ONLY, PAIRED, P50, advance, by_role
from rally_engine import (
    attacks, attack_signals, initialize, usual_edge_cost, zone_pressure,
)
from rally_data import KEY, SHOT_NAMES
from transition_kernel import DELTAS, fit_kernel, training_transitions

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "contact_offset"))
from evaluate_offset import assign_folds  # noqa: E402
from historical_anchor import crossfit_original_f0, original_train  # noqa: E402

L2 = 4.


def rms_scale(x):
    scale = float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.
    return scale if scale > 1e-9 else 1.


def calibrate_scalar(base, target, cost, usual, contrast, *, twin, sign=1.):
    """Train a single log-linear conditional tilt on untouched grouped predictions."""
    support = (base[np.arange(len(base)), target] > 0.) & np.isfinite(cost).all(axis=1)
    if not support.any():
        return 0., 0., 1., 1., 0
    base, target, cost = base[support], target[support], cost[support]
    u, x = usual[support], contrast[support]
    su, sx = rms_scale(u), rms_scale(x)
    design = np.column_stack((u / su, x / sx))
    if twin:
        design[:, 1] = 0.
    log_base = np.full_like(base, -np.inf)
    np.log(base, out=log_base, where=base > 0.)
    logged_cost = cost[np.arange(len(target)), target]
    log_chosen = log_base[np.arange(len(target)), target]
    bounds = [(None, None), (0., 0.) if twin or not np.any(design[:, 1]) else (0., None)]

    def objective(coefficient):
        intensities = sign * (design @ coefficient)
        scores = log_base + intensities[:, None] * cost
        normal = logsumexp(scores, axis=1)
        probability = np.exp(scores - normal[:, None])
        expected = np.sum(probability * cost, axis=1)
        error = np.sum(normal - log_chosen - intensities * logged_cost)
        gradient = sign * (design.T @ (expected - logged_cost))
        return error + .5 * L2 * (coefficient @ coefficient), gradient + L2 * coefficient

    result = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 500, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Conditional tilt did not converge: {result.message}")
    return float(result.x[0]), float(result.x[1]), su, sx, int(support.sum())


def assemble_channel(components):
    keys = ("u", "x", "u_scale", "x_scale", "training_rows")
    return {key: list(values) for key, values in zip(keys, zip(*components, strict=True), strict=True)}


def training_capacities(contacts, opening):
    from rally_data import LEDGER

    keys = KEY[:-1]
    total = pd.read_parquet(
        LEDGER / "ledger_totals.parquet", columns=[*keys, "state_total_A", "state_total_B"],
        filters=[("split", "==", "train"), ("model_id", "==", "M3_v2")],
    )
    total = total.merge(opening[keys], on=keys, validate="one_to_one")
    roster = contacts.groupby(keys)[["player_a", "player_b"]].first().reset_index()
    total = total.merge(roster, on=keys, validate="one_to_one")
    pool = pd.concat([
        total[[f"player_{side}", f"state_total_{side.upper()}"]].set_axis(["player", "size"], axis=1)
        for side in ("a", "b")
    ])
    pool = pool.loc[pool["size"].gt(0.)]
    pooled = float(pool["size"].median())
    scaled = {}
    for name, group in pool.groupby("player"):
        n = len(group)
        size = (20. * pooled + n * float(group["size"].median())) / (20. + n)
        scaled[str(name)] = float(np.clip(size / P50[1], .5, 2.))
    return scaled


def fixed_references(contacts, openings, kernel):
    prefix = []
    for stroke in (1, 2, 3):
        cols = [f"opening_{m}_{p}_{stroke}" for p in ("a", "b") for m in ("m0", "m3")]
        prefix.append(openings[cols].median().to_numpy().reshape(2, 2).tolist())
    return {
        "capacities": training_capacities(contacts, openings),
        "prefix_typical": prefix,
        "critical_rate": float(kernel.cstar),
        "receiver_distance_reference": float(kernel.receiver_distance_median),
    }


def histories(train, opening, kernel, names=CANDIDATES, *, constants=None):
    """Replay strictly earlier completed TRAIN contacts to compute each hypothesis state."""
    transitions = training_transitions(train)
    key = KEY[:-1]
    actual_actor = train[KEY + ["actor_a"]].rename(columns={"actor_a": "source_actor_a"})
    transitions = transitions.merge(actual_actor, on=KEY, validate="one_to_one")
    key_table = opening[key + ["source_a_is_server"]].copy()
    key_table["origin"] = np.arange(len(opening))
    data = transitions.merge(key_table, on=key, validate="many_to_one").sort_values(KEY).reset_index(drop=True)
    expected_hit = np.full(len(opening), 4)
    constants = fixed_references(train, opening, kernel) if constants is None else constants
    collected = []
    fired = attacks(kernel)
    states, actual_values, typical_values = {}, {}, {}
    length = len(data)
    for name in names:
        states[name] = initialize(opening, kernel, name, 1, constants)
        actual_values[name], typical_values[name] = np.zeros((length, 4)), np.zeros((length, 4))
    for stroke, frame in data.groupby("stroke_no", sort=True):
        origins = frame.origin.to_numpy(dtype=int)
        ready = expected_hit[origins] == stroke
        subset = frame.loc[ready]
        selected = subset.index.to_numpy(dtype=int)
        indices = subset.origin.to_numpy(dtype=int)
        if subset.empty:
            continue
        shots, i = (subset[field].to_numpy(dtype=int) for field in ("action", "state_i"))
        src = subset.source_actor_a.fillna(False).to_numpy(dtype=bool)
        actor = src == subset.source_a_is_server.to_numpy(dtype=bool)
        if not (states[names[0]].actor_a[indices] == actor).all():
            raise ValueError("Training transition actor changed before the current release")
        vector = subset[list(DELTAS)].to_numpy().reshape(-1, 2, 2)
        m = subset.geometry_valid.to_numpy(dtype=bool)
        t, q, a = i[m], shots[m], actor[m]
        z = subset.zone.to_numpy(dtype=int)[m]
        continuing = np.stack([kernel._cost(mode, t, q, z).T for mode in ("m0", "m3")], axis=2)
        typical = usual_edge_cost(kernel, q)
        dt = subset.dt.to_numpy(dtype=float)[m]
        delta = by_role(vector[m], a)
        valid_next = indices[m]
        for name in names:
            st = states[name]
            view = st.take(indices)
            view.i[:] = i
            actual, usual = attack_signals(view, name, kernel, shots)
            actual_values[name][selected] = actual
            typical_values[name][selected] = usual
            if m.any():
                segment = view.take(np.flatnonzero(m))
                effort, opportunity = by_role(continuing, a), by_role(typical, a)
                advance(name, segment.actual_memory, dt, effort, delta, segment.velocity, a, fired[q],
                        segment.capacity, constants["critical_rate"])
                advance(name, segment.usual_memory, dt, opportunity, delta, segment.velocity, a, fired[q],
                        segment.capacity, constants["critical_rate"])
                segment.actual_total += effort
                segment.usual_total += opportunity
                segment.previous_pressure = np.linalg.norm(delta, axis=2) / dt[:, None]
                segment.velocity = delta
                segment.i[:] = (t % 256) * 16 + z - 1
                segment.actor_a[:] = ~a
                st.put(valid_next, segment)
        expected_hit[indices[m]] = stroke + 1
        collected.extend(selected.tolist())
    take = np.sort(np.asarray(collected, dtype=int))
    if not len(take):
        raise ValueError("No complete training history is available to calibrate")
    return data.loc[take], {name: (actual_values[name][take], typical_values[name][take]) for name in names}


def fit_all(train, opening, deployment):
    """Attach held-match action, movement and exact original F0 references before fitting arms."""
    _, audit = assign_folds(train.match_id)
    membership = {row["group_id"]: row["anchor_fold"] for row in audit}
    groups = train.match_id.map(membership)
    inside = opening.match_id.map(membership)
    parts, signal_parts, actions, zones, challenges = [], [], [], [], []
    for fold in sorted(set(membership.values())):
        source = train.loc[groups.ne(fold)]
        openings = opening.loc[inside.ne(fold)].reset_index(drop=True)
        held = opening.loc[inside.eq(fold)].reset_index(drop=True)
        reference = fit_kernel(source)
        frozen = fixed_references(source, openings, reference)
        observed, signal = histories(train.loc[groups.eq(fold)], held, reference, constants=frozen)
        i, shot = (observed[col].to_numpy(dtype=int) for col in ("state_i", "action"))
        parts.append(observed)
        signal_parts.append(signal)
        actions.append(reference.action_prob(i, observed.stroke_no.to_numpy(dtype=int)))
        zones.append(reference.zone_prob(i, shot))
        challenges.append(zone_pressure(reference.zone_distance(i, shot), frozen["receiver_distance_reference"]))
    observed = pd.concat(parts, ignore_index=True)
    support = observed[KEY].merge(original_train()[KEY].assign(known=True), on=KEY, how="left", validate="one_to_one")
    matched = support.known.eq(True).to_numpy()
    if not matched.any():
        raise ValueError("The calibration denominator has no original F0 comparable training contacts")
    y = observed.event.to_numpy(dtype=int)[matched]
    chosen = observed.action.to_numpy(dtype=int)[matched]
    action = np.concatenate(actions, axis=0)[matched]
    location = np.concatenate(zones, axis=0)[matched]
    task = np.concatenate(challenges, axis=0)[matched]
    retained = observed.loc[matched]
    original, precision = crossfit_original_f0(retained, membership)
    bank = fixed_references(train, opening, deployment)
    bank.update(f0_max_reconstruction_error=precision, fit_group_audit=audit, fit_strokes=len(retained))
    attack = attacks(deployment)
    first_stage = np.column_stack((original[:, 1] + original[:, 2], original[:, 0]))
    conditional = original[:, [2, 1]]
    conditional = conditional / conditional.sum(axis=1, keepdims=True)
    ranking = np.broadcast_to(np.arange(2, dtype=float), first_stage.shape)
    not_loss = y != 0
    keeping_zone = (y == 2) & retained.zone.between(1, 16).to_numpy()
    observed_zone = retained.zone.to_numpy()[keeping_zone].astype(int) - 1
    for name in CANDIDATES:
        actual, usual = (np.concatenate([part[name][i] for part in signal_parts], axis=0)[matched] for i in (0, 1))
        contrast = actual - usual
        for model, twin in [(name, False), (PAIRED[name], True)]:
            terminal = [(0., 0., 1., 1., 0)] * 2
            if name != PACING_ONLY:
                terminal = [
                    calibrate_scalar(first_stage, (y == 0).astype(int), ranking, usual[:, 0], contrast[:, 0], twin=twin),
                    calibrate_scalar(conditional[not_loss], (y[not_loss] == 1).astype(int), ranking[not_loss],
                                     usual[not_loss, 1], contrast[not_loss, 1], twin=twin),
                ]
            pacing = calibrate_scalar(action, chosen, np.broadcast_to(attack.astype(float), action.shape),
                                       usual[:, 2], contrast[:, 2], twin=twin, sign=-1.)
            movement = calibrate_scalar(location[keeping_zone], observed_zone, task[keeping_zone],
                                         usual[keeping_zone, 3], contrast[keeping_zone, 3], twin=twin, sign=-1.)
            bank[model] = {
                "terminal": assemble_channel(terminal), "pacing": assemble_channel([pacing]),
                "movement": assemble_channel([movement]),
                "actual_typical_correlations": [
                    float(np.corrcoef(actual[:, i], usual[:, i])[0, 1])
                    if np.std(actual[:, i]) > 1e-12 and np.std(usual[:, i]) > 1e-12 else None
                    for i in range(4)
                ],
            }
    return bank
