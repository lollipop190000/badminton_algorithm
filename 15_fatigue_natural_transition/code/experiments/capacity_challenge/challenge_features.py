"""Train-only joint incoming challenge scenarios and past observed body work."""

from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "fatigue_reserve"))
from reserve_data import KEY, POSITION_COLUMNS, TRAINING_COLUMNS as PREDICTOR_COLUMNS  # noqa: E402
from reserve_features import _Sequence, _legacy  # noqa: E402
from portable_features import SHOT_FAMILIES, _Contacts, _previous as previous  # noqa: E402

CELL_COUNT = 27
CONTEXT = ("family", "actor_cell", "receiver_depth")
LEVELS = (CONTEXT[:1], CONTEXT[:2], CONTEXT)
SHRINK_COUNT = 25.
DURATION_EDGES = [0.55, 1.05]
DEPTH_EDGES = [6.7/3, 2*6.7/3]
WIDTH_EDGES = [-2.59/3, 2.59/3]
MIN_GAP = .15
MAX_DONOR_GAP = 3.
MAX_SPEED = 8.
HEAD_ROLES = ("actor", "receiver")
PRIMARY = "joint_capacity_challenge"
CONTROL = "B_challenge"


def cell_3x3(x, y):
    return 3 * np.searchsorted(DEPTH_EDGES, y, side="right") + np.searchsorted(WIDTH_EDGES, x, side="right")


def token(values):
    return "|".join(map(str, values))


def fit_joint_bank(donors):
    """Keep endpoint and elapsed time coupled within each observed donor cell."""
    subset = donors.loc[
        np.isfinite(donors[["target_x", "target_y", "duration"]]).all(axis=1)
        & donors["duration"].between(MIN_GAP, MAX_DONOR_GAP)
    ].copy()
    if subset.empty:
        raise ValueError("At least one completed training return is required")
    subset["cell"] = (
        cell_3x3(subset["target_x"], subset["target_y"]) * 3
        + np.searchsorted(DURATION_EDGES, subset["duration"], side="right")
    )
    pooled = np.bincount(subset["cell"], minlength=CELL_COUNT)
    center = np.zeros((CELL_COUNT, 3))
    for cell, group in subset.groupby("cell"):
        center[cell] = group[["target_x", "target_y", "duration"]].median().to_numpy()
    tables = []
    for columns in LEVELS:
        count = subset.groupby([*columns, "cell"], observed=True).size().reset_index(name="count")
        result = {}
        for row in count.itertuples(index=False, name=None):
            name = token(row[:-2])
            result.setdefault(name, [0] * CELL_COUNT)[row[-2]] = row[-1]
        tables.append(result)
    return {"population": pooled.tolist(), "centers_xy_seconds": center.tolist(), "conditional": tables}


def joint_weights(queries, bank):
    count = np.asarray(bank["population"], dtype=float)
    parent = np.broadcast_to(count / count.sum(), (len(queries), CELL_COUNT)).copy()
    for columns, table in zip(LEVELS, bank["conditional"], strict=True):
        tokens = [token(row) for row in queries[list(columns)].itertuples(index=False, name=None)]
        actual = np.asarray([table.get(name, [0] * CELL_COUNT) for name in tokens], dtype=float)
        parent = (actual + SHRINK_COUNT * parent) / (actual.sum(axis=1, keepdims=True) + SHRINK_COUNT)
    return parent, np.asarray(bank["centers_xy_seconds"], dtype=float)


def shortfall(seconds, distance, capacity):
    """Smooth the endpoint travel time exceeding the reference time window."""
    transit = distance / np.maximum(capacity, 1.)
    return expit((transit - seconds) / .15)


class ChallengeTasks:
    def __init__(self, strokes):
        self.sequence = _Sequence(strokes)
        self.index = self.sequence.index
        self.frame = strokes.loc[self.index, list(PREDICTOR_COLUMNS)]
        self.groups = self.frame["match_id"].astype(str).to_numpy()
        self.players = self.frame[["player_a", "player_b"]].astype(str).to_numpy()
        self.position = self.frame[list(POSITION_COLUMNS)].to_numpy(dtype=float).reshape(-1, 2, 2)
        self.delta = self.position - previous(self.position)
        self.distance = np.linalg.norm(self.delta, axis=-1)
        self.speed = self.distance / np.maximum(self.sequence.elapsed[:, None], MIN_GAP)
        self.observed = (
            self.sequence.live & (self.sequence.elapsed >= MIN_GAP)
            & (self.sequence.elapsed <= MAX_DONOR_GAP)
            & np.isfinite(self.position).all(axis=(1, 2))
            & np.isfinite(previous(self.position)).all(axis=(1, 2))
            & np.isfinite(self.speed).all(axis=1) & (self.speed <= MAX_SPEED).all(axis=1)
        )
        self.family = np.array([SHOT_FAMILIES.get(action, "unknown") for action in self.sequence.shot])
        self.previous_family = previous(self.family)
        is_actor_a = self.sequence.actor_a
        self.ending_actor = np.column_stack((is_actor_a, ~is_actor_a))
        past_actor_a = previous(is_actor_a)
        self.prior_smash = np.column_stack((past_actor_a, ~past_actor_a)) & (
            previous(self.sequence.shot) == "smash"
        )[:, None]
        self.work = np.where(self.observed[:, None],
            self.distance / 2. + .5 * np.square(np.minimum(self.speed, 5.) / 3.) + .5 * self.prior_smash, 0.)

    def query_context(self):
        positions = self.sequence.roles(self.position)
        return pd.DataFrame({
            "family": self.family,
            "actor_cell": cell_3x3(positions[:, 0, 0], positions[:, 0, 1]),
            "receiver_depth": np.searchsorted(DEPTH_EDGES, positions[:, 1, 1], side="right"),
        }, index=self.index)

    def training_donors(self, included):
        """Training only: the next named actor is the current receiver."""
        context = self.query_context()
        role_position = self.sequence.roles(self.position)
        current = np.flatnonzero(included[:-1] & included[1:] & self.observed[1:])
        upcoming = current + 1
        values = context.iloc[current].copy()
        values["target_x"] = role_position[upcoming, 0, 0]
        values["target_y"] = role_position[upcoming, 0, 1]
        values["duration"] = self.sequence.elapsed[upcoming]
        return values

    def effort_context(self):
        return pd.DataFrame({
            "role": self.ending_actor.ravel().astype(int),
            "previous_family": np.repeat(self.previous_family, 2),
            "current_family": np.repeat(self.family, 2),
        })


def valid_feature_rows(strokes):
    tasks = ChallengeTasks(strokes)
    return pd.Series(tasks.sequence.valid & tasks.observed, index=tasks.index).reindex(strokes.index)


EFFORT_LEVELS = (("role",), ("role", "previous_family"), ("role", "previous_family", "current_family"))


def fit_effort(tasks, included):
    eligible = tasks.observed & included
    frame = tasks.effort_context().loc[np.repeat(eligible, 2)].assign(work=tasks.work[eligible].ravel())
    if frame.empty:
        raise ValueError("No observed training effort episodes")
    tables = []
    for cols in EFFORT_LEVELS:
        summary = frame.groupby(list(cols), observed=True)["work"].agg(["count", "median"])
        result = {}
        for key, counts in summary.iterrows():
            name = token(key if isinstance(key, tuple) else (key,))
            result[name] = [int(counts["count"]), float(counts["median"])]
        tables.append(result)
    return {"global": float(frame["work"].median()), "levels": tables}


def typical_effort(tasks, reference):
    meta = tasks.effort_context()
    values = np.full(len(meta), reference["global"])
    for cols, table in zip(EFFORT_LEVELS, reference["levels"], strict=True):
        keys = [token(row) for row in meta[list(cols)].itertuples(index=False, name=None)]
        entries = np.asarray([table.get(key, [0, 0.]) for key in keys])
        values = (SHRINK_COUNT * values + entries[:, 0] * entries[:, 1]) / (SHRINK_COUNT + entries[:, 0])
    return values.reshape(-1, 2)


def complete_rally_median(tasks, included):
    seq = tasks.sequence
    begins = seq.stroke == 1
    usable = included & (
        (begins & np.isfinite(tasks.position).all(axis=(1, 2))
         & tasks.frame["history_valid"].astype(bool).to_numpy()) | tasks.observed
    )
    keys = tasks.frame.loc[:, list(KEY[:-1])]
    frame = keys.assign(usable=usable, work_a=tasks.work[:, 0], work_b=tasks.work[:, 1])
    by_rally = frame.groupby(list(KEY[:-1]), sort=False).agg(
        usable=("usable", "all"), work_a=("work_a", "sum"), work_b=("work_b", "sum"),
    )
    sums = by_rally.loc[by_rally.usable, ["work_a", "work_b"]].to_numpy().ravel()
    if not (sums > 0).any():
        raise ValueError("No complete trajectory rally has positive work")
    return float(np.median(sums[sums > 0]))


def exposure_history(tasks, typical, q50):
    """Record history before booking the newly completed current task."""
    seq = tasks.sequence
    n = len(tasks.index)
    raw = np.stack((tasks.work, np.where(tasks.observed[:, None], typical, 0.)), axis=2)
    dose = np.zeros_like(raw)
    last = np.zeros((n, 2, 6))
    coverage = np.zeros((n, 5))
    local = np.zeros((2, 2))
    carried = np.zeros_like(local)
    previous_kinematics = np.zeros((2, 6))
    steps = breaks = elapsed = gap = 0.
    complete = False
    for i, dt in enumerate(seq.elapsed):
        if not (tasks.observed[i] or seq.between[i]):
            local.fill(0.)
            carried.fill(0.)
            previous_kinematics.fill(0.)
            steps = breaks = elapsed = gap = 0.
            complete = seq.stroke[i] == 1 and np.isfinite(tasks.position[i]).all()
        if seq.between[i]:
            carried[:] = local * np.exp(-dt / 30) if complete else 0.
            local.fill(0.)
            elapsed = 0.
            breaks += 1
            gap = dt
            complete = np.isfinite(tasks.position[i]).all()
        elif tasks.observed[i]:
            elapsed += dt
            carried *= np.exp(-dt / 60)
        dose[i] = -np.expm1(-(local + carried) / q50)
        last[i] = previous_kinematics
        coverage[i] = (steps, breaks, elapsed, gap, complete)
        if tasks.observed[i]:
            local += raw[i]
            previous_kinematics[:, :2] = np.column_stack((tasks.distance[i], tasks.speed[i]))
            previous_kinematics[:, 2] = tasks.sequence.elapsed[i]
            previous_kinematics[:, 3] = tasks.work[i]
            previous_kinematics[:, 4:] = tasks.delta[i]
            steps += 1
    return dose, last, coverage


CANDIDATES = (
    "incoming_execution", "marginal_reach", "lateral_shuffling", "turnaround_braking",
    "acceleration_limit", "separate_axes", "frontcourt_stop", "loaded_smash_execution",
    "variable_capacity", PRIMARY,
)
ABLATIONS = {name: f"{name}_no_load" for name in CANDIDATES}
LEGACY = "Bp"
MODEL_LEVELS = (("direction",), ("direction", "family"), ("direction", "family", "player"))
QUANTILES = (.75, .9, .975)


def dominance(delta):
    x, y = delta[..., 0], delta[..., 1]
    return np.where(np.abs(x) >= np.abs(y), 0, np.where(y >= 0., 1, 2))


def stat_table(meta, speed, eligible, groups, quantiles):
    frame = meta.loc[eligible].assign(value=speed[eligible])
    if frame.empty:
        raise ValueError("A capacity table needs actual supported training endpoint measurements")
    result = {"pooled": np.quantile(frame["value"], quantiles).tolist(), "levels": []}
    for keep in groups:
        by_group = frame.groupby(list(keep), observed=True, sort=True)["value"]
        estimates = by_group.quantile(quantiles).unstack()
        count = by_group.size()
        result["levels"].append({
            token(name if isinstance(name, tuple) else (name,)): [
                int(count.loc[name]), *estimates.loc[name].astype(float).tolist()
            ]
            for name in estimates.index
        })
    return result


def fit_capacity(tasks, included, dose, kind):
    """Fit the low-/high-work achieved-speed or acceleration envelope without outcomes."""
    seq = tasks.sequence
    actor_position = np.where(seq.actor_a, 0, 1)
    n = np.arange(len(seq.index))
    move = tasks.delta[n, actor_position]
    speed = tasks.speed[n, actor_position]
    work = dose[n, actor_position, 0]
    direction = dominance(move)
    meta = pd.DataFrame({"direction": direction, "family": tasks.previous_family,
                         "player": tasks.players[n, actor_position]})
    eligible = included & tasks.observed & (tasks.distance[n, actor_position] >= .3)
    if not eligible.any():
        raise ValueError("No measured approaches in the training data")
    h25, h75 = np.quantile(work[eligible], [.25, .75])
    h_low = float(np.median(work[eligible & (work <= h25)]))
    h_high = float(np.median(work[eligible & (work >= h75)]))
    scale = 7.
    levels = MODEL_LEVELS
    quantiles = QUANTILES if kind == "speed" else (.9,)
    if kind == "lateral":
        speed = np.abs(move[:, 0]) / np.maximum(seq.elapsed, MIN_GAP)
        eligible &= direction == 0
    elif kind == "longitudinal":
        speed = np.abs(move[:, 1]) / np.maximum(seq.elapsed, MIN_GAP)
        eligible &= direction != 0
        # Netward and rearward are pooled in this separate-axis model.
        meta["direction"] = 1
    elif kind == "acceleration":
        vectors = np.where(
            tasks.observed[:, None, None],
            tasks.delta / np.maximum(seq.elapsed[:, None, None], MIN_GAP), 0.,
        )
        accel = np.linalg.norm(vectors - previous(vectors), axis=-1)
        corrected_dt = .5 * (seq.elapsed + previous(seq.elapsed))
        speed = accel[n, actor_position] / np.maximum(corrected_dt, MIN_GAP)
        eligible &= previous(tasks.observed) & (speed > 0) & (speed <= 20.)
        scale = 15.
    low = eligible & (work <= h25)
    high = eligible & (work >= h75)
    if not eligible.any():
        return None
    pooled = stat_table(meta, speed, eligible, levels, quantiles)
    return {
        "low": stat_table(meta, speed, low, levels, quantiles) if low.any() and high.any() else pooled,
        "high": stat_table(meta, speed, high, levels, quantiles) if low.any() and high.any() else pooled,
        "h_low": h_low, "h_high": h_high, "upper": scale, "quantiles": list(quantiles),
        "low_support": int(low.sum()), "high_support": int(high.sum()),
    }


def shrunk_stats(meta, summary):
    parent = np.broadcast_to(np.asarray(summary["pooled"])[None, :],
                             (len(meta), len(summary["pooled"]))).copy()
    for columns, table in zip(MODEL_LEVELS, summary["levels"], strict=True):
        keys = [token(row) for row in meta[list(columns)].itertuples(index=False, name=None)]
        values = np.array([table.get(key, [0., *([0.] * parent.shape[1])]) for key in keys], dtype=float)
        count = values[:, :1]
        parent = (SHRINK_COUNT * parent + count * values[:, 1:]) / (SHRINK_COUNT + count)
    return parent


def capacity_params(meta, reference):
    if reference is None:
        raise ValueError("The observed task domain has no support for a registered capacity component")
    low = np.maximum(1e-6, shrunk_stats(meta, reference["low"]))
    high = np.maximum(1e-6, shrunk_stats(meta, reference["high"]))
    slope = np.clip(np.log(low / high) / max(.15, reference["h_high"] - reference["h_low"]), 0., .35)
    healthy = np.clip(low * np.exp(slope * reference["h_low"]), 1., reference["upper"])
    return healthy, slope


def effective_capacity(origin, slope, work):
    return np.maximum(1., origin * np.exp(-slope * work))


def fit_reference(tasks, included):
    donors = tasks.training_donors(included)
    bank = fit_joint_bank(donors)
    effort = fit_effort(tasks, included)
    q50 = complete_rally_median(tasks, included)
    dose, _, _ = exposure_history(tasks, typical_effort(tasks, effort), q50)
    capacity = {kind: fit_capacity(tasks, included, dose, kind)
                for kind in ("speed", "lateral", "longitudinal", "acceleration")}
    if capacity["speed"] is None:
        raise ValueError("The primary model needs the achieved endpoint speed reference")
    return {"bank": bank, "effort": effort, "q50": q50, "capacity": capacity,
            "donor_rows": len(donors)}


def observed_velocity(tasks):
    return np.where(tasks.observed[:, None, None],
                    tasks.delta / np.maximum(tasks.sequence.elapsed[:, None, None], MIN_GAP), 0.)


def task_capacity(direction, family, player, reference):
    return capacity_params(pd.DataFrame({"direction": direction, "family": family, "player": player}), reference)


def scenario_capacity(direction, family, player, reference, *, forced_direction=None):
    """Look up three directional curves once per contact, then index joint atoms."""
    count = len(family)
    if forced_direction is not None:
        origin, slope = task_capacity(np.full(count, forced_direction), family, player, reference)
        return origin[:, None, :], slope[:, None, :]
    all_origin, all_slope = [], []
    for a in range(3):
        nominal, effect = task_capacity(np.full(count, a), family, player, reference)
        all_origin.append(nominal)
        all_slope.append(effect)
    lookup = np.arange(count)[:, None]
    return (
        np.stack(all_origin, axis=1)[lookup, direction],
        np.stack(all_slope, axis=1)[lookup, direction],
    )


def project_trajectory(reference, tasks, role_dose, requested):
    seq = tasks.sequence
    positions = seq.roles(tasks.position)
    players = seq.roles(tasks.players)
    vector = seq.roles(np.where(tasks.observed[:, None, None], tasks.delta, 0.))
    actor_direction = dominance(vector[:, 0])
    actor_d = np.linalg.norm(vector[:, 0], axis=-1)
    dt = np.maximum(seq.elapsed, MIN_GAP)

    base_actor, actor_slope = task_capacity(actor_direction, tasks.previous_family, players[:, 0], reference["capacity"]["speed"])
    base_actor, actor_slope = base_actor[:, 1], actor_slope[:, 1]
    healthy_actor = shortfall(dt, actor_d, base_actor)
    actor_h = effective_capacity(base_actor[:, None], actor_slope[:, None], role_dose[:, 0, :])
    actor_delta = np.maximum(0., shortfall(dt[:, None], actor_d[:, None], actor_h) - healthy_actor[:, None])

    weights, atoms = joint_weights(tasks.query_context(), reference["bank"])
    relative = atoms[None, :, :2] - positions[:, 1, None, :]
    relative = np.where(np.isfinite(relative), relative, 0.)
    direction = dominance(relative)
    distance = np.linalg.norm(relative, axis=-1)
    duration = atoms[None, :, 2]
    nominal, sensitivity = scenario_capacity(
        direction, tasks.family, players[:, 1], reference["capacity"]["speed"],
    )
    nominal_short = shortfall(duration[:, :, None], distance[:, :, None], nominal)
    fit_speed = effective_capacity(
        nominal[:, :, None, :], sensitivity[:, :, None, :], role_dose[:, 1, None, :, None],
    )
    receiver_terms = np.maximum(0., shortfall(duration[:, :, None, None], distance[:, :, None, None], fit_speed)
                                - nominal_short[:, :, None, :])
    receiver_marginal = (weights[:, :, None] * receiver_terms[..., 1]).sum(axis=1)
    feature_audit = {
        "scenario_mean_seconds": (weights * duration).sum(axis=1),
        "scenario_mean_distance": (weights * distance).sum(axis=1),
        "scenario_boundary_fraction": (weights * (distance > nominal[..., 1] * duration)).sum(axis=1),
        "scenario_near_limit_mass": (weights * (np.abs(distance / nominal[..., 1] - duration) <= .15)).sum(axis=1),
        "scenario_entropy": -(weights * np.log(np.maximum(weights, 1e-15))).sum(axis=1),
        "actor_unloaded_difficulty": healthy_actor,
        "receiver_unloaded_difficulty": (weights * nominal_short[..., 1]).sum(axis=1),
        "actor_kappa": actor_slope,
        "receiver_weighted_kappa": (weights * sensitivity[..., 1]).sum(axis=1),
    }
    zeros = np.zeros_like(actor_delta)
    candidates = {
        "incoming_execution": (actor_delta, zeros),
        "marginal_reach": (zeros, receiver_marginal),
        "lateral_shuffling": (zeros, (weights[:, :, None] * (direction == 0)[:, :, None]
                                    * receiver_terms[..., 1]).sum(axis=1)),
        "loaded_smash_execution": (role_dose[:, 0] * healthy_actor[:, None]
                                    * (seq.shot == "smash")[:, None], zeros),
        "variable_capacity": (
            zeros, (weights[:, :, None] * (receiver_terms @ np.array([.25, .50, .25]))).sum(axis=1),
        ),
        PRIMARY: (actor_delta, receiver_marginal),
    }
    if not set(requested).intersection({"turnaround_braking", "acceleration_limit", "separate_axes", "frontcourt_stop"}):
        return feature_audit, candidates

    previous_velocity = previous(observed_velocity(tasks))
    prior_observed = tasks.observed & previous(tasks.observed)
    measured = np.where(prior_observed[:, None, None], previous_velocity, 0.)
    receiver_v = seq.roles(measured)[:, 1]
    projection = np.divide(
        np.sum(receiver_v[:, None, :] * relative, axis=-1), distance,
        out=np.zeros_like(distance), where=distance > 1e-8,
    )
    projection = np.clip(projection, -7., 7.)
    acceleration = reference["capacity"]["acceleration"]
    if acceleration is None:
        raise ValueError("Acceleration-based candidates need observed training acceleration support")
    healthy_a, slope_a = scenario_capacity(direction, tasks.family, players[:, 1], acceleration)
    healthy_a = healthy_a[..., 0]
    slope_a = slope_a[..., 0]
    fatigued_a = effective_capacity(healthy_a[:, :, None], slope_a[:, :, None], role_dose[:, 1, None, :])
    healthy_v, fatigued_v = nominal[..., 1], fit_speed[..., 1]

    def integrated_difference(healthy_time, challenged_time, admissible=None):
        a = expit((healthy_time - duration) / .15)
        b = expit((challenged_time - duration[:, :, None]) / .15)
        scenario = weights if admissible is None else weights * admissible
        return (scenario[:, :, None] * np.maximum(0., b - a[:, :, None])).sum(axis=1)

    braking = 2. * np.maximum(0., -projection)
    candidates["turnaround_braking"] = (
        zeros, integrated_difference(distance / healthy_v + braking / healthy_a,
                                     distance[:, :, None] / fatigued_v + braking[:, :, None] / fatigued_a),
    )
    initial = np.maximum(projection, 0.)
    acceleration_time = (np.sqrt(initial ** 2 + 2 * healthy_a * distance) - initial) / healthy_a
    fatigued_acceleration_time = (
        np.sqrt(initial[:, :, None] ** 2 + 2 * fatigued_a * distance[:, :, None])
        - initial[:, :, None]
    ) / fatigued_a
    candidates["acceleration_limit"] = (zeros, integrated_difference(acceleration_time, fatigued_acceleration_time))

    side0, side_k = scenario_capacity(direction, tasks.family, players[:, 1], reference["capacity"]["lateral"],
                                      forced_direction=0)
    front0, front_k = scenario_capacity(direction, tasks.family, players[:, 1], reference["capacity"]["longitudinal"],
                                        forced_direction=1)
    spread_x, spread_y = (np.abs(relative[..., axis]) for axis in (0, 1))
    axis_time = np.maximum(spread_x / side0[..., 0], spread_y / front0[..., 0])
    side_h = effective_capacity(side0, side_k, role_dose[:, 1, None, :])
    front_h = effective_capacity(front0, front_k, role_dose[:, 1, None, :])
    fatigued_axis_time = np.maximum(spread_x[:, :, None] / side_h, spread_y[:, :, None] / front_h)
    candidates["separate_axes"] = (zeros, integrated_difference(axis_time, fatigued_axis_time))

    def stop_time(d, v, a):
        return np.where(d <= v * v / a, 2 * np.sqrt(d / a), d / v + v / a)

    candidates["frontcourt_stop"] = (
        zeros, integrated_difference(stop_time(distance, healthy_v, healthy_a),
                                     stop_time(distance[:, :, None], fatigued_v, fatigued_a),
                                     (atoms[None, :, 1] >= DEPTH_EDGES[-1]) & (distance > 0)),
    )
    return feature_audit, candidates

HISTORY_COLUMNS = ("actor_history", "receiver_history")
BASE_AUDIT = (
    "scenario_mean_seconds", "scenario_mean_distance", "scenario_boundary_fraction",
    "scenario_entropy", "scenario_near_limit_mass", "actor_unloaded_difficulty", "receiver_unloaded_difficulty",
)
PORTABLE_SHOTS = tuple(sorted(SHOT_FAMILIES))


def _base_terms(tasks, latest, coverage, audit):
    seq = tasks.sequence
    typed = _legacy(_Contacts(tasks.frame), seq, PORTABLE_SHOTS)
    same_rally = seq.live & previous(seq.live)
    terms = {
        "current_family": tasks.family,
        "previous_family": np.where(seq.live, tasks.previous_family, "unknown"),
        "second_previous_family": np.where(same_rally, previous(tasks.family, 2), "unknown"),
        "episode_observed_intervals": np.log1p(coverage[:, 0]),
        "certified_breaks": np.log1p(coverage[:, 1]),
        "episode_seconds": np.log1p(coverage[:, 2]),
        "last_certified_rest_seconds": np.log1p(coverage[:, 3]),
        "complete_observed_rally_prefix": coverage[:, 4],
        "incoming_episode_usable": tasks.observed.astype(float),
        **{name: audit[name] for name in BASE_AUDIT},
    }
    positions = seq.roles(tasks.position)
    displacements = seq.roles(np.where(tasks.observed[:, None, None], tasks.delta, 0.))
    velocities = seq.roles(observed_velocity(tasks))
    last = seq.roles(latest)
    work = seq.roles(tasks.work)
    for i, name in enumerate(HEAD_ROLES):
        terms.update({
            f"{name}_position_x": np.nan_to_num(positions[:, i, 0], nan=0.),
            f"{name}_position_y": np.nan_to_num(positions[:, i, 1], nan=0.),
            f"{name}_incoming_dx": displacements[:, i, 0],
            f"{name}_incoming_dy": displacements[:, i, 1],
            f"{name}_velocity_x": velocities[:, i, 0],
            f"{name}_velocity_y": velocities[:, i, 1],
            f"{name}_incoming_work": np.log1p(work[:, i]),
            f"{name}_previous_distance": last[:, i, 0],
            f"{name}_previous_speed": last[:, i, 1],
            f"{name}_previous_interval": last[:, i, 2],
            f"{name}_previous_work": np.log1p(last[:, i, 3]),
            f"{name}_previous_dx": last[:, i, 4],
            f"{name}_previous_dy": last[:, i, 5],
        })
    return typed, typed.join(pd.DataFrame(terms, index=tasks.index))


def _blocks(tasks, reference, requested):
    dose, latest, coverage = exposure_history(
        tasks, typical_effort(tasks, reference["effort"]), reference["q50"],
    )
    role_dose = tasks.sequence.roles(dose)
    need = {name.removesuffix("_no_load") for name in requested}
    audit, terms = project_trajectory(reference, tasks, role_dose, need)
    portable, base = _base_terms(tasks, latest, coverage, audit)
    blocks = {LEGACY: portable, CONTROL: base}
    for name in need.intersection(CANDIDATES):
        actor, receiver = terms[name]
        control = {
            "actor_opportunity": actor[:, 1],
            "receiver_opportunity": receiver[:, 1],
        }
        if name in requested:
            blocks[name] = pd.DataFrame({
                **control, "actor_history": actor[:, 0], "receiver_history": receiver[:, 0],
            }, index=tasks.index)
        if ABLATIONS[name] in requested:
            blocks[ABLATIONS[name]] = pd.DataFrame(control, index=tasks.index)
    audit["actor_prior_work_fraction"] = role_dose[:, 0, 0]
    audit["receiver_prior_work_fraction"] = role_dose[:, 1, 0]
    audit["actor_typical_prior_work_fraction"] = role_dose[:, 0, 1]
    audit["receiver_typical_prior_work_fraction"] = role_dose[:, 1, 1]
    audit["completed_observed_prior_intervals"] = coverage[:, 0]
    return blocks, pd.DataFrame(audit, index=tasks.index)


def portable_prior_matrix(strokes):
    """The prior uses only current/past action and timing."""
    sequence = _Sequence(strokes)
    contacts = _Contacts(strokes)
    return _legacy(contacts, sequence, PORTABLE_SHOTS).reindex(strokes.index)


@dataclass
class ChallengeTransformer:
    train_all: dict
    fold_references: dict = field(default_factory=dict, repr=False)
    match_folds: dict = field(default_factory=dict, repr=False)

    def to_state(self):
        return self.train_all

    @classmethod
    def from_state(cls, state):
        return cls(state)

    def materials(self, strokes, models=None, *, crossfit=False):
        allowed = (LEGACY, CONTROL, *CANDIDATES, *ABLATIONS.values())
        requested = tuple(models) if models is not None else allowed
        if not set(requested).issubset(allowed):
            raise ValueError("Unregistered capacity challenge model")
        if not crossfit:
            blocks, audit = _blocks(ChallengeTasks(strokes), self.train_all, requested)
        else:
            match_folds = strokes["match_id"].astype(str).map(self.match_folds)
            if match_folds.isna().any() or not self.fold_references:
                raise ValueError("OOF transforms are restricted to their enrolled training matches")
            pieces, audits = {name: [] for name in requested}, []
            for fold, subset in strokes.groupby(match_folds, sort=True):
                fold_blocks, fold_audit = _blocks(ChallengeTasks(subset), self.fold_references[fold], requested)
                for name in requested:
                    pieces[name].append(fold_blocks[name])
                audits.append(fold_audit)
            blocks = {name: pd.concat(frames) for name, frames in pieces.items()}
            audit = pd.concat(audits)
        return {name: blocks[name].reindex(strokes.index) for name in requested}, audit.reindex(strokes.index)

    def transform(self, strokes, models=None, *, crossfit=False):
        return self.materials(strokes, models, crossfit=crossfit)[0]

    def training_audit(self):
        return [
            {"match_id": match, "fold": fold, "donor_rows": self.fold_references[fold]["donor_rows"],
             "q50": self.fold_references[fold]["q50"]}
            for match, fold in sorted(self.match_folds.items())
        ]


def fit_features(train_strokes, *, group_folds=None):
    """Learn endpoint scenarios and motion envelopes from the supplied training matches only."""
    tasks = ChallengeTasks(train_strokes)
    references = {}
    folds = {}
    if group_folds is not None:
        folds = {str(match): int(fold) for match, fold in group_folds.items()}
        if set(folds) != set(tasks.groups) or len(set(folds.values())) < 2:
            raise ValueError("Train reference folds must exhaustively partition whole matches")
        membership = np.asarray([folds[match] for match in tasks.groups])
        for fold in sorted(set(folds.values())):
            references[fold] = fit_reference(tasks, membership != fold)
    reference = fit_reference(tasks, np.ones(len(tasks.index), dtype=bool))
    return ChallengeTransformer(reference, references, folds)
