"""Score-blind observed contact endpoints and prior task-performance references."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from observed_data import ALIGNED_LEDGER_FIELDS, KEYS, POSITION_COLUMNS, PREDICTOR_COLUMNS
from reserve_features import _Sequence, _legacy, _work
from portable_features import SHOT_FAMILIES, _Contacts, _previous as previous

COURT_CENTER = np.array([0., 3.35])
GAP_EDGES = np.array([.40, .75, 1.20, 2.0])
START_EDGES = np.array([.75, 1.50, 2.50, 3.50])
SHRINK_COUNT = 25.
MIN_INTERVAL = .15
MAX_OBSERVED_SPEED = 8.
TASK_FIELDS = ("progress", "speed", "alignment")


def endpoint_progress(start, end, seconds):
    """Signed approach toward the fixed own-side court center per elapsed second."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    seconds = np.asarray(seconds, dtype=float)
    base_distance = np.linalg.norm(start - COURT_CENTER, axis=-1)
    end_distance = np.linalg.norm(end - COURT_CENTER, axis=-1)
    return (base_distance - end_distance) / np.maximum(seconds, MIN_INTERVAL)


def endpoint_alignment(start, end):
    """Cosine of a completed endpoint displacement against the start-to-center ray."""
    delta = end - start
    toward = COURT_CENTER - start
    product = np.linalg.norm(delta, axis=-1) * np.linalg.norm(toward, axis=-1)
    return np.divide(
        np.sum(delta * toward, axis=-1), product,
        out=np.zeros_like(product), where=product > 1e-8,
    )


class ContactTasks:
    def __init__(self, strokes):
        self.sequence = _Sequence(strokes)
        self.index = self.sequence.index
        self.frame = strokes.loc[self.index, list(PREDICTOR_COLUMNS)]
        self.players = self.frame[["player_a", "player_b"]].to_numpy(dtype=str)
        self.groups = self.frame["match_id"].astype(str).to_numpy()
        self.ends = self.frame[list(POSITION_COLUMNS)].to_numpy(dtype=float).reshape(-1, 2, 2)
        self.starts = previous(self.ends)
        self.distance = np.linalg.norm(self.ends - self.starts, axis=-1)
        self.radial_start = np.linalg.norm(self.starts - COURT_CENTER, axis=-1)
        self.radial_end = np.linalg.norm(self.ends - COURT_CENTER, axis=-1)
        seconds = self.sequence.elapsed[:, None]
        observed = (
            self.sequence.live[:, None] & np.isfinite(self.starts).all(axis=-1)
            & np.isfinite(self.ends).all(axis=-1) & (seconds >= MIN_INTERVAL)
            & (self.distance <= MAX_OBSERVED_SPEED * seconds)
        )
        self.observed = observed
        self.readout = np.stack((
            endpoint_progress(self.starts, self.ends, seconds),
            self.distance / np.maximum(seconds, MIN_INTERVAL),
            endpoint_alignment(self.starts, self.ends),
        ), axis=2)
        self.readout[~observed] = 0.
        prev_actor_a = previous(self.sequence.actor_a)
        self.role = np.stack((prev_actor_a, ~prev_actor_a), axis=1)
        prior_family = np.array(
            [SHOT_FAMILIES.get(action, "unknown") for action in previous(self.sequence.shot)]
        )
        self.family = np.repeat(prior_family[:, None], 2, axis=1)
        self.gap_class = np.repeat(
            np.searchsorted(GAP_EDGES, self.sequence.elapsed, side="right")[:, None], 2, axis=1
        )
        self.radius_class = np.searchsorted(START_EDGES, self.radial_start, side="right")
        self.current_ledger = self.frame[list(ALIGNED_LEDGER_FIELDS)].to_numpy(dtype=float).reshape(-1, 2, 2, 2)

    def norm_meta(self):
        return pd.DataFrame({
            "role": self.role.ravel().astype(int),
            "gap": self.gap_class.ravel(), "radius": self.radius_class.ravel(),
            "family": self.family.ravel(), "player": self.players.ravel(),
            "match": np.repeat(self.groups, 2),
        })

    def feature_eligible(self):
        """Require live measured movement and an observed ledger on shared rows."""
        supported = self.frame["ledger_supported"].astype(bool).to_numpy()
        return pd.Series(
            self.sequence.valid & self.observed.all(axis=1) & supported & previous(supported),
            index=self.index,
        )


NORM_LEVELS = (
    ("role",), ("role", "gap"), ("role", "gap", "radius"),
    ("role", "gap", "radius", "family"), ("role", "gap", "radius", "family", "player"),
)


def lookup_key(values):
    return "|".join(str(value) for value in values)


def fit_norms(meta, values, selected):
    """Train on measured movement only, with common-to-athlete shrinkage."""
    output = {"population": [0.] * len(TASK_FIELDS), "levels": []}
    if not selected.any():
        raise ValueError("No complete movement tasks are available for the training reference")
    output["population"] = values[selected].mean(axis=0).tolist()
    sample = meta.loc[selected].assign(**dict(zip(TASK_FIELDS, values[selected].T)))
    for columns in NORM_LEVELS:
        grouped = sample.groupby(list(columns), observed=True, sort=True)[list(TASK_FIELDS)].agg(["mean", "size"])
        table = {}
        for label, row in grouped.iterrows():
            key = lookup_key(label if isinstance(label, tuple) else (label,))
            table[key] = [int(row[(TASK_FIELDS[0], "size")]), *(
                float(row[(quantity, "mean")]) for quantity in TASK_FIELDS
            )]
        output["levels"].append(table)
    return output


def predict_norms(meta, reference):
    norms = np.repeat(np.asarray(reference["population"])[None, :], len(meta), axis=0)
    for columns, table in zip(NORM_LEVELS, reference["levels"], strict=True):
        keys = [lookup_key(row) for row in meta.loc[:, list(columns)].itertuples(index=False, name=None)]
        found = np.array([table.get(key, [0., 0., 0., 0.]) for key in keys], dtype=float)
        count = found[:, :1]
        norms = (norms * SHRINK_COUNT + found[:, 1:] * count) / (SHRINK_COUNT + count)
    return norms


def valid_feature_rows(strokes):
    return ContactTasks(strokes).feature_eligible().reindex(strokes.index)


CANDIDATES = (
    "published_boundary", "coupled_stores", "critical_balance", "directional_reserve", "braking_debt",
    "individual_filter", "confirmed_decline", "previous_bout", "fast_slow_roles", "bilateral_margin",
)
ABLATIONS = {name: name + "_no_load" for name in CANDIDATES}
ANCHOR = "B_obs"
BUDGETS = np.array([348.25612593448403, 353.9675190394225])
COST_LEVELS = (("role",), ("role", "family"), ("role", "family", "current_family"))


def work_inputs(tasks):
    """Archived completed increments, preserving the mode and stable-player axes."""
    debt = tasks.current_ledger[:, :, 0, :]
    d_prev = previous(debt)
    finite = np.isfinite(debt).all(axis=(1, 2)) & np.isfinite(d_prev).all(axis=(1, 2))
    linked = tasks.sequence.live & finite
    increment = np.where(linked[:, None, None], np.maximum(debt - d_prev, 0.), 0.)
    return np.where(np.isfinite(debt), debt, 0.), increment, linked


def fit_cost_reference(meta, costs, include):
    fair = meta.loc[include].assign(q0=costs[include, 0], q3=costs[include, 1])
    if fair.empty:
        raise ValueError("No known completed costs for the matched typical cost")
    tables = []
    for cols in COST_LEVELS:
        result = {}
        for values, group in fair.groupby(list(cols), sort=True):
            name = lookup_key(values if isinstance(values, tuple) else (values,))
            result[name] = [len(group), float(group["q0"].median()), float(group["q3"].median())]
        tables.append(result)
    return {"population": fair[["q0", "q3"]].median().tolist(), "levels": tables}


def predict_cost_reference(meta, reference):
    values = np.repeat(np.asarray(reference["population"])[None, :], len(meta), axis=0)
    for cols, table in zip(COST_LEVELS, reference["levels"], strict=True):
        keys = [lookup_key(values) for values in meta.loc[:, list(cols)].itertuples(index=False, name=None)]
        matched = np.asarray([table.get(key, [0., 0., 0.]) for key in keys], dtype=float)
        count = matched[:, :1]
        values = (SHRINK_COUNT * values + count * matched[:, 1:]) / (SHRINK_COUNT + count)
    return values


def estimate_reference(tasks, included):
    meta = tasks.norm_meta()
    live = tasks.observed.ravel() & np.repeat(included, 2)
    readout = tasks.readout.reshape(-1, len(TASK_FIELDS))
    norms = fit_norms(meta, readout, live)
    _, actual, completed = work_inputs(tasks)
    completed &= tasks.observed.all(axis=1)
    cost_data = actual.transpose(0, 2, 1).reshape(-1, 2) / BUDGETS
    cost_meta = meta.assign(current_family=np.repeat(
        [SHOT_FAMILIES.get(value, "unknown") for value in tasks.sequence.shot], 2
    ))
    costs = fit_cost_reference(cost_meta, cost_data, np.repeat(included & completed, 2))
    time = np.repeat(tasks.sequence.elapsed, 2)
    positive = np.repeat(included & completed, 2) & (cost_data[:, 1] > 0) & (time > 0)
    if not positive.any():
        raise ValueError("No positive completed M3 pulses for the pacing threshold")
    critical = float(np.median(cost_data[positive, 1] / time[positive]))

    # Estimate rested relative speed on earlier valid movements with a population shrinkage prior.
    rested = (
        live & np.repeat(tasks.sequence.stroke <= 4, 2) & tasks.role.ravel()
        & (tasks.radial_start.ravel() >= .75)
    )
    predicted = predict_norms(meta, {**norms, "levels": [*norms["levels"][:-1], {}]})
    log_ratio = np.log((readout[:, 1] + .5) / (predicted[:, 1] + .5))
    sightings = pd.DataFrame({"player": meta.loc[rested, "player"], "ratio": log_ratio[rested]})
    capacity = {
        name: float(np.clip(np.exp(series.sum() / (SHRINK_COUNT + len(series))), .7, 1.3))
        for name, series in sightings.groupby("player")["ratio"]
    }
    return {"norms": norms, "costs": costs, "critical": critical, "capacity": capacity,
            "capacity_counts": sightings.groupby("player").size().to_dict()}


def reference_values(tasks, reference):
    meta = tasks.norm_meta()
    norms = predict_norms(meta, reference["norms"]).reshape(-1, 2, len(TASK_FIELDS))
    cost_meta = meta.assign(current_family=np.repeat(
        [SHOT_FAMILIES.get(value, "unknown") for value in tasks.sequence.shot], 2
    ))
    expected_q = predict_cost_reference(cost_meta, reference["costs"]).reshape(-1, 2, 2)
    capacity = np.array([reference["capacity"].get(player, 1.) for player in tasks.players.ravel()])
    capacity_counts = np.array([reference["capacity_counts"].get(player, 0) for player in tasks.players.ravel()])
    critical = np.full(len(tasks.index), reference["critical"])
    return norms, expected_q, capacity.reshape(-1, 2), capacity_counts.reshape(-1, 2), critical


def standardized_decline(tasks, norms):
    """Dimensionless signed slowing relative to comparable observed tasks."""
    return np.clip(norms[:, :, 0] - tasks.readout[:, :, 0], -3., 3.)


def direction_share(tasks):
    delta = tasks.ends - tasks.starts
    split = np.stack((np.abs(delta[..., 0]), np.maximum(0, delta[..., 1]),
                      np.maximum(0, -delta[..., 1])), axis=-1)
    split = np.where(tasks.observed[..., None], split, 0.)
    total = split.sum(axis=-1, keepdims=True)
    return np.divide(split, total, out=np.full_like(split, 1/3), where=total > 1e-8)


def braking_factor(tasks):
    delta = np.where(tasks.observed[..., None], tasks.ends - tasks.starts, 0.)
    velocity = delta / np.maximum(tasks.sequence.elapsed[:, None, None], MIN_INTERVAL)
    preceding = previous(velocity)
    speed = np.linalg.norm(velocity, axis=-1)
    prev_speed = np.linalg.norm(preceding, axis=-1)
    norm = speed * prev_speed
    cosine = np.divide(np.sum(velocity * preceding, axis=-1), norm,
                       out=np.zeros_like(norm), where=norm > 1e-8)
    known = tasks.observed & previous(tasks.observed)
    return np.where(known, np.maximum(0., -cosine) * np.minimum(2., prev_speed / 3.), 0.)


def soft_boundary(value):
    return .15 * np.logaddexp(0., (value - 1.) / .15)


def bounded_charge(state, impulse):
    return 1. - (1. - state) * np.exp(-impulse)


def dynamic_states(tasks, norms, expected_q, capacity, critical):
    """Read the state at each contact before committing its newly observed interval."""
    seq = tasks.sequence
    debt, actual, completed = work_inputs(tasks)
    normalized_actual = actual.transpose(0, 2, 1) / BUDGETS
    normalized_book = debt.transpose(0, 2, 1) / BUDGETS
    charges = np.stack((normalized_actual, expected_q), axis=2)
    valid_motion = tasks.observed.all(axis=1)
    live = seq.live & completed & valid_motion
    own_observed = tasks.observed & tasks.role & (tasks.radial_start >= .75) & live[:, None]
    residual = standardized_decline(tasks, norms)
    directions = direction_share(tasks)
    braking = braking_factor(tasks)
    n = len(tasks.index)
    values = {
        model: np.zeros((n, 2, 2, 2 if model == "published_boundary" else 1))
        for model in CANDIDATES
    }
    motor = np.zeros((n, 2, 10))
    clock = np.zeros((n, 5))
    # Physical-player, actual/typical-arm axes are shared by every accumulator.
    F, S, D, brake, individual, E, P, bout, rally_sum = (np.zeros((2, 2)) for _ in range(9))
    directional = np.zeros((2, 2, 3))
    prior_typical = np.zeros((2, 2))
    prior_actual = np.zeros((2, 2))
    latest = np.zeros((2, 4))
    numerator, weight, count, observation_age = (np.zeros(2) for _ in range(4))
    episode_age = rally_age = steps = linked_breaks = last_gap = 0.
    complete_rally = False
    for i, interval in enumerate(seq.elapsed):
        is_live = live[i]
        is_rest = seq.between[i]
        if not (is_live or is_rest):
            for state in (F, S, D, brake, individual, E, P, bout, rally_sum, directional,
                          prior_typical, prior_actual, latest, numerator, weight, count, observation_age):
                state.fill(0.)
            episode_age = rally_age = steps = linked_breaks = last_gap = 0.
            complete_rally = seq.stroke[i] == 1
        if is_live or is_rest:
            episode_age += interval
            observation_age += interval
            numerator *= np.exp(-interval / 30)
            weight *= np.exp(-interval / 30)
        if is_rest:
            bout[:] = -np.expm1(-rally_sum) * np.exp(-interval / 30) if complete_rally else 0.
            linked_breaks += 1
            last_gap = interval
            rally_age = 0.
            rally_sum.fill(0.)
            prior_typical.fill(0.)
            prior_actual.fill(0.)
            complete_rally = True
        elif is_live:
            rally_age += interval
            bout *= np.exp(-interval / 60)
        shared_opening = False
        if is_live and (i == 0 or not live[i - 1]):
            # Unknown earlier movement cannot distinguish the arms. Use the same
            # known opening ledger until the next measured pulse is resolved.
            opening = np.maximum(0., normalized_book[i] - normalized_actual[i])
            prior_actual[:] = opening
            prior_typical[:] = opening
            shared_opening = bool(opening.max() > 1e-12)

        signed = numerator / (2. + weight)
        decline = np.maximum(0., signed)
        motor[i, :, :4] = latest
        motor[i, :, 4:] = np.column_stack(
            (signed, decline, weight, count, observation_age, count > 0)
        )
        clock[i] = (episode_age, steps, linked_breaks, last_gap, shared_opening)
        prior_m3 = np.stack((prior_actual[:, 1], prior_typical[:, 1]), axis=1)
        depleted = -np.expm1(-prior_m3)
        boundary = np.stack((normalized_book[i], prior_typical + normalized_actual[i]), axis=1)
        values["published_boundary"][i] = soft_boundary(boundary)
        values["coupled_stores"][i, :, :, 0] = F + .5 * S
        values["critical_balance"][i, :, :, 0] = D
        values["directional_reserve"][i, :, :, 0] = (directional * directions[i, :, None, :]).sum(axis=-1)
        values["braking_debt"][i, :, :, 0] = brake
        values["individual_filter"][i, :, :, 0] = individual
        values["confirmed_decline"][i, :, :, 0] = depleted * decline[:, None]
        values["previous_bout"][i, :, :, 0] = bout
        # L is persistent load with an acute modifier. W is acute with a persistent modifier.
        if seq.actor_a[i]:
            values["fast_slow_roles"][i, 0, :, 0] = P[0] * (1. + E[0])
            values["fast_slow_roles"][i, 1, :, 0] = E[1] * (1. + P[1])
        else:
            values["fast_slow_roles"][i, 1, :, 0] = P[1] * (1. + E[1])
            values["fast_slow_roles"][i, 0, :, 0] = E[0] * (1. + P[0])
        values["bilateral_margin"][i, :, :, 0] = np.maximum(0., depleted - depleted[::-1]) * (1. + decline[:, None])

        if not (is_live or is_rest):
            continue
        F *= np.exp(-interval / 25)
        S *= np.exp(-interval / 150)
        directional *= np.exp(-interval / 45)
        brake *= np.exp(-interval / 90)
        individual *= np.exp(-interval / 45)
        E *= np.exp(-interval / 18)
        P *= np.exp(-interval / 150)
        if is_rest:
            D *= np.exp(-interval / 30)
            continue

        q0, q3 = charges[i, :, :, 0], charges[i, :, :, 1]
        prior_F = F.copy()
        F[:] = bounded_charge(F, q3 / (.45 * (1. - .5 * S)))
        S[:] = bounded_charge(S, q3 * (.25 + .75 * prior_F) / 1.5)
        critical_step = critical[i] * interval
        D *= np.exp(-interval * np.maximum(0., 1. - q3 / critical_step) / 30)
        D[:] = bounded_charge(D, np.maximum(0., q3 - critical_step) / .45)
        directional[:] = bounded_charge(directional, q3[..., None] * directions[i, :, None, :] / .45)
        brake[:] = bounded_charge(brake, q3 * braking[i, :, None] / .45)
        individual[:] = bounded_charge(individual, q3 / (.6 * capacity[i, :, None]))
        observed = own_observed[i]
        individual[observed] = .75 * individual[observed] + .25 * np.clip(residual[i, observed, None] / 3, 0, 1)
        E[:] = bounded_charge(E, q3 / .45)
        P[:] = bounded_charge(P, q0 / 1.5)
        rally_sum += q3
        prior_actual[:] = normalized_book[i]
        prior_typical += expected_q[i]
        latest[observed, :3] = tasks.readout[i, observed]
        latest[observed, 3] = residual[i, observed]
        numerator[observed] += residual[i, observed]
        weight[observed] += 1
        count[observed] += 1
        observation_age[observed] = 0
        steps += 1
    return values, motor, clock


def baseline_features(tasks, motor, clock, capacity, capacity_counts, levels):
    seq = tasks.sequence
    info = _legacy(_Contacts(tasks.frame), seq, levels)
    columns = {}
    _, increment, _ = work_inputs(tasks)
    current_work = _work(seq, np.where(tasks.observed, tasks.distance, 0.))
    for labels, data in (
        (("x", "y"), tasks.ends),
        (TASK_FIELDS, tasks.readout),
        (("radius", "displacement", "work", "tracking_support"), np.stack(
            (tasks.radial_end, np.where(tasks.observed, tasks.distance, 0.),
             np.log1p(current_work), tasks.observed.astype(float)), axis=-1)),
        (
            ("current_m0", "current_m3", "incoming_m0", "incoming_m3"),
            np.stack((np.log1p(increment[:, 0]), np.log1p(increment[:, 1]),
                      np.log1p(tasks.current_ledger[:, 0, 1]), np.log1p(tasks.current_ledger[:, 1, 1])), axis=-1),
        ),
        (("prior_progress", "prior_speed", "prior_alignment", "prior_z", "prior_mean_z",
          "prior_decline", "prior_weight", "prior_count", "prior_age", "prior_observation_available"), motor),
        (("capacity_context", "capacity_training_observations"), np.stack(
            (np.log(capacity), np.log1p(capacity_counts)), axis=-1)),
    ):
        reordered = seq.roles(data)
        for index, role in enumerate(("actor", "receiver")):
            for count, label in enumerate(labels):
                columns[f"base_{role}_{label}"] = reordered[:, index, count]
    for i, label in enumerate(("episode_age", "episode_intervals", "certified_breaks", "last_gap", "shared_ledger_opening")):
        columns[f"base_{label}"] = np.log1p(clock[:, i])
    return info.join(pd.DataFrame(columns, index=tasks.index))


def candidate_blocks(sequence, values):
    columns = {}
    for model, block in values.items():
        roles = sequence.roles(block)
        extras = {}
        for role_index, role in enumerate(("actor", "receiver")):
            suffixes = ("_m0", "_m3") if model == "published_boundary" else ("",)
            for j, suffix in enumerate(suffixes):
                extras[role + "_opportunity" + suffix] = roles[:, role_index, 1, j]
                extras[role + "_history" + suffix] = roles[:, role_index, 0, j]
        full = pd.DataFrame(extras, index=sequence.index)
        columns[model] = full
        columns[ABLATIONS[model]] = full.loc[:, [x for x in full if "_opportunity" in x]]
    return columns


@dataclass
class FeatureTransformer:
    reference: dict
    levels: tuple
    per_fold: dict = field(default_factory=dict, repr=False)
    group_folds: dict = field(default_factory=dict, repr=False)

    def to_state(self):
        return {"version": 1, "reference": self.reference, "shot_levels": list(self.levels)}

    @classmethod
    def from_state(cls, state):
        if state.get("version") != 1:
            raise ValueError("Unsupported observed movement state")
        return cls(state["reference"], tuple(state["shot_levels"]))

    def transform(self, strokes, *, crossfit=False):
        tasks = ContactTasks(strokes)
        if not crossfit:
            ref = reference_values(tasks, self.reference)
        else:
            if not self.per_fold or set(tasks.groups) - self.group_folds.keys():
                raise ValueError("Crossfit applies only to original observed-training matches")
            fold = np.array([self.group_folds[group] for group in tasks.groups])
            output = (np.zeros(tasks.readout.shape), np.zeros((len(fold), 2, 2)),
                      np.zeros((len(fold), 2)), np.zeros((len(fold), 2)), np.zeros(len(fold)))
            for i in np.unique(fold):
                chosen = fold == i
                estimates = reference_values(tasks, self.per_fold[i])
                for target, source in zip(output, estimates, strict=True):
                    target[chosen] = source[chosen]
            ref = output
        norms, expected_q, capacity, counts, critical = ref
        values, motor, clock = dynamic_states(tasks, norms, expected_q, capacity, critical)
        blocks = candidate_blocks(tasks.sequence, values)
        blocks[ANCHOR] = baseline_features(tasks, motor, clock, capacity, counts, self.levels)
        audit = pd.DataFrame({
            "actor_prior_motor_count": tasks.sequence.roles(motor[:, :, 7])[:, 0],
            "receiver_prior_motor_count": tasks.sequence.roles(motor[:, :, 7])[:, 1],
            "actor_real_current_interval": tasks.sequence.roles(tasks.observed)[:, 0],
            "receiver_real_current_interval": tasks.sequence.roles(tasks.observed)[:, 1],
            "shared_opening_after_unobserved_prefix": clock[:, 4].astype(bool),
            "p50_m0_ratio": np.max(tasks.current_ledger[:, 0, 0] / BUDGETS[0], axis=1),
            "p50_m3_ratio": np.max(tasks.current_ledger[:, 1, 0] / BUDGETS[1], axis=1),
        }, index=tasks.index)
        return ({name: block.reindex(strokes.index) for name, block in blocks.items()}, audit.reindex(strokes.index))


def fit_features(train, fold_map):
    tasks = ContactTasks(train)
    fold = np.array([fold_map[group] for group in tasks.groups])
    folds = {i: estimate_reference(tasks, fold != i) for i in np.unique(fold)}
    full = estimate_reference(tasks, np.ones(len(fold), dtype=bool))
    levels = tuple(sorted(set(tasks.sequence.shot) - {"unknown"}))
    return FeatureTransformer(full, levels, folds, fold_map)
