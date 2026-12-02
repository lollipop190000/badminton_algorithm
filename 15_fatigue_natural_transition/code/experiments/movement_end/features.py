"""Contact-time movement and court-coverage hypotheses for rally termination."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

RALLY_KEYS = ("match_id", "set_id", "rally_id")
ORDER_KEYS = (*RALLY_KEYS, "stroke_no")
POSITION_COLUMNS = ("a_x", "a_y", "b_x", "b_y")
PREDICTOR_COLUMNS = (*ORDER_KEYS, "time", "actor_a", "shot", *POSITION_COLUMNS)
CANDIDATES = (
    "geometry",
    "static_coverage",
    "dynamic_interception",
    "actor_turn_brake",
    "cadence",
    "repeated_effort",
    "recovering_workload",
    "bounded_reserve",
    "directional_load",
    "bilateral",
)
ABLATIONS = {
    "geometry": "B",
    "static_coverage": "geometry",
    "dynamic_interception": "static_coverage",
    "actor_turn_brake": "turn_current_only",
    "cadence": "cadence_no_memory",
    "repeated_effort": "effort_current_only",
    "recovering_workload": "effort_current_only",
    "bounded_reserve": "reserve_no_memory",
    "directional_load": "directional_no_memory",
    "bilateral": "bilateral_no_memory",
}
BILATERAL_MODELS = ("bilateral", "bilateral_no_memory")
BILATERAL_ACTOR_PREFIX = "actor_reserve_"
BILATERAL_RECEIVER_PREFIX = "receiver_reserve_"
MEMORY_MODELS = (
    "cadence",
    "repeated_effort",
    "recovering_workload",
    "bounded_reserve",
    "directional_load",
    "bilateral",
)

HALF_LENGTH = 6.7
HALF_WIDTH = 2.59
MIN_SPEED_INTERVAL = .20
ANCHORS = np.array([(x, y) for x in (-1.8, 1.8) for y in (1., 3.35, 5.7)])
REACTION_SECONDS = .20
COVERAGE_SMOOTHING_SECONDS = .20
REACH_METERS = .65
ACCELERATION = 6.
SPEED_CAP = 5.
RECOVERY_SECONDS = 10.
RESERVE_SCALE = 6.
SHOT_WINDOWS = (
    (("smash",), .45),
    (("drive",), .58),
    (("push", "push_rush", "flat"), .65),
    (("net", "net_shot", "hairpin"), .70),
    (("defensive_shot", "defense", "block"), .72),
    (("drop",), .95),
    (("clear", "high_clear", "lift", "lob", "under_clear"), 1.30),
    (("short_serve", "short_service", "serve", "service"), .75),
    (("long_serve", "long_service"), 1.50),
)


def _prior(values, steps=1):
    prior = np.zeros_like(values)
    if len(values) > steps:
        prior[steps:] = values[:-steps]
    return prior


class _Motion:
    """Compute chronological contact links in fixed player A/B coordinates."""

    def __init__(self, strokes):
        if not strokes.index.is_unique:
            raise ValueError("Contact rows need a unique index")
        if strokes[list(ORDER_KEYS)].isna().any(axis=None):
            raise ValueError("Contact order keys cannot be missing")
        if strokes.duplicated(list(ORDER_KEYS)).any():
            raise ValueError("Contact order keys must uniquely identify a stroke")
        frame = strokes.loc[:, list(PREDICTOR_COLUMNS)].sort_values(list(ORDER_KEYS), kind="stable")
        self.index = frame.index
        self.shot = frame.shot.astype("string").fillna("unknown").to_numpy(dtype=str)
        self.stroke = frame.stroke_no.to_numpy(dtype=float)
        self.actor_a = frame.actor_a.fillna(False).to_numpy(dtype=bool)
        self.position = frame[list(POSITION_COLUMNS)].to_numpy(dtype=float).reshape(-1, 2, 2)
        finite = np.isfinite(self.position).all(axis=(1, 2))
        keys = frame[list(RALLY_KEYS)]
        same_rally = keys.eq(keys.shift()).all(axis=1).to_numpy()
        time = frame.time.to_numpy(dtype=float)
        # Anchor elapsed time to the actual first input row, even when its clock is missing.
        rally_start = np.maximum.accumulate(np.where(same_rally, 0, np.arange(len(frame))))
        elapsed = time - time[rally_start]
        observed_elapsed = (self.stroke[rally_start] == 1) & np.isfinite(elapsed) & (elapsed >= 0.)
        self.elapsed = np.where(observed_elapsed, elapsed, 0.)
        delta_t = time - _prior(time)
        self.valid = (
            same_rally & (self.stroke - _prior(self.stroke) == 1)
            & finite & _prior(finite) & np.isfinite(delta_t) & (delta_t > 0)
            & frame.actor_a.notna().to_numpy()
        )
        self.dt = np.where(self.valid, delta_t, 0.)
        self.delta = np.where(self.valid[:, None, None], self.position - _prior(self.position), 0.)
        self.distance = np.linalg.norm(self.delta, axis=2)
        self.velocity = self.delta / np.maximum(self.dt, MIN_SPEED_INTERVAL)[:, None, None]
        self.speed = np.linalg.norm(self.velocity, axis=2)
        # A nonmeasured position stays outside the common scoring mask.
        self.position = np.where(np.isfinite(self.position), self.position, 0.)
        self.previous_shot = np.where(same_rally, _prior(self.shot), "unknown")

    def by_role(self, values, actor=True):
        is_a = self.actor_a if actor else ~self.actor_a
        return values[np.arange(len(is_a)), (~is_a).astype(int)]

    def paired(self, name, values):
        return {
            f"actor_{name}": self.by_role(values),
            f"receiver_{name}": self.by_role(values, actor=False),
        }

    def lag(self, values, steps=1):
        """Skip predecessors separated by any missing or unclocked movement interval."""
        connected = self.valid.copy()
        for offset in range(1, steps):
            connected &= _prior(self.valid, offset)
        return np.where(connected.reshape((-1,) + (1,) * (values.ndim - 1)), _prior(values, steps), 0.)

    def decay(self, increments):
        """Integrate constant interval inputs, returning state before current effort."""
        discount = np.exp(-self.dt / RECOVERY_SECONDS)
        q = self.dt / RECOVERY_SECONDS
        constant_input = np.divide(-np.expm1(-q), q, out=np.ones_like(q), where=q > 0)
        state = np.zeros(increments.shape[1:])
        prior = np.zeros_like(increments)
        for i, (good, fade, weight) in enumerate(zip(self.valid, discount, constant_input)):
            if good:
                state *= fade
                prior[i] = state
                state += increments[i] * weight
            else:
                state.fill(0.)
        return prior


def valid_feature_rows(strokes):
    """Common predictor eligibility, independent of outcome and experimental split."""
    motion = _Motion(strokes)
    return pd.Series(motion.valid, index=motion.index, name="valid_feature_rows").reindex(strokes.index)


def _base(motion):
    return {
        "shot": motion.shot,
        "prev_shot": motion.previous_shot,
        "log_stroke": np.log(np.maximum(1., motion.stroke)),
        "rally_elapsed": np.log1p(motion.elapsed),
        "recent_dt": np.log1p(motion.dt),
        "actor_wide": np.abs(motion.by_role(motion.position[:, :, 0])),
        "receiver_wide": np.abs(motion.by_role(motion.position[:, :, 0], actor=False)),
        "actor_deep": np.abs(motion.by_role(motion.position[:, :, 1]) - HALF_LENGTH / 2),
        "receiver_deep": np.abs(motion.by_role(motion.position[:, :, 1], actor=False) - HALF_LENGTH / 2),
        "dist_actor": motion.by_role(np.log1p(motion.distance)),
        "dist_receiver": motion.by_role(np.log1p(motion.distance), actor=False),
        "distance_speed_actor": motion.by_role(np.log1p(motion.speed)),
        "distance_speed_receiver": motion.by_role(np.log1p(motion.speed), actor=False),
    }


def _shot_interactions(shots, shot_levels, measures):
    return {
        f"{name}_by_shot_{i}": value * (shots == shot)
        for i, shot in enumerate(shot_levels)
        for name, value in measures.items()
    }


def _geometry(motion, shot_levels):
    x, y = motion.position.transpose(2, 0, 1)
    width = np.abs(x) / HALF_WIDTH
    depth = (y - HALF_LENGTH / 2) / (HALF_LENGTH / 2)
    return {
        **motion.paired("net_depth", depth),
        **motion.paired("width_squared", width**2),
        **motion.paired("depth_squared", depth**2),
        **motion.paired("wide_depth", width * depth),
        "lateral_separation": np.abs(x.sum(axis=1)) / (2 * HALF_WIDTH),
        "longitudinal_separation": 1. - y.sum(axis=1) / (2 * HALF_LENGTH),
        **_shot_interactions(
            motion.shot, shot_levels,
            {**motion.paired("width", width), **motion.paired("net_depth", depth)},
        ),
    }


def _shot_scenario(shots):
    """Declared contact windows for the current shot, common to all six anchors."""
    window = np.full(len(shots), .82)
    for labels, seconds in SHOT_WINDOWS:
        window[np.isin(shots, labels)] = seconds
    return window


def _travel_seconds(distance, initial_speed):
    """One-dimensional minimum time with signed initial speed and a speed cap."""
    speed = np.clip(initial_speed, -SPEED_CAP, SPEED_CAP)
    to_cap = (SPEED_CAP**2 - speed**2) / (2 * ACCELERATION)
    accelerating = (np.sqrt(speed**2 + 2 * ACCELERATION * distance) - speed) / ACCELERATION
    capped = (SPEED_CAP - speed) / ACCELERATION + (distance - to_cap) / SPEED_CAP
    movement = np.where(distance <= to_cap, accelerating, capped)
    return np.where(distance > 0, movement, 0.) + REACTION_SECONDS


def _coverage(motion, dynamic=False):
    vectors = ANCHORS - motion.by_role(motion.position, actor=False)[:, None, :]
    direct_distance = np.linalg.norm(vectors, axis=2)
    distance = np.maximum(0., direct_distance - REACH_METERS)
    initial_speed = 0.
    if dynamic:
        direction = np.divide(
            vectors, direct_distance[:, :, None], out=np.zeros_like(vectors),
            where=direct_distance[:, :, None] > 0,
        )
        velocity = motion.by_role(motion.velocity, actor=False)
        initial_speed = np.einsum("nac,nc->na", direction, velocity)
    time_window = _shot_scenario(motion.shot)
    margin = time_window[:, None] - _travel_seconds(distance, initial_speed)
    shortfall = np.maximum(-margin, 0.)
    prefix = "dynamic_" if dynamic else "static_"
    return {
        prefix + "mean_margin": margin.mean(axis=1),
        prefix + "mean_shortfall": shortfall.mean(axis=1),
        prefix + "mean_coverage": expit(margin / COVERAGE_SMOOTHING_SECONDS).mean(axis=1),
    }


def _turn_current(motion):
    center = np.array([0., HALF_LENGTH / 2])
    position_from_center = motion.by_role(motion.position) - center
    outward_rate = np.sum(motion.by_role(motion.velocity) * position_from_center, axis=1)
    return {"actor_outward_momentum": np.log1p(np.maximum(0., outward_rate))}


def _turn_brake(motion):
    now = motion.by_role(motion.velocity)
    previous = motion.by_role(motion.lag(motion.velocity))
    now_speed = np.linalg.norm(now, axis=1)
    previous_speed = np.linalg.norm(previous, axis=1)
    geometric = now_speed * previous_speed
    turn = np.maximum(0., geometric - np.sum(now * previous, axis=1))
    deceleration = np.maximum(0., previous_speed - now_speed)
    return {
        "actor_turn_effort": np.log1p(turn),
        "actor_braking": np.log1p(deceleration),
    }


def _current_cadence(motion, shot_levels):
    rate = np.log1p(1 / np.maximum(MIN_SPEED_INTERVAL, motion.dt))
    return {
        "current_cadence_rate": rate,
        **_shot_interactions(motion.shot, shot_levels, {"current_cadence_rate": rate}),
    }


def _cadence(motion, shot_levels):
    recent = motion.lag(motion.dt)
    earlier = motion.lag(motion.dt, 2)
    count = (recent > 0).astype(float) + (earlier > 0)
    mean = np.divide(recent + earlier, count, out=motion.dt.copy(), where=count > 0)
    compression = np.log(np.maximum(MIN_SPEED_INTERVAL, mean) /
                         np.maximum(MIN_SPEED_INTERVAL, motion.dt))
    rate = np.log1p(np.divide(1., np.maximum(MIN_SPEED_INTERVAL, mean))) * (count > 0)
    return {
        "prior_cadence_rate": rate,
        "cadence_compression": compression,
        **_shot_interactions(motion.shot, shot_levels, {"cadence_compression": compression}),
    }


def _work_rate_weight(motion):
    """Weight displacement by squared interval-average speed on a fixed scale."""
    return 1 + np.square(np.minimum(motion.speed, 2 * SPEED_CAP) / SPEED_CAP)


def _effort(motion):
    return motion.distance * _work_rate_weight(motion)


def _repeated(motion):
    effort = _effort(motion)
    recent, earlier = motion.lag(effort), motion.lag(effort, 2)
    return {
        **motion.paired("repeat_effort", np.log1p(recent + earlier)),
        **motion.paired("repeated_high_effort", np.log1p(np.minimum(recent, earlier))),
    }


def _workload(motion):
    return motion.decay(_effort(motion))


def _present_demand(motion, static_coverage):
    actor_depth = np.abs(motion.by_role(motion.position[:, :, 1]) - HALF_LENGTH / 2)
    return {
        "actor_demand": (
            motion.by_role(motion.speed) / SPEED_CAP + actor_depth / (HALF_LENGTH / 2)
        ),
        "receiver_demand": static_coverage["static_mean_shortfall"],
    }


def _reserve(motion, workload, demand):
    depleted = workload / (RESERVE_SCALE + workload)
    actor = motion.by_role(depleted)
    receiver = motion.by_role(depleted, actor=False)
    return {
        BILATERAL_ACTOR_PREFIX + "fraction_depleted": actor,
        BILATERAL_RECEIVER_PREFIX + "fraction_depleted": receiver,
        BILATERAL_ACTOR_PREFIX + "x_demand": actor * demand["actor_demand"],
        BILATERAL_RECEIVER_PREFIX + "x_demand": receiver * demand["receiver_demand"],
    }


def _movement_directions(motion):
    dx, dy = motion.delta.transpose(2, 0, 1)
    return np.stack([np.abs(dx), np.maximum(dy, 0.), np.maximum(-dy, 0.)], axis=2)


def _current_direction(motion):
    lateral, netward, rearward = _movement_directions(motion).transpose(2, 0, 1)
    return {
        **motion.paired("current_lateral", np.log1p(lateral)),
        **motion.paired("current_netward", np.log1p(netward)),
        **motion.paired("current_rearward", np.log1p(rearward)),
    }


def _directional(motion):
    directions = _movement_directions(motion)
    experienced = motion.decay(directions * _work_rate_weight(motion)[:, :, None])
    return {
        **motion.paired("lateral_load", np.log1p(experienced[:, :, 0])),
        **motion.paired("netward_load", np.log1p(experienced[:, :, 1])),
        **motion.paired("rearward_load", np.log1p(experienced[:, :, 2])),
        **motion.paired("direction_matched_load", np.log1p(np.sum(experienced * directions, axis=2))),
    }


@dataclass(frozen=True)
class FeatureTransformer:
    """Fitted shot vocabulary and otherwise fixed contact-time feature formulas."""

    shot_levels: tuple[str, ...]

    def to_state(self):
        return {"version": 1, "shot_levels": list(self.shot_levels)}

    @classmethod
    def from_state(cls, state):
        if state.get("version") != 1:
            raise ValueError("Unsupported movement-end feature state")
        return cls(tuple(state["shot_levels"]))

    def transform(self, strokes, models=None):
        available = tuple(dict.fromkeys(("B", *CANDIDATES, *ABLATIONS.values())))
        request = available if models is None else tuple(models)
        unknown = set(request) - set(available)
        if unknown:
            raise ValueError(f"Unknown movement-end feature block: {sorted(unknown)}")
        motion = _Motion(strokes)
        cache = {"B": _base(motion)}
        parents = {
            **ABLATIONS,
            "turn_current_only": "geometry",
            "cadence_no_memory": "geometry",
            "effort_current_only": "geometry",
            "directional_no_memory": "geometry",
            "reserve_no_memory": "static_coverage",
            "bilateral_no_memory": "reserve_no_memory",
        }
        builders = {
            "geometry": lambda: _geometry(motion, self.shot_levels),
            "static_coverage": lambda: _coverage(motion),
            "dynamic_interception": lambda: _coverage(motion, dynamic=True),
            "turn_current_only": lambda: _turn_current(motion),
            "actor_turn_brake": lambda: _turn_brake(motion),
            "cadence_no_memory": lambda: _current_cadence(motion, self.shot_levels),
            "cadence": lambda: _cadence(motion, self.shot_levels),
            "effort_current_only": lambda: motion.paired("current_effort", np.log1p(_effort(motion))),
            "repeated_effort": lambda: _repeated(motion),
            "recovering_workload": lambda: motion.paired("recovering_workload", np.log1p(_workload(motion))),
            "reserve_no_memory": lambda: _present_demand(motion, build("static_coverage")),
            "bilateral_no_memory": dict,
            "bounded_reserve": lambda: _reserve(motion, _workload(motion), build("reserve_no_memory")),
            "directional_no_memory": lambda: _current_direction(motion),
            "directional_load": lambda: _directional(motion),
            "bilateral": lambda: build("bounded_reserve"),
        }

        def build(name):
            if name not in cache:
                cache[name] = {**build(parents[name]), **builders[name]()}
            return cache[name]

        return {
            name: pd.DataFrame(build(name), index=motion.index).reindex(strokes.index)
            for name in request
        }


def fit_features(train_strokes):
    """Fit only the training shot vocabulary; receive no outcome or future endpoints."""
    levels = train_strokes.shot.astype("string").dropna().unique().tolist()
    return FeatureTransformer(tuple(sorted(levels)))
