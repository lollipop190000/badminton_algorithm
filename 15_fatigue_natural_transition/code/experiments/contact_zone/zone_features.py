"""Contact-zone geometry and same-player histories in coarse court-cell units."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from fine_data import KEYS, PREDICTOR_COLUMNS

CONTROL = "G9"
CANDIDATES = (
    "displacement_rate", "interval_reach", "return_to_base", "directional_demand",
    "attack_exposure", "turn_braking", "overhead_lunge", "excursion_dose",
    "two_compartment", "bilateral_dose",
)
ABLATIONS = {
    "displacement_rate": CONTROL,
    "interval_reach": "displacement_rate",
    "return_to_base": "no_base_recovery",
    "directional_demand": "displacement_rate",
    "attack_exposure": "raw_attack_geometry",
    "turn_braking": "prior_cycle_context",
    "overhead_lunge": "overhead_travel_control",
    "excursion_dose": "direction_current_only",
    "two_compartment": "scalar_dose_current_only",
    "bilateral_dose": "bilateral_no_dose",
}
MEMORY_MODELS = CANDIDATES[5:]
BILATERAL_MODELS = ("bilateral_dose", "bilateral_no_dose")
BILATERAL_ACTOR_PREFIX = "actor_memory_"
BILATERAL_RECEIVER_PREFIX = "receiver_memory_"
BASE_SPEED = 2.  # cells/s, a fixed scenario parameter
MISSING = "unknown"
OVERHEAD = ("high_clear", "smash", "drop")
SERVES = ("short_service", "long_service", "short_serve", "long_serve", "flick_serve")


def _prior(values, n=1):
    result = np.zeros_like(values)
    result[n:] = values[:-n]
    return result


def _canonical_shot(values):
    shot = values.astype("string").str.strip().str.lower().str.replace(r"[ -]+", "_", regex=True)
    return shot.replace({serve: "serve" for serve in SERVES}).replace("", MISSING).fillna(MISSING).to_numpy(dtype=str)


def _category(code):
    return np.where(code > 0, code.astype(str), MISSING)


def _pair(a, b):
    return np.char.add(np.char.add(a, "|"), b)


class _Sequence:
    def __init__(self, strokes):
        if not strokes.index.is_unique or strokes.duplicated(list(KEYS)).any():
            raise ValueError("Expected unique chronological contact keys and row index")
        if strokes[list(KEYS)].isna().any(axis=None):
            raise ValueError("Contact keys cannot be missing")
        frame = strokes.loc[:, list(PREDICTOR_COLUMNS)].sort_values(list(KEYS), kind="stable")
        self.index = frame.index
        self.shot = _canonical_shot(frame.shot)
        self.actor_a = frame.actor_a.fillna(False).to_numpy(dtype=bool)
        self.stroke = frame.stroke_no.to_numpy(dtype=float)
        self.time = frame.time.to_numpy(dtype=float)
        zone = pd.to_numeric(frame.actor_zone, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        legal_zone = np.isin(zone, np.arange(1, 10))
        self.zone = np.where(legal_zone, zone, 0).astype(int)
        self.center = np.where(legal_zone[:, None],
                               np.column_stack(((self.zone - 1) % 3 - 1, (self.zone - 1) // 3 - 1)),
                               0.).astype(float)
        group = frame[list(KEYS[:-1])]
        same_rally = group.eq(group.shift()).all(axis=1).to_numpy()
        dt = self.time - _prior(self.time)
        typed = legal_zone & frame.actor_a.notna().to_numpy() & (self.shot != MISSING)
        self.link = (same_rally & (self.stroke - _prior(self.stroke) == 1) & np.isfinite(dt) & (dt > 0.)
                     & typed & _prior(typed) & (self.actor_a != _prior(self.actor_a)))
        self.dt = np.where(self.link, dt, 0.)
        self.gap = np.clip(self.dt, .12, 3.)
        self.previous_gap = np.clip(_prior(self.dt), .12, 3.)
        self.cycle_available = self.window(2)
        self.cycle_time = np.clip(self.dt + _prior(self.dt), .25, 6.)
        self.own_center = _prior(self.center, 2)
        self.opponent_center = _prior(self.center)
        self.change = np.where(self.cycle_available[:, None], self.center - self.own_center, 0.)
        self.distance = np.linalg.norm(self.change, axis=1)
        start = np.maximum.accumulate(np.where(same_rally, 0, np.arange(len(frame))))
        elapsed = self.time - self.time[start]
        self.elapsed = np.where((self.stroke[start] == 1) & np.isfinite(elapsed) & (elapsed >= 0.), elapsed, 0.)

    def window(self, n):
        valid = self.link.copy()
        for k in range(1, n):
            valid &= _prior(self.link, k)
        return valid

    def lag_category(self, values, n):
        return np.where(self.window(n), _prior(values, n), MISSING)

    def past_receiver(self, values):
        known = self.window(3)
        return np.where(known.reshape((-1,) + (1,) * (values.ndim - 1)), _prior(values), 0.)

    def earlier_cycle_states(self, impulse, tau):
        """Exclude each role's latest completed cycle from its state."""
        fades = np.exp(-self.dt / tau)
        before_actor = np.zeros_like(impulse)
        state = np.zeros((2,) + impulse.shape[1:])
        actor_idx = (~self.actor_a).astype(int)
        for i, (valid, fade, actor) in enumerate(zip(self.link, fades, actor_idx)):
            if not valid:
                state.fill(0.)
                continue
            state *= fade
            before_actor[i] = state[actor]
            state[actor] += impulse[i]
        reweight = fades.reshape((-1,) + (1,) * (impulse.ndim - 1))
        return before_actor, self.past_receiver(before_actor) * reweight


def valid_feature_rows(strokes):
    series = _Sequence(strokes)
    valid = (series.stroke >= 4) & series.window(3)
    return pd.Series(valid, index=series.index, name="valid_feature_rows").reindex(strokes.index)


def _controls(series, levels):
    zone = _category(series.zone)
    zone1, zone2 = (series.lag_category(zone, n) for n in (1, 2))
    c9 = {"shot": series.shot, "zone_cur": zone, "zone_prev1": zone1, "zone_prev2": zone2}
    previous = series.lag_category(series.shot, 1)
    log_gap = np.log(series.gap)
    timing = {"log_gap": log_gap}
    timing.update({f"log_gap_hinge_{i}": np.maximum(0., log_gap - np.log(k))
                   for i, k in enumerate((.4, .8, 1.4))})
    by_shot = {f"{term}_shot_{i}": value * (series.shot == action)
               for term, value in timing.items() for i, action in enumerate(levels)}
    return c9, {
        **c9, "prev_shot": previous, "shot_pair": _pair(previous, series.shot),
        "shot_zone_cur": _pair(series.shot, zone), "zone_pair_cur_prev1": _pair(zone, zone1),
        "zone_pair_cur_prev2": _pair(zone, zone2),
        "log_stroke": np.log(np.maximum(1., series.stroke)),
        "log_rally_elapsed": np.log1p(series.elapsed),
        **timing, **by_shot,
    }


def _displacement(series):
    return {
        "actor_cycle_displacement_rate": series.distance / series.cycle_time,
        "actor_cycle_displacement_sq_rate": np.square(series.distance) / series.cycle_time,
    }


def _interval_reach(series):
    length = np.abs(series.change)
    lower = np.linalg.norm(np.maximum(length - 1., 0.), axis=1)
    upper = np.linalg.norm(length + 1., axis=1)
    return {
        "actor_cell_lower_rate": lower / series.cycle_time,
        "actor_cell_upper_rate": np.where(series.cycle_available, upper / series.cycle_time, 0.),
        "actor_reach_shortage": np.where(
            series.cycle_available, expit((lower / BASE_SPEED + .15 - series.cycle_time) / .20), 0.,
        ),
    }


def _towards_base(position, seconds):
    distance = np.linalg.norm(position, axis=1)
    factor = np.maximum(0., 1. - BASE_SPEED * seconds / np.maximum(distance, 1e-12))
    return position * factor[:, None]


def _return_to_base(series):
    recovered = _towards_base(series.own_center, series.previous_gap)
    chase = np.linalg.norm(series.center - recovered, axis=1) / series.gap
    return {"actor_modeled_return_to_base_rate": np.where(series.cycle_available, chase, 0.)}


def _directional_rates(series):
    dx, dy = series.change.T
    return np.column_stack((np.abs(dx), np.maximum(-dy, 0.), np.maximum(dy, 0.))) / series.cycle_time[:, None]


def _movement_components(prefix, values):
    return {f"{prefix}_{direction}": values[:, i] for i, direction in enumerate(("lateral", "netward", "rearward"))}


def _attack(series, recentered):
    receiver = _towards_base(series.opponent_center, series.gap) if recentered else series.opponent_center
    actor_x, actor_y = series.center.T
    receiver_x, receiver_y = receiver.T
    separation = np.maximum(.5, 3. + actor_y + receiver_y)
    center = np.arctan2(-receiver_x - actor_x, separation)
    fan = np.arctan2(np.array([-1.5, 1.5]) - actor_x[:, None], separation[:, None])
    opening = np.abs(fan - center[:, None])
    lo, hi = opening.min(axis=1), opening.max(axis=1)
    ratio = np.divide(lo, hi, out=np.zeros_like(lo), where=hi > 0.)
    name = "recentered" if recentered else "last_observed"
    return {f"attack_{name}_{term}": np.where(series.link, value, 0.)
            for term, value in (("minimum", lo), ("maximum", hi), ("ratio", ratio))}


def _prior_cycle_context(series):
    available = series.window(4)
    return {
        "older_own_zone": series.lag_category(_category(series.zone), 4),
        "older_own_cycle_duration": np.where(available, _prior(series.cycle_time, 2), 0.),
        "older_own_cycle_available": available.astype(float),
    }


def _turn(series):
    previous = _prior(series.change, 2)
    norm = np.linalg.norm(previous, axis=1)
    dot = np.sum(previous * series.change, axis=1)
    older_time = np.clip(_prior(series.cycle_time, 2), .25, 6.)
    reversal = np.maximum(0., norm * series.distance - dot)
    deceleration = np.maximum(0., norm / older_time - series.distance / series.cycle_time)
    available = series.window(4)
    return {
        "actor_turn_reversal": np.where(available, reversal, 0.),
        "actor_turn_reversal_rate": np.where(available, reversal / (older_time + series.cycle_time), 0.),
        "actor_turn_deceleration": np.where(available, deceleration, 0.),
    }


def _travel_control(series):
    own_shot = series.lag_category(series.shot, 2)
    available = series.cycle_available
    return {
        "previous_own_shot": own_shot,
        "previous_own_overhead": np.isin(own_shot, OVERHEAD).astype(float),
        "current_overhead": np.isin(series.shot, OVERHEAD).astype(float),
        "rear_to_front": (available & (series.own_center[:, 1] == 1) & (series.center[:, 1] == -1)).astype(float),
        "front_to_rear": (available & (series.own_center[:, 1] == -1) & (series.center[:, 1] == 1)).astype(float),
        "short_recovery": np.where(available, 1. / (.25 + series.previous_gap), 0.),
    }


def _lunge(travel):
    rate = travel["actor_cycle_displacement_rate"]
    rear_to_front = rate * travel["rear_to_front"] * travel["previous_own_overhead"]
    front_to_rear = rate * travel["front_to_rear"] * travel["current_overhead"]
    return {
        "actor_overhead_rear_to_front": rear_to_front,
        "actor_overhead_front_to_rear": front_to_rear,
        "actor_overhead_lunge_recovery": (rear_to_front + front_to_rear) * travel["short_recovery"],
    }


def _dose_flags(series):
    return {
        "actor_older_dose_available": series.window(4).astype(float),
        "receiver_older_dose_available": series.window(5).astype(float),
    }


def _excursion_dose(series, now):
    actor_history, receiver_history = series.earlier_cycle_states(now, 6.)
    receiver_now = series.past_receiver(now)
    return {
        **_movement_components("actor_direction_history", actor_history),
        **_movement_components("receiver_direction_history", receiver_history),
        **_movement_components("actor_direction_history_demand", actor_history * now),
        **_movement_components("receiver_direction_history_demand", receiver_history * receiver_now),
    }


def _two_compartments(series, immediate):
    stress = np.maximum(immediate - 1., 0.)
    extensions = {}
    for name, tau in (("fast", 4.), ("slow", 12.)):
        actor, receiver = series.earlier_cycle_states(stress, tau)
        for prefix, state, current in ((BILATERAL_ACTOR_PREFIX, actor, immediate),
                                       (BILATERAL_RECEIVER_PREFIX, receiver, series.past_receiver(immediate))):
            transformed = np.log1p(state)
            extensions[f"{prefix}{name}_dose"] = transformed
            extensions[f"{prefix}{name}_dose_x_demand"] = transformed * current
    return extensions


@dataclass(frozen=True)
class FeatureTransformer:
    shot_levels: tuple[str, ...]

    def to_state(self):
        return {"version": 1, "shot_levels": list(self.shot_levels), "zone_units": "coarse court cells"}

    @classmethod
    def from_state(cls, state):
        if state.get("version") != 1:
            raise ValueError("Unknown contact-zone feature checkpoint version")
        return cls(tuple(state["shot_levels"]))

    def transform(self, strokes, models=None):
        known = tuple(dict.fromkeys(("C9", CONTROL, *CANDIDATES, *ABLATIONS.values())))
        request = known if models is None else tuple(models)
        if unknown := set(request) - set(known):
            raise ValueError(f"Unknown contact-zone features: {sorted(unknown)}")
        series = _Sequence(strokes)
        c9, g9 = _controls(series, self.shot_levels)
        cache = {"C9": c9, CONTROL: g9}
        direction = _directional_rates(series)
        immediate = np.square(series.distance) / series.cycle_time**3
        parents = {
            **ABLATIONS, "no_base_recovery": "displacement_rate", "raw_attack_geometry": CONTROL,
            "prior_cycle_context": "displacement_rate", "overhead_travel_control": "directional_demand",
            "direction_current_only": "directional_demand", "scalar_dose_current_only": "displacement_rate",
            "bilateral_no_dose": "scalar_dose_current_only",
        }
        builders = {
            "displacement_rate": lambda: _displacement(series),
            "interval_reach": lambda: _interval_reach(series),
            "no_base_recovery": lambda: {"actor_no_recovery_gap_rate": series.distance / series.gap},
            "return_to_base": lambda: _return_to_base(series),
            "directional_demand": lambda: _movement_components("actor_current_rate", direction),
            "raw_attack_geometry": lambda: _attack(series, recentered=False),
            "attack_exposure": lambda: _attack(series, recentered=True),
            "prior_cycle_context": lambda: _prior_cycle_context(series),
            "turn_braking": lambda: _turn(series),
            "overhead_travel_control": lambda: _travel_control(series),
            "overhead_lunge": lambda: _lunge(build("overhead_travel_control")),
            "direction_current_only": lambda: {
                **_movement_components("receiver_current_rate", series.past_receiver(direction)), **_dose_flags(series),
            },
            "excursion_dose": lambda: _excursion_dose(series, direction),
            "scalar_dose_current_only": lambda: {
                "actor_present_proxy_demand": immediate,
                "receiver_last_proxy_demand": series.past_receiver(immediate),
                **_dose_flags(series),
            },
            "two_compartment": lambda: _two_compartments(series, immediate),
            "bilateral_no_dose": dict,
            "bilateral_dose": lambda: build("two_compartment"),
        }

        def build(name):
            if name not in cache:
                cache[name] = {**build(parents[name]), **builders[name]()}
            return cache[name]

        return {name: pd.DataFrame(build(name), index=series.index).reindex(strokes.index) for name in request}


def fit_features(train_strokes):
    """Freeze the training shot vocabulary for common interaction columns."""
    levels = set(_canonical_shot(train_strokes.shot)) - {MISSING}
    return FeatureTransformer(tuple(sorted(levels)))
