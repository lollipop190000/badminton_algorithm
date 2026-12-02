"""Estimate movement from training coordinates and deploy from contact timing and actions."""

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import expit

RALLY_KEYS = ("match_id", "set_id", "rally_id")
ORDER_KEYS = (*RALLY_KEYS, "stroke_no")
PREDICTOR_COLUMNS = (*ORDER_KEYS, "time", "actor_a", "shot")
POSITION_COLUMNS = ("a_x", "a_y", "b_x", "b_y")
TRAINING_COLUMNS = (*PREDICTOR_COLUMNS, *POSITION_COLUMNS)
TRAINING_FOLDS = 5
SHRINK_COUNT = 25.
MINIMUM_SECONDS = .15
POWER_DECAY_SECONDS = 10.
SMASH_DECAY_SECONDS = 6.
HALF_LENGTH = 6.7
SCENARIO_ACCELERATION = 6.
SCENARIO_SPEED = 5.

CANDIDATES = (
    "relative_tempo", "acceleration_requirement", "reach_tail", "directional_rate",
    "prior_excursion", "depth_reversal", "chase_duty", "overhead_repetition",
    "excess_power_history", "bilateral_power",
)
ABLATIONS = {
    "relative_tempo": "Bp",
    "acceleration_requirement": "Bp",
    "reach_tail": "Bp",
    "directional_rate": "Bp",
    "prior_excursion": "demand_current_only",
    "depth_reversal": "demand_current_only",
    "chase_duty": "Bp",
    "overhead_repetition": "overhead_count_only",
    "excess_power_history": "power_current_only",
    "bilateral_power": "bilateral_current_only",
}
BILATERAL_MODELS = ("bilateral_power", "bilateral_current_only")
BILATERAL_ACTOR_PREFIX = "actor_memory_"
BILATERAL_RECEIVER_PREFIX = "receiver_memory_"
MEMORY_MODELS = ("prior_excursion", "depth_reversal", "chase_duty", "overhead_repetition",
                 "excess_power_history", "bilateral_power")

SHOT_ALIASES = {
    "short_service": "serve", "long_service": "serve", "short_serve": "serve",
    "long_serve": "serve", "service": "serve", "flick_serve": "serve",
    "clear": "high_clear", "clear_shot": "high_clear", "lob": "under_clear",
    "lift": "under_clear", "net": "hairpin", "net_shot": "hairpin",
    "push_rush": "push", "block": "defensive_shot", "defense": "defensive_shot",
}
SHOT_FAMILIES = {
    "serve": "serve", "high_clear": "overhead", "smash": "overhead", "drop": "overhead",
    "drive": "flat", "push": "flat", "hairpin": "net", "under_clear": "underarm",
    "defensive_shot": "underarm",
}
MISSING_SHOT = "unknown"
STATISTICS = (
    "log_gap_median", "log_gap_iqr",
    *(f"{name}_{role}" for name in ("d20", "d50", "d80", "lateral", "netward", "rearward",
                                   "central_excursion", "typical_power") for role in ("H", "R")),
)
STAT_COLUMNS = dict(zip(STATISTICS, range(len(STATISTICS))))


def _previous(values, steps=1):
    result = np.zeros_like(values)
    result[steps:] = values[:-steps]
    return result


def _categories(shots):
    normalized = shots.astype("string").str.strip().str.lower().str.replace(r"[ -]+", "_", regex=True)
    return normalized.replace(SHOT_ALIASES).replace("", MISSING_SHOT).fillna(MISSING_SHOT).to_numpy(dtype=str)


def _families(shots):
    return np.array([SHOT_FAMILIES.get(shot, "other") for shot in shots], dtype=str)


def _pairs(previous, current):
    return np.char.add(np.char.add(previous, "|"), current)


class _Contacts:
    """Chronology and roles from predictor-only fields."""

    def __init__(self, strokes):
        if not strokes.index.is_unique or strokes.duplicated(list(ORDER_KEYS)).any():
            raise ValueError("Contact keys and input row index must be unique")
        if strokes[list(ORDER_KEYS)].isna().any(axis=None):
            raise ValueError("Contact keys cannot be missing")
        frame = strokes.loc[:, list(PREDICTOR_COLUMNS)].sort_values(list(ORDER_KEYS), kind="stable")
        self.index = frame.index
        self.match = frame.match_id.astype(str).to_numpy()
        self.stroke = frame.stroke_no.to_numpy(dtype=float)
        self.time = frame.time.to_numpy(dtype=float)
        self.actor_a = frame.actor_a.fillna(False).to_numpy(dtype=bool)
        known = frame.actor_a.notna().to_numpy()
        self.shot = _categories(frame.shot)
        self.family = _families(self.shot)
        keys = frame[list(RALLY_KEYS)]
        same_rally = keys.eq(keys.shift()).all(axis=1).to_numpy()
        adjacent = same_rally & (self.stroke - _previous(self.stroke) == 1)
        self.action_link = adjacent & known & _previous(known)
        self.prev_shot = np.where(self.action_link, _previous(self.shot), MISSING_SHOT)
        self.pair = _pairs(self.prev_shot, self.shot)
        self.family_pair = _pairs(_families(self.prev_shot), self.family)
        gap = self.time - _previous(self.time)
        self.typed_link = self.action_link & (self.shot != MISSING_SHOT) & (self.prev_shot != MISSING_SHOT)
        self.valid = self.typed_link & np.isfinite(gap) & (gap > 0)
        self.gap = np.where(self.valid, gap, 0.)
        start = np.maximum.accumulate(np.where(same_rally, 0, np.arange(len(frame))))
        elapsed = self.time - self.time[start]
        self.elapsed = np.where((self.stroke[start] == 1) & np.isfinite(elapsed) & (elapsed >= 0), elapsed, 0.)

    def roles(self, values):
        """Swap A/B into H/R order or swap H/R back into A/B order."""
        return np.where(self.actor_a.reshape((-1,) + (1,) * (values.ndim - 1)), values, values[:, ::-1])

    def lag(self, values, steps=1):
        linked = self.valid.copy()
        for offset in range(1, steps):
            linked &= _previous(self.valid, offset)
        return np.where(linked.reshape((-1,) + (1,) * (values.ndim - 1)), _previous(values, steps), 0.)

    def prior_roles(self, values, steps=1):
        return self.roles(self.lag(self.roles(values), steps))

    def own_actions(self):
        """Summarize prior calls for the current player, indexed within a rally."""
        previous = np.full(len(self.index), MISSING_SHOT, dtype=object)
        own_count = np.zeros(len(self.index))
        overhead_count = np.zeros(len(self.index))
        smash_age = np.zeros(len(self.index))
        smash_pulse = np.zeros(len(self.index))
        last = [MISSING_SHOT, MISSING_SHOT]
        last_three = [[], []]
        last_smash = np.full(2, np.nan)
        pulse = np.zeros(2)
        for i, (active, link, shot, family, current_time) in enumerate(zip(
            self.actor_a, self.typed_link, self.shot, self.family, self.time,
        )):
            if not link:
                last = [MISSING_SHOT, MISSING_SHOT]
                last_three = [[], []]
            if not self.valid[i]:
                last_smash.fill(np.nan)
                pulse.fill(0.)
            else:
                pulse *= np.exp(-self.gap[i] / SMASH_DECAY_SECONDS)
            role = int(not active)
            previous[i] = last[role]
            own_count[i] = len(last_three[role])
            overhead_count[i] = sum(last_three[role])
            if np.isfinite(last_smash[role]):
                smash_age[i] = max(0., current_time - last_smash[role])
            smash_pulse[i] = pulse[role]
            last[role] = shot
            last_three[role] = (last_three[role] + [family == "overhead"])[-3:]
            if shot == "smash" and np.isfinite(current_time):
                last_smash[role] = current_time
                pulse[role] += 1.
        return previous, own_count, overhead_count, smash_age, smash_pulse

    def prior_recovering_load(self, effort):
        fixed = self.roles(effort)
        before = np.zeros_like(fixed)
        state = np.zeros(2)
        fades = np.exp(-self.gap / POWER_DECAY_SECONDS)
        for i, (valid, fade) in enumerate(zip(self.valid, fades)):
            if valid:
                state *= fade
                before[i] = state
                state += fixed[i]
            else:
                state.fill(0.)
        return self.roles(before)


def valid_feature_rows(strokes):
    contacts = _Contacts(strokes)
    return pd.Series(contacts.valid, index=contacts.index, name="valid_feature_rows").reindex(strokes.index)


def _lookup_observations(contacts, train):
    positions = train.loc[contacts.index, list(POSITION_COLUMNS)].to_numpy(dtype=float).reshape(-1, 2, 2)
    observed = np.isfinite(positions).all(axis=(1, 2))
    good = contacts.valid & observed & _previous(observed)
    delta = contacts.roles(positions - _previous(positions))[good]
    elapsed = contacts.gap[good]
    distance = np.linalg.norm(delta, axis=2)
    central = contacts.roles(np.linalg.norm(positions - [0., HALF_LENGTH / 2], axis=2))[good]
    matches = contacts.match[good]
    sources = np.array([
        match.split(":", 1)[0] if match.startswith(("ShuttleSet:", "ShuttleSet22:")) else "other"
        for match in matches
    ])
    values = np.column_stack([
        np.log(np.maximum(elapsed, MINIMUM_SECONDS)), distance,
        abs(delta[:, :, 0]), np.maximum(delta[:, :, 1], 0.), np.maximum(-delta[:, :, 1], 0.),
        central, np.square(distance) / np.maximum(elapsed, MINIMUM_SECONDS)[:, None]**3,
    ])
    metadata = pd.DataFrame({"match": matches, "source": sources, "pair": contacts.pair[good],
                             "family_pair": contacts.family_pair[good]})
    return metadata, values


def _summarize_source(values):
    log_gap = values[:, 0]
    p25, p75 = np.quantile(log_gap, [.25, .75])
    distances = np.quantile(values[:, 1:3], [.20, .50, .80], axis=0)
    return np.concatenate([
        [np.median(log_gap), p75 - p25],
        distances.ravel(),
        values[:, 3:9].mean(axis=0),
        np.median(values[:, 9:13], axis=0),
    ])


def _summarize(sources, values):
    return np.mean([_summarize_source(values[sources == source]) for source in sorted(set(sources))], axis=0)


def _shrink(estimated, parent, count):
    weight = count / (count + SHRINK_COUNT)
    return weight * estimated + (1 - weight) * parent


def _fit_table(metadata, values, usable):
    data = metadata.loc[usable]
    if data.empty:
        raise ValueError("No valid coordinate intervals in the dictionary training matches")
    sources = metadata.source.to_numpy()
    global_summary = _summarize(sources[usable], values[usable])
    by_family = {}
    for group, rows in data.groupby("family_pair", sort=True).groups.items():
        points = np.asarray(rows, dtype=int)
        summary = _summarize(sources[points], values[points])
        by_family[group] = {"count": len(points), "values": _shrink(summary, global_summary, len(points)).tolist()}
    by_pair = {}
    for group, rows in data.groupby("pair", sort=True).groups.items():
        points = np.asarray(rows, dtype=int)
        family_key = metadata.loc[points[0], "family_pair"]
        stats = _summarize(sources[points], values[points])
        summary = _shrink(stats, np.asarray(by_family[family_key]["values"]), len(points))
        by_pair[group] = {"count": len(points), "family_pair": family_key, "values": summary.tolist()}
    return {
        "global": {"count": len(data), "values": global_summary.tolist()},
        "family_pair": by_family, "pair": by_pair,
    }


def _table_rows(contacts, rows, table):
    labels, first, inverse = np.unique(contacts.pair[rows], return_index=True, return_inverse=True)
    # Build each action-pair vector once and reuse it across all matching contacts.
    defaults = table["global"]
    pair_values = [
        table["pair"].get(pair, table["family_pair"].get(family, defaults))["values"]
        for pair, family in zip(labels, contacts.family_pair[rows][first])
    ]
    return np.asarray(pair_values, dtype=float).reshape(-1, len(STATISTICS))[inverse]


def _stat(table, name):
    col = STAT_COLUMNS[name + "_H"]
    return table[:, col:col + 2]


def _by_role(name, values):
    return {f"actor_{name}": values[:, 0], f"receiver_{name}": values[:, 1]}


def _interactions(values, name, category, levels):
    return {f"{name}_category_{i}": values * (category == level) for i, level in enumerate(levels)}


def _instantaneous(contacts, levels):
    log_gap = np.log(np.maximum(contacts.gap, MINIMUM_SECONDS))
    time_terms = {
        "log_gap": log_gap,
        **{f"gap_hinge_{i}": np.maximum(0., log_gap - np.log(k)) for i, k in enumerate((.4, .75, 1.2))},
    }
    return {
        "log_stroke": np.log(np.maximum(1., contacts.stroke)),
        "log_elapsed": np.log1p(contacts.elapsed),
        **time_terms,
        **{column: values for name, term in time_terms.items()
           for column, values in _interactions(term, name, contacts.shot, levels).items()},
    }


def _relative_tempo(contacts, table):
    center = table[:, STAT_COLUMNS["log_gap_median"]]
    scale = np.maximum(.15, table[:, STAT_COLUMNS["log_gap_iqr"]] / 1.349)
    relative = (np.log(np.maximum(contacts.gap, MINIMUM_SECONDS)) - center) / scale
    families = ("overhead", "flat", "net")
    low, high = np.maximum(-relative, 0.), np.maximum(relative, 0.)
    return {
        "relative_low_tempo_gap": low, "relative_high_tempo_gap": high,
        **_interactions(low, "relative_low_tempo_gap", contacts.family, families),
        **_interactions(high, "relative_high_tempo_gap", contacts.family, families),
    }


def _acceleration(contacts, table):
    reaction_adjusted = np.maximum(contacts.gap - MINIMUM_SECONDS, MINIMUM_SECONDS)
    acceleration = np.log1p(2 * _stat(table, "d50") / reaction_adjusted[:, None]**2)
    return {"acceleration_requirement_difference": acceleration[:, 0] - acceleration[:, 1],
            **_by_role("acceleration_requirement", acceleration)}


def _minimum_time(distance):
    speed, acceleration = SCENARIO_SPEED, SCENARIO_ACCELERATION
    changeover = speed**2 / (2 * acceleration)
    return MINIMUM_SECONDS + np.where(distance <= changeover, np.sqrt(2 * distance / acceleration),
                                      distance / speed + speed / (2 * acceleration))


def _reach(contacts, table):
    distance = np.stack([_stat(table, name) for name in ("d20", "d50", "d80")], axis=2)
    margin = _minimum_time(distance) - contacts.gap[:, None, None]
    tail = expit(margin / MINIMUM_SECONDS).mean(axis=2)
    return _by_role("reach_tail", tail)


def _direction(contacts, table):
    interval = np.maximum(contacts.gap, MINIMUM_SECONDS)[:, None]
    return {
        name: value
        for direction in ("lateral", "netward", "rearward")
        for name, value in _by_role(f"{direction}_rate", np.log1p(_stat(table, direction) / interval)).items()
    }


def _prior_excursion(contacts, table, current):
    observed_excursion = np.where(contacts.valid[:, None], _stat(table, "central_excursion"), 0.)
    prior = contacts.prior_roles(observed_excursion, steps=2)[:, 0]
    prior_time = np.maximum(MINIMUM_SECONDS, contacts.lag(contacts.gap))
    excursion = np.log1p(prior / prior_time)
    return {
        "actor_prior_excursion_rate": excursion,
        "actor_prior_excursion_demand": excursion * current["actor_reach_tail"],
    }


def _depth_reversal(contacts, table):
    depth = _stat(table, "netward") - _stat(table, "rearward")
    signed_speed = depth / np.maximum(contacts.gap, MINIMUM_SECONDS)[:, None]
    earlier = contacts.prior_roles(signed_speed)
    reversing = signed_speed * earlier < 0
    midpoint_dt = np.maximum(MINIMUM_SECONDS, (contacts.gap + contacts.lag(contacts.gap)) / 2)
    reversal = np.where(reversing, abs(signed_speed - earlier) / midpoint_dt[:, None], 0.)
    return _by_role("depth_reversal", np.log1p(reversal))


def _chase_duty(contacts, prior_own):
    earlier = contacts.lag(contacts.gap)
    followed_opponent = contacts.actor_a != _previous(contacts.actor_a)
    own_two_back = contacts.actor_a == _previous(contacts.actor_a, 2)
    eligible = (earlier > 0) & followed_opponent & own_two_back
    share = np.divide(contacts.gap, contacts.gap + earlier, out=np.full(len(earlier), .5), where=eligible) - .5
    return {
        "actor_chase_duty": share,
        **_interactions(share, "actor_chase_duty", _families(prior_own), ("overhead", "flat", "net", "underarm", "serve")),
    }


def _power_pressure(contacts, table):
    power = _stat(table, "d50")**2 / np.maximum(contacts.gap, MINIMUM_SECONDS)[:, None]**3
    median = _stat(table, "typical_power")
    excess = np.maximum(power - median, 0.)
    return {
        **_by_role("present_proxy_power", np.log1p(power)),
        **_by_role("typical_pair_power", np.log1p(median)),
        **_by_role("present_excess_power", np.log1p(excess)),
    }, excess


def _power_history(contacts, excess, current):
    memory = np.log1p(contacts.prior_recovering_load(excess))
    return {
        BILATERAL_ACTOR_PREFIX + "excess_power": memory[:, 0],
        BILATERAL_RECEIVER_PREFIX + "excess_power": memory[:, 1],
        BILATERAL_ACTOR_PREFIX + "x_pressure": memory[:, 0] * current["actor_acceleration_requirement"],
        BILATERAL_RECEIVER_PREFIX + "x_pressure": memory[:, 1] * current["receiver_reach_tail"],
    }


@dataclass
class FeatureTransformer:
    """Training-only lookup statistics and score-blind contact feature formulas."""

    shot_levels: tuple[str, ...]
    table: dict
    training_group_count: int
    training_folds: int
    fold_tables: tuple = field(default_factory=tuple, repr=False)
    match_folds: dict = field(default_factory=dict, repr=False)

    def training_audit(self):
        folds_in_group = np.bincount(np.array(list(self.match_folds.values()), dtype=int),
                                   minlength=self.training_folds)
        return [
            {"match_id": match, "feature_fold": fold,
             "training_dictionary_matches": self.training_group_count - int(folds_in_group[fold])}
            for match, fold in sorted(self.match_folds.items())
        ]

    def to_state(self):
        return {
            "version": 1, "shot_levels": list(self.shot_levels), "lookup": self.table,
            "statistics": list(STATISTICS), "shrink_pseudo_count": SHRINK_COUNT,
            "source_pooling": "equal source weights for estimates within each level",
            "crossfit": {
                "folds": self.training_folds, "maximum_folds": TRAINING_FOLDS,
                "rule": "sort match_id by SHA256 and assign folds round-robin",
                "training_groups": self.training_group_count,
            },
        }

    @classmethod
    def from_state(cls, state):
        if state.get("version") != 1 or state.get("statistics") != list(STATISTICS):
            raise ValueError("Unsupported portable feature state")
        crossfit = state["crossfit"]
        return cls(tuple(state["shot_levels"]), state["lookup"], crossfit["training_groups"], crossfit["folds"])

    def _rows(self, contacts, crossfit):
        all_rows = np.ones(len(contacts.index), dtype=bool)
        if not crossfit:
            return _table_rows(contacts, all_rows, self.table)
        if not self.fold_tables:
            raise ValueError("No cross-fitted dictionaries in this deployment state")
        if set(contacts.match) - self.match_folds.keys():
            raise ValueError("Cross-fitting is restricted to an original training match")
        fold_ids = np.array([self.match_folds[m] for m in contacts.match], dtype=int)
        result = np.empty((len(contacts.index), len(STATISTICS)))
        for fold, table in enumerate(self.fold_tables):
            rows = fold_ids == fold
            result[rows] = _table_rows(contacts, rows, table)
        return result

    def transform(self, strokes, models=None, crossfit=False):
        available = tuple(dict.fromkeys(("A0", "Bp", *CANDIDATES, *ABLATIONS.values())))
        request = available if models is None else tuple(models)
        if unknown := set(request) - set(available):
            raise ValueError(f"Unknown portable feature block: {sorted(unknown)}")
        contacts = _Contacts(strokes)
        table = self._rows(contacts, crossfit)
        last_own, own_count, overhead_count, smash_age, smash_pulse = contacts.own_actions()
        cache = {
            "A0": {"shot": contacts.shot, "prev_shot": contacts.prev_shot, "shot_pair": contacts.pair,
                   "previous_own_shot": last_own},
        }

        def combined_demand():
            return {**_acceleration(contacts, table), **_reach(contacts, table), **_direction(contacts, table)}

        def power_history():
            _, excess = _power_pressure(contacts, table)
            return _power_history(contacts, excess, build("power_current_only"))

        parents = {
            **ABLATIONS, "Bp": "A0", "demand_current_only": "Bp", "overhead_count_only": "Bp",
            "power_current_only": "demand_current_only", "bilateral_current_only": "power_current_only",
        }
        builders = {
            "Bp": lambda: _instantaneous(contacts, self.shot_levels),
            "relative_tempo": lambda: _relative_tempo(contacts, table),
            "acceleration_requirement": lambda: _acceleration(contacts, table),
            "reach_tail": lambda: _reach(contacts, table),
            "directional_rate": lambda: _direction(contacts, table),
            "demand_current_only": combined_demand,
            "prior_excursion": lambda: _prior_excursion(contacts, table, build("demand_current_only")),
            "depth_reversal": lambda: _depth_reversal(contacts, table),
            "chase_duty": lambda: _chase_duty(contacts, last_own),
            "overhead_count_only": lambda: {
                "prior_own_contacts": own_count,
                "prior_own_overheads": overhead_count,
                "overhead_repeat_x_present": overhead_count * (contacts.family == "overhead"),
            },
            "overhead_repetition": lambda: {
                "own_smash_age_x_overhead": np.log1p(smash_age) * (contacts.family == "overhead"),
                "own_smash_pulse_x_overhead": smash_pulse * (contacts.family == "overhead"),
            },
            "power_current_only": lambda: _power_pressure(contacts, table)[0],
            "excess_power_history": power_history,
            "bilateral_current_only": dict,
            "bilateral_power": lambda: build("excess_power_history"),
        }

        def build(name):
            if name not in cache:
                cache[name] = {**build(parents[name]), **builders[name]()}
            return cache[name]

        return {name: pd.DataFrame(build(name), index=contacts.index).reindex(strokes.index) for name in request}


def fit_features(train_strokes):
    """Fit over match-grouped coordinates, returning OOF and train-all dictionaries."""
    contacts = _Contacts(train_strokes)
    metadata, values = _lookup_observations(contacts, train_strokes)
    order = sorted(set(contacts.match), key=lambda match: (sha256(match.encode("utf-8")).hexdigest(), match))
    folds = min(TRAINING_FOLDS, len(order))
    if folds < 2:
        raise ValueError("At least two training matches are needed for cross-fitted dictionaries")
    assignment = {match: i % folds for i, match in enumerate(order)}
    observed_fold = metadata.match.map(assignment).to_numpy(dtype=int)
    held_out_tables = tuple(_fit_table(metadata, values, observed_fold != fold) for fold in range(folds))
    all_table = _fit_table(metadata, values, np.ones(len(metadata), dtype=bool))
    return FeatureTransformer(tuple(sorted(set(contacts.shot) - {MISSING_SHOT})), all_table,
                              len(order), folds, held_out_tables, assignment)
