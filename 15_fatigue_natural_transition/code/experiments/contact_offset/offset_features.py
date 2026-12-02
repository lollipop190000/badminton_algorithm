"""Small, contact-time corrections to the frozen three-event anchor."""

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

_CONTACT_ZONE = Path(__file__).resolve().parent.parent / "contact_zone"
sys.path.insert(0, str(_CONTACT_ZONE))
from zone_features import PREDICTOR_COLUMNS, _prior, _Sequence, valid_feature_rows  # noqa: E402

CONTROL = "O_time"
REFERENCE_GAP = .8
TIME_LIMIT = 1.5
ABLATIONS = {
    "relative_tempo": "tempo_context",
    "two_window_preparation": "preparation_main",
    "reach_margin": "reach_main",
    "recovery_chase": "chase_static",
    "directional_arrival": "direction_main",
    "angular_opening": "angular_static",
    "turn_impulse": "turn_main",
    "direction_repetition": "direction_no_dose",
    "dual_recovery": "dual_no_dose",
    "bilateral_residual": "bilateral_no_dose",
}
CANDIDATES = tuple(ABLATIONS)
MEMORY_MODELS = ("turn_impulse", "direction_repetition", "dual_recovery", "bilateral_residual")
BILATERAL_MODELS = ("bilateral_residual", "bilateral_no_dose")
BILATERAL_ACTOR_PREFIX = "actor_memory_"
BILATERAL_RECEIVER_PREFIX = "receiver_memory_"
TIME_COLUMN = "incoming_log_ratio"
ROLE_SUFFIXES = ("log_acute_q", "log_opportunity", "compartment_dose")
BILATERAL_COLUMNS = {
    name: tuple((TIME_COLUMN, *(prefix + term for term in terms))
                for prefix in (BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX))
    for name, terms in (("bilateral_residual", ROLE_SUFFIXES), ("bilateral_no_dose", ROLE_SUFFIXES[:2]))
}
GRID_METERS = np.array([5.18 / 3., 6.70 / 3.])
RECOVERY_SPEED = 2.8
REACTION_SECONDS = .15
ACCELERATION = 6.
SPEED_LIMIT = 5.
REACH_METERS = .65
MARGIN_SMOOTH_SECONDS = .30
TEMPO_SHRINKAGE = 25
TEMPO_FOLDS = 5


def _signed_time(sequence):
    return np.clip(np.log(sequence.gap / REFERENCE_GAP), -TIME_LIMIT, TIME_LIMIT)


def _actions_and_time(sequence):
    previous = sequence.lag_category(sequence.shot, 1)
    pair = np.char.add(np.char.add(previous, "|"), sequence.shot)
    return pd.DataFrame({"previous": previous, "pair": pair, "time": _signed_time(sequence)})


def _time_table(frame):
    if frame.empty:
        raise ValueError("Cannot estimate reference tempo without eligible training contacts")
    center = float(frame.time.mean())
    by_previous = {
        name: float((rows.time.sum() + TEMPO_SHRINKAGE * center) / (len(rows) + TEMPO_SHRINKAGE))
        for name, rows in frame.groupby("previous", sort=True)
    }
    by_pair = {
        name: float((rows.time.sum() + TEMPO_SHRINKAGE * by_previous[rows.previous.iloc[0]]) /
                    (len(rows) + TEMPO_SHRINKAGE))
        for name, rows in frame.groupby("pair", sort=True)
    }
    return {
        "global": center, "previous": by_previous, "pair": by_pair,
        "count": len(frame), "previous_counts": frame.previous.value_counts().to_dict(),
        "pair_counts": frame.pair.value_counts().to_dict(),
    }


def _expected_tempo(frame, table):
    prior = frame.previous.map(table["previous"]).fillna(table["global"])
    return frame.pair.map(table["pair"]).fillna(prior).to_numpy(dtype=float)


def _take_aligned(values, strokes, ordered_index, default):
    if values is None:
        series = default
    elif isinstance(values, pd.Series):
        if not values.index.equals(strokes.index):
            raise ValueError("Expected metadata aligned to the original predictor row index")
        series = values
    else:
        series = pd.Series(values, index=strokes.index)
    if series.isna().any():
        raise ValueError("Training dyad and eligibility metadata cannot be missing")
    return series.loc[ordered_index].to_numpy()


def _minimum_time(distance):
    effective = np.maximum(0., distance - REACH_METERS)
    transition = SPEED_LIMIT**2 / (2. * ACCELERATION)
    return REACTION_SECONDS + np.where(
        effective <= transition,
        np.sqrt(2. * effective / ACCELERATION),
        SPEED_LIMIT / ACCELERATION + (effective - transition) / SPEED_LIMIT,
    )


def _shortage(distance, elapsed):
    return expit((_minimum_time(distance) - elapsed) / MARGIN_SMOOTH_SECONDS)


def _recovery(position, duration):
    distance = np.linalg.norm(position, axis=1)
    factor = np.maximum(0., 1. - RECOVERY_SPEED * duration / np.maximum(distance, 1e-12))
    return position * factor[:, None]


def _opening(actor, receiver):
    actor_x, actor_y = actor.T
    receiver_x, receiver_y = receiver.T
    separation = 6.70 + actor_y + receiver_y
    defended = np.arctan2(-receiver_x - actor_x, separation)
    angular_target = np.arctan2(np.array([-2.59, 2.59]) - actor_x[:, None], separation[:, None])
    span = angular_target[:, 1] - angular_target[:, 0]
    most_open = np.abs(angular_target - defended[:, None]).max(axis=1)
    return span, most_open


def _older_velocity(sequence, current):
    return np.where(sequence.window(4)[:, None], _prior(current, 2), 0.)


def _repetition(sequence, velocity):
    horizontal, depth = velocity.T
    directions = np.column_stack((np.abs(horizontal), np.maximum(-depth, 0.), np.maximum(depth, 0.)))
    impulse = np.column_stack((sequence.cycle_available, directions))
    actor, _ = sequence.earlier_cycle_states(impulse, 6.)
    count = actor[:, 0]
    aligned = np.sum(directions * actor[:, 1:], axis=1) / (1. + count)
    return np.log1p(count), np.log1p(aligned)


def _dual_state(sequence, demand):
    surplus = np.maximum(0., demand - 1.)
    impulse = np.column_stack((sequence.cycle_available, surplus))
    fast = sequence.earlier_cycle_states(impulse, 4.)
    slow = sequence.earlier_cycle_states(impulse, 12.)
    summaries = []
    for fast_state, slow_state in zip(fast, slow, strict=True):
        nf, hf = fast_state.T
        ns, hs = slow_state.T
        dose = .5 * (np.log1p(hf / (1. + nf)) + np.log1p(hs / (1. + ns)))
        summaries.append((np.log1p(ns), dose))
    return summaries


def _geometry_blocks(sequence, requested):
    """Build bounded low-dimensional mechanical terms on untouched R3 chronology."""
    delta = sequence.change * GRID_METERS
    distance = np.linalg.norm(delta, axis=1)
    time = sequence.cycle_time
    speed = distance / time
    velocity = delta / time[:, None]
    gap, rest = sequence.gap, sequence.previous_gap
    features = {}
    if requested & {"two_window_preparation", "preparation_main"}:
        receive, prepare = (expit((.65 - interval) / .18) for interval in (gap, rest))
        features.update(preparation_main={"short_incoming": receive, "short_prior_recovery": prepare},
                        two_window_preparation={"two_short_windows": receive * prepare})
    if requested & {"reach_margin", "reach_main"}:
        required = _minimum_time(distance)
        features.update(reach_main={"minimum_travel_seconds": required, "log_cycle_ratio": np.log(time / 1.6)},
                        reach_margin={"reach_shortage": expit((required - time) / MARGIN_SMOOTH_SECONDS)})
    if requested & {"recovery_chase", "chase_static"}:
        reset = _recovery(sequence.own_center * GRID_METERS, rest)
        chase = np.linalg.norm(sequence.center * GRID_METERS - reset, axis=1)
        static = _shortage(distance, gap)
        change = np.where(sequence.cycle_available, _shortage(chase, gap) - static, 0.)
        features.update(chase_static={"log_recovery_window": np.log(rest / .8), "static_chase_shortage": static},
                        recovery_chase={"modeled_recovery_shortage_change": change})
    if requested & {"directional_arrival", "direction_main"}:
        magnitude = np.log1p(speed)
        fore_aft = delta[:, 1] / np.maximum(distance, 1e-12)
        features.update(direction_main={"log_displacement_rate": magnitude, "signed_depth_fraction": fore_aft},
                        directional_arrival={"depth_fraction_x_displacement_rate": magnitude * fore_aft})
    if requested & {"angular_opening", "angular_static"}:
        actor = sequence.center * GRID_METERS
        receiver = sequence.opponent_center * GRID_METERS
        span, open_angle = _opening(actor, receiver)
        _, recovered = _opening(actor, _recovery(receiver, gap))
        features.update(angular_static={"target_angular_span": span, "last_opponent_open_angle": open_angle},
                        angular_opening={"modeled_recovery_open_angle_change": np.where(
                            sequence.link, recovered - open_angle, 0.,
                        )})
    if requested & {"turn_impulse", "turn_main"}:
        previous = _older_velocity(sequence, velocity)
        earlier_speed = np.linalg.norm(previous, axis=1)
        effort = np.maximum(0., speed * earlier_speed - np.sum(previous * velocity, axis=1))
        features.update(turn_main={"log_displacement_rate": np.log1p(speed),
                                   "log_older_own_cycle_rate": np.log1p(earlier_speed)},
                        turn_impulse={"log_turn_impulse": np.log1p(effort)})
    if requested & {"direction_repetition", "direction_no_dose"}:
        opportunity, aligned = _repetition(sequence, velocity)
        features.update(direction_no_dose={"log_displacement_rate": np.log1p(speed),
                                           "log_prior_opportunity": opportunity},
                        direction_repetition={"log_direction_repetition": aligned})
    if requested & {"dual_recovery", "dual_no_dose", *BILATERAL_MODELS}:
        demand = np.minimum(16., np.square(distance / 2.) / time**3)
        (actor_n, actor_dose), (receiver_n, receiver_dose) = _dual_state(sequence, demand)
        actor_q = np.log1p(demand)
        receiver_q = np.log1p(sequence.past_receiver(demand))
        features.update(
            dual_no_dose={"log_acute_q": actor_q, "log_opportunity": actor_n},
            dual_recovery={"compartment_dose": actor_dose},
            bilateral_no_dose={
                BILATERAL_ACTOR_PREFIX + ROLE_SUFFIXES[0]: actor_q,
                BILATERAL_ACTOR_PREFIX + ROLE_SUFFIXES[1]: actor_n,
                BILATERAL_RECEIVER_PREFIX + ROLE_SUFFIXES[0]: receiver_q,
                BILATERAL_RECEIVER_PREFIX + ROLE_SUFFIXES[1]: receiver_n,
            },
            bilateral_residual={
                BILATERAL_ACTOR_PREFIX + ROLE_SUFFIXES[2]: actor_dose,
                BILATERAL_RECEIVER_PREFIX + ROLE_SUFFIXES[2]: receiver_dose,
            },
        )
    return features


@dataclass
class FeatureTransformer:
    """Training-only tempo reference and locked residual features."""

    tempo: dict
    fold_tempos: dict = field(default_factory=dict, repr=False)
    match_folds: dict = field(default_factory=dict, repr=False)

    def to_state(self):
        return {"version": 1, "tempo": self.tempo, "tempo_shrinkage": TEMPO_SHRINKAGE,
                "grid_meters": GRID_METERS.tolist(), "time_reference_seconds": REFERENCE_GAP,
                "tempo_crossfit_folds": len(self.fold_tempos)}

    @classmethod
    def from_state(cls, state):
        if state.get("version") != 1:
            raise ValueError("Unknown offset feature state")
        return cls(state["tempo"])

    def _tempo_rows(self, sequence, strokes, actions, crossfit):
        if not crossfit:
            return _expected_tempo(actions, self.tempo)
        if not self.fold_tempos:
            raise ValueError("Cross-fitted tempos are only available in the fitted training state")
        match = strokes.loc[sequence.index, "match_id"].astype(str)
        folds = match.map(self.match_folds)
        if folds.isna().any():
            raise ValueError("Cross-fitted tempos are restricted to original training matches")
        output = np.empty(len(match))
        for fold, table in self.fold_tempos.items():
            rows = folds.eq(fold).to_numpy()
            output[rows] = _expected_tempo(actions.loc[rows], table)
        return output

    def transform(self, strokes, models=None, crossfit=False):
        available = (CONTROL, *CANDIDATES, *ABLATIONS.values())
        request = available if models is None else tuple(models)
        needed = set(request)
        if unknown := needed - set(available):
            raise ValueError(f"Unknown offset feature columns: {sorted(unknown)}")
        needed.update(ABLATIONS[name] for name in request if name in ABLATIONS)
        sequence = _Sequence(strokes)
        signed_time = _signed_time(sequence)
        feature_columns = _geometry_blocks(sequence, needed)
        if needed & {"relative_tempo", "tempo_context"}:
            expected = self._tempo_rows(sequence, strokes, _actions_and_time(sequence), crossfit)
            feature_columns.update(tempo_context={"expected_incoming_log_ratio": expected},
                                   relative_tempo={"absolute_tempo_surprise": np.abs(signed_time - expected)})
        features = {CONTROL: {TIME_COLUMN: signed_time}}
        for name in request:
            if name == CONTROL:
                continue
            matched = feature_columns.get(ABLATIONS.get(name), {})
            features[name] = {TIME_COLUMN: signed_time, **matched, **feature_columns[name]}
        return {name: pd.DataFrame(features[name], index=sequence.index).reindex(strokes.index)
                for name in request}


def fit_features(train_strokes, *, groups=None, eligible=None, group_folds=None):
    """Learn expected tempo by dyad-disjoint training folds and a full train dictionary."""
    sequence = _Sequence(train_strokes)
    base = _actions_and_time(sequence)
    dyads = _take_aligned(groups, train_strokes, sequence.index, train_strokes["match_id"]).astype(str)
    mask = _take_aligned(eligible, train_strokes, sequence.index,
                         pd.Series(True, index=train_strokes.index)).astype(bool)
    mask &= (sequence.stroke >= 4) & sequence.window(3)
    members = sorted(set(dyads), key=lambda x: sha256(x.encode("utf-8")).hexdigest())
    k = min(TEMPO_FOLDS, len(members))
    if group_folds is None:
        group_folds = {group: pos % k for pos, group in enumerate(members)}
    elif set(group_folds) != set(members):
        raise ValueError("Every training dyad must have exactly one tempo fold")
    fold = np.array([group_folds[dyad] for dyad in dyads], dtype=int)
    match = train_strokes.loc[sequence.index, "match_id"].astype(str)
    match_dyads = pd.DataFrame({"match": match.to_numpy(), "dyad": dyads, "fold": fold}).drop_duplicates()
    if match_dyads.match.duplicated().any():
        raise ValueError("Training match cannot cross tempo dyads")
    full = _time_table(base.loc[mask])
    fold_values = sorted(set(fold))
    fold_tempos = {i: _time_table(base.loc[mask & (fold != i)]) for i in fold_values} if len(fold_values) > 1 else {}
    return FeatureTransformer(full, fold_tempos, dict(zip(match_dyads.match, match_dyads.fold, strict=True)))
