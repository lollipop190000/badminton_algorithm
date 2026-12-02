"""Portable within-match work and recovery proxies, queried before the current work pulse."""

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
import pandas as pd

from reserve_data import KEY, MAX_BETWEEN_SECONDS, POSITION_COLUMNS, PREDICTOR_COLUMNS, TRAINING_COLUMNS
from portable_features import (
    MISSING_SHOT, STATISTICS, _Contacts, _categories, _fit_table, _instantaneous,
    _lookup_observations, _previous as _prior, _stat, _table_rows,
)

LEGACY_CONTROL = "Bp"
INSTANT_CONTROL = "B_inst"
CONTROL = INSTANT_CONTROL
CANDIDATES = (
    "rally_ledger", "rally_fast_recovery", "work_rest_recovery", "bounded_store", "two_store",
    "critical_work", "previous_bout", "relative_capacity", "bilateral_balance", "fatigue_susceptibility",
)
MEMORY_MODELS = CANDIDATES
ABLATIONS = {name: name + "_no_load" for name in CANDIDATES}
HISTORY_COLUMNS = ("actor_history", "receiver_history")
OPPORTUNITY_COLUMNS = ("actor_opportunity", "receiver_opportunity")
CAPACITY_COLUMNS = ("actor_capacity_context", "receiver_capacity_context")
POSITION_FOLDS = 5
MAX_LIVE_SECONDS = 10.
LIVE_TAUS = np.array([20., 30., 40., 120.])


class _Sequence:
    """Order actual time by source point ordinal with named athletes fixed within a match."""

    def __init__(self, strokes):
        if not strokes.index.is_unique or strokes.duplicated(KEY).any():
            raise ValueError("Expected unique contact keys and input row index")
        if strokes[[*KEY, "rally_ord", "player_a", "player_b"]].isna().any(axis=None):
            raise ValueError("Contact order and fixed-player names must be known")
        frame = strokes.loc[:, list(PREDICTOR_COLUMNS)].sort_values(
            ["match_id", "set_id", "rally_ord", "stroke_no"], kind="stable")
        self.index = frame.index
        self.stroke = frame.stroke_no.to_numpy(dtype=float)
        self.shot = _categories(frame.shot)
        self.actor_a = frame.actor_a.fillna(False).to_numpy(dtype=bool)
        time = frame.time.to_numpy(dtype=float)
        dt = time - _prior(time)
        ordinal = frame.rally_ord.to_numpy(dtype=int)
        match_set = frame[[*KEY[:2], "player_a", "player_b"]]
        same_set = match_set.eq(match_set.shift()).all(axis=1).to_numpy()
        same_rally = same_set & frame.rally_id.eq(frame.rally_id.shift()).to_numpy()
        known = (frame.history_valid.fillna(False).to_numpy(dtype=bool) & frame.actor_a.notna().to_numpy()
                 & np.isfinite(time) & (self.shot != MISSING_SHOT))
        positive = np.isfinite(dt) & (dt > 0.)
        self.live = (
            same_rally & known & _prior(known) & positive & (dt <= MAX_LIVE_SECONDS)
            & (self.stroke - _prior(self.stroke) == 1) & (self.actor_a != _prior(self.actor_a))
        )
        intact = pd.Series(known & ((self.stroke == 1) | self.live), index=frame.index)
        intact = intact.groupby([frame[column] for column in KEY[:-1]], sort=False).cummin().to_numpy()
        self.between = (
            ~same_rally & same_set & (ordinal - _prior(ordinal) == 1) & (self.stroke == 1)
            & known & _prior(intact) & positive & (dt <= MAX_BETWEEN_SECONDS)
            & frame.rally_link.fillna(False).to_numpy(dtype=bool)
        )
        self.elapsed = np.where(self.live | self.between, dt, 0.)
        self.interval_seconds = np.clip(self.elapsed, .15, 3.)
        self.valid = (self.stroke >= 4) & self.live

    def roles(self, values):
        """Reorder fixed A/B to current hitter/receiver, or invert the same permutation."""
        role = self.actor_a.reshape((-1,) + (1,) * (values.ndim - 1))
        return np.where(role, values, values[:, ::-1])


def valid_feature_rows(strokes):
    sequence = _Sequence(strokes)
    return pd.Series(sequence.valid, index=sequence.index, name="valid_feature_rows").reindex(strokes.index)


def _work(sequence, distance):
    current = sequence.roles(distance)
    velocity = np.minimum(5., current / sequence.interval_seconds[:, None])
    smash = np.column_stack((sequence.shot == "smash", np.zeros(len(current))))
    role_cost = np.clip(current / 2. + .5 * np.square(velocity / 3.) + .5 * smash, 0., 4.)
    return np.where(sequence.live[:, None], sequence.roles(role_cost), 0.)


def _state_curves(sequence, effort):
    """Both channels use the same recurrence. Channel zero uses work and one uses unit opportunity."""
    n = len(sequence.index)
    answer = {name: np.zeros((n, 2, 2)) for name in CANDIDATES}
    capacity_context = np.zeros((n, 2))
    diagnostics = np.zeros((n, 4))

    discrete = np.zeros((4, 2, 2))  # within-rally work, fast rally, two-rate work, bounded debt
    decayed = np.zeros((len(LIVE_TAUS), 2, 2))
    critical = np.zeros((2, 2))
    bout = np.zeros((2, 2))
    completed_actual = np.zeros(2)
    capacity = np.ones((2, 2))
    bout_age = episode_age = last_gap = 0.
    rally_intervals = completed_intervals = episode_intervals = certified_breaks = 0

    for i, (live, between, elapsed) in enumerate(zip(sequence.live, sequence.between, sequence.elapsed)):
        if not (live or between):
            discrete.fill(0.)
            decayed.fill(0.)
            critical.fill(0.)
            bout.fill(0.)
            completed_actual.fill(0.)
            capacity.fill(1.)
            bout_age = episode_age = last_gap = 0.
            rally_intervals = completed_intervals = episode_intervals = certified_breaks = 0
        elif between:
            bout[:] = discrete[0]
            bout_age = last_gap = elapsed
            completed_actual += discrete[0, :, 0]
            completed_intervals += rally_intervals
            capacity[:, 0] = np.clip((20. + completed_actual) / (20. + completed_intervals), .5, 2.)
            discrete[:2].fill(0.)
            rally_intervals = 0
            certified_breaks += 1
        else:
            bout_age += elapsed

        if live or between:
            episode_age += elapsed
            discrete[1] *= np.exp(-elapsed / 30.)
            discrete[2] *= np.exp(-elapsed / (25. if between else 75.))
            discrete[3] *= np.exp(-elapsed / (25. if between else 60.))
            decayed *= np.exp(-elapsed / LIVE_TAUS)[:, None, None]
            critical *= np.exp(-elapsed / 45.)

        # Query the state before storing the work leading into this contact.
        e20, e30, e40, e120 = decayed
        asymmetry = np.log1p(e40 / 6.)
        answer["rally_ledger"][i] = np.log1p(discrete[0] / 6.)
        answer["rally_fast_recovery"][i] = np.log1p(discrete[1] / 6.)
        answer["work_rest_recovery"][i] = np.log1p(discrete[2] / 6.)
        answer["bounded_store"][i] = discrete[3]
        answer["two_store"][i] = .65 * np.log1p(e20 / 5.) + .35 * np.log1p(e120 / 20.)
        answer["critical_work"][i] = np.log1p(critical / 4.)
        answer["previous_bout"][i] = np.log1p(bout / 8.) * np.exp(-bout_age / 35.)
        answer["relative_capacity"][i] = np.log1p(e40 / (6. * capacity))
        answer["bilateral_balance"][i] = asymmetry - .5 * asymmetry[::-1]
        answer["fatigue_susceptibility"][i] = np.log1p(e30 / 6.) * np.log1p(effort[i, :, None])
        capacity_context[i] = np.log(capacity[:, 0])
        diagnostics[i] = (episode_age, episode_intervals, certified_breaks, last_gap)

        if live:
            pulse = np.column_stack((effort[i], np.ones(2)))
            discrete[:3] += pulse
            discrete[3] = 1. - (1. - discrete[3]) * np.exp(-pulse / 6.)
            decayed += pulse
            critical += np.maximum(0., pulse - sequence.interval_seconds[i])
            rally_intervals += 1
            episode_intervals += 1
    return answer, capacity_context, diagnostics


def _history(sequence, effort):
    return _state_curves(sequence, effort)[0]


def _legacy(contacts, sequence, shot_levels):
    fields = {
        "shot": contacts.shot,
        "prev_shot": contacts.prev_shot,
        "shot_pair": contacts.pair,
        "previous_own_shot": contacts.own_actions()[0],
        **_instantaneous(contacts, shot_levels),
    }
    return pd.DataFrame(fields, index=contacts.index).reindex(sequence.index)


@dataclass
class FeatureTransformer:
    """Serialized training-only role/pair displacement lookup with optional grouped OOF tables."""

    shot_levels: tuple[str, ...]
    table: dict
    fold_tables: dict = field(default_factory=dict, repr=False)
    match_folds: dict = field(default_factory=dict, repr=False)

    def to_state(self):
        return {"version": 1, "lookup": self.table, "statistics": list(STATISTICS),
                "shot_levels": list(self.shot_levels), "live_max_seconds": MAX_LIVE_SECONDS,
                "verified_gap_max_seconds": MAX_BETWEEN_SECONDS, "position_folds": len(self.fold_tables)}

    @classmethod
    def from_state(cls, state):
        if state.get("version") != 1 or state.get("statistics") != list(STATISTICS):
            raise ValueError("Unsupported reserve feature state")
        return cls(tuple(state["shot_levels"]), state["lookup"])

    def _portable_distances(self, sequence, contacts, crossfit):
        if crossfit:
            if not self.fold_tables:
                raise ValueError("Grouped position folds are only available in the training transformer")
            if set(contacts.match) - self.match_folds.keys():
                raise ValueError("Only training matches can receive cross-fitted displacement")
            folds = np.array([self.match_folds[match] for match in contacts.match])
            distances = np.empty((len(contacts.index), 2))
            for fold, table in self.fold_tables.items():
                mask = folds == fold
                distances[mask] = _stat(_table_rows(contacts, mask, table), "d50")
        else:
            mask = np.ones(len(contacts.index), dtype=bool)
            distances = _stat(_table_rows(contacts, mask, self.table), "d50")
        same_order = pd.DataFrame(distances, index=contacts.index).loc[sequence.index].to_numpy()
        return sequence.roles(same_order)

    def _temporal(self, strokes, crossfit):
        sequence = _Sequence(strokes)
        contacts = _Contacts(strokes)
        distance = self._portable_distances(sequence, contacts, crossfit)
        effort = _work(sequence, distance)
        history, capacity, diagnostics = _state_curves(sequence, effort)
        role_effort = sequence.roles(effort)
        audit = pd.DataFrame(diagnostics, index=sequence.index, columns=[
            "episode_age_seconds", "episode_prior_intervals", "certified_breaks", "last_certified_gap_seconds",
        ])
        audit["actor_current_work"], audit["receiver_current_work"] = role_effort.T
        return sequence, contacts, history, sequence.roles(capacity), audit

    def dose_diagnostics(self, strokes, *, crossfit=False):
        _, _, _, _, audit = self._temporal(strokes, crossfit)
        return audit.reindex(strokes.index)

    def transform(self, strokes, models=None, crossfit=False):
        available = (LEGACY_CONTROL, INSTANT_CONTROL, *CANDIDATES, *ABLATIONS.values())
        request = available if models is None else tuple(models)
        if unknown := set(request) - set(available):
            raise ValueError(f"Unknown reserve feature blocks: {sorted(unknown)}")
        sequence, contacts, history, capacity, audit = self._temporal(strokes, crossfit)
        legacy = _legacy(contacts, sequence, self.shot_levels)
        instant = legacy.join(np.log1p(audit).add_prefix("log_"))
        result = {LEGACY_CONTROL: legacy, INSTANT_CONTROL: instant}
        for name, no_load in ABLATIONS.items():
            if not ({name, no_load} & set(request)):
                continue
            role = sequence.roles(history[name])
            frame = pd.DataFrame(role[:, :, 1], index=sequence.index, columns=OPPORTUNITY_COLUMNS)
            if name == "relative_capacity":
                frame[list(CAPACITY_COLUMNS)] = capacity
            result[no_load] = frame
            result[name] = frame.assign(**dict(zip(HISTORY_COLUMNS, role[:, :, 0].T, strict=True)))
        return {name: result[name].reindex(strokes.index) for name in request}


def fit_features(train_strokes, *, groups=None, group_folds=None):
    """Fit measured Shuttle displacement summaries for portable, out-of-match inference."""
    sequence = _Sequence(train_strokes)
    contacts = _Contacts(train_strokes)
    contacts.valid &= pd.Series(sequence.live, index=sequence.index).loc[contacts.index].to_numpy()
    metadata, values = _lookup_observations(contacts, train_strokes)
    if isinstance(groups, pd.Series) and not groups.index.equals(train_strokes.index):
        raise ValueError("Movement grouping must align to predictor rows")
    if groups is None:
        groups = train_strokes.match_id
    match_group = pd.DataFrame({"match": train_strokes.match_id.astype(str),
                                "group": np.asarray(groups).astype(str)}).drop_duplicates()
    if match_group.match.duplicated().any():
        raise ValueError("A physical match cannot cross movement training groups")
    order = sorted(set(match_group.group), key=lambda group: (sha256(group.encode("utf-8")).hexdigest(), group))
    if group_folds is None:
        k = min(POSITION_FOLDS, len(order))
        group_folds = {group: index % k for index, group in enumerate(order)}
    elif set(group_folds) != set(order):
        raise ValueError("Position lookup requires exactly one fold per training group")
    match_folds = dict(zip(match_group.match, match_group.group.map(group_folds).astype(int), strict=True))
    observed_fold = metadata.match.map(match_folds).to_numpy(dtype=int)
    full = _fit_table(metadata, values, np.ones(len(metadata), dtype=bool))
    folds = sorted(set(match_folds.values()))
    held = {fold: _fit_table(metadata, values, observed_fold != fold) for fold in folds} if len(folds) > 1 else {}
    return FeatureTransformer(tuple(sorted(set(contacts.shot) - {MISSING_SHOT})), full, held, match_folds)
