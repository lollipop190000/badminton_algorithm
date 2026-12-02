"""As-of tournament exposure and source-portable contact pressure."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCOPE = Path(__file__).resolve().parent
sys.path.insert(0, str(SCOPE.parent / "capacity_challenge"))
from challenge_features import ChallengeTasks, PREDICTOR_COLUMNS as TRAINING_COLUMNS  # noqa: E402
from portable_features import SHOT_FAMILIES, _categories  # noqa: E402


def summarize_history(entries):
    """Only completed previous dates can change a player's start-of-match reserve."""
    entries = entries.loc[entries["days_before"].between(1, 7)]
    if not entries["status"].isin(("played", "walkover")).all():
        raise ValueError("Use recorded played and verified walkover states only")
    listed_play = entries["status"].eq("played").to_numpy()
    duration = entries["minutes"].to_numpy(dtype=float)
    typical = entries["typical_minutes"].to_numpy(dtype=float)
    missing = listed_play & ~np.isfinite(duration)
    if (listed_play & (~np.isfinite(typical) | (typical <= 0))).any():
        raise ValueError("Every played entry requires an as-of expected duration")
    if (listed_play & np.isfinite(duration) & (duration <= 0)).any():
        raise ValueError("Measured played durations must be positive")
    duration = np.where(listed_play, np.where(missing, typical, duration), 0.)
    typical = np.where(listed_play, typical, 0.)
    lag = entries["days_before"].to_numpy(dtype=float)
    weight = np.exp2(-(lag - 1.) / 2.)
    days = {f"entries_day_{offset}": int((lag == offset).sum()) for offset in range(1, 8)}
    return {
        "work": float(weight @ duration), "typical": float(weight @ typical),
        "n_prior_played": int(listed_play.sum()), "n_missing_duration": int(missing.sum()),
        "n_walkover": int((~listed_play).sum()),
        "n_measured_duration": int((listed_play & ~missing).sum()),
        "distinct_prior_dates": int(len(np.unique(lag))),
        "last_entry_days_before": int(lag.min()) if len(lag) else 8,
        **days,
    }


def role_excess(actor_work, receiver_work, actor_typical, receiver_typical, actor_g, receiver_g):
    actor = np.log((45. + np.asarray(actor_work)) / (45. + np.asarray(actor_typical)))
    receiver = np.log((45. + np.asarray(receiver_work)) / (45. + np.asarray(receiver_typical)))
    signed = actor - receiver
    return signed * (.5 + np.asarray(actor_g)), -signed * (.5 + np.asarray(receiver_g))


KEYS = ["match_id", "set_id", "rally_id", "stroke_no"]
ACTIONS = (*KEYS, "actor_a", "shot")
PRESSURE_LEVELS = (
    ("role",),
    ("role", "previous_family"),
    ("role", "previous_family", "family"),
    ("role", "previous_family", "family", "phase"),
)
SHRINK = 25.


def action_context(strokes):
    """Build a zero-timing context from consecutive alternating contacts."""
    if not strokes.index.is_unique or strokes.duplicated(KEYS).any() or strokes[KEYS].isna().any(axis=None):
        raise ValueError("Expected known, unique source contacts")
    ordered = strokes.loc[:, list(ACTIONS)].sort_values(KEYS)
    family = pd.Series(_categories(ordered.shot), index=ordered.index).map(SHOT_FAMILIES).fillna("unknown")
    known_actor = ordered.actor_a.notna()
    actor = ordered.actor_a.fillna(False).astype(bool)
    within = ordered[KEYS[:-1]].eq(ordered[KEYS[:-1]].shift()).all(axis=1)
    adjacent = within & ordered.stroke_no.diff().eq(1) & known_actor & known_actor.shift(fill_value=False)
    alternating = adjacent & actor.ne(actor.shift(fill_value=False))
    previous_family = family.shift().where(alternating, "unknown")
    second = family.shift(2).where(alternating & alternating.shift(fill_value=False), "unknown")
    phase = np.asarray(("01_03", "04_06", "07_12", "13_plus"))[
        np.searchsorted([4, 7, 13], ordered.stroke_no.to_numpy(dtype=int), side="right")
    ]
    result = pd.DataFrame({
        "family": family,
        "previous_family": previous_family,
        "second_previous_family": second,
        "family_pair": previous_family.str.cat(family, sep="|"),
        "phase": phase,
        "log_stroke": np.log1p(ordered.stroke_no.to_numpy(dtype=float)),
    }, index=ordered.index)
    return result.reindex(strokes.index)


def pressure_tables(strokes):
    """Training percentile of actual endpoint effort, separately for each physical role."""
    tasks = ChallengeTasks(strokes)
    index = tasks.index[tasks.observed]
    actions = action_context(strokes).loc[index, ["previous_family", "family", "phase"]]
    effort = tasks.sequence.roles(tasks.work)[tasks.observed]
    if not len(index):
        raise ValueError("No measured current motion for the portable pressure lookup")
    bits = []
    for col, role in enumerate(("actor", "receiver")):
        q = pd.Series(effort[:, col], index=index)
        percentile = (q.rank(method="average") - .5) / len(q)
        bits.append(actions.assign(role=role, pressure=percentile))
    pressure = pd.concat(bits, ignore_index=True)
    table = []
    for levels in PRESSURE_LEVELS:
        groups = pressure.groupby(list(levels), observed=True)["pressure"].agg(["size", "mean"])
        table.append({
            "|".join(key if isinstance(key, tuple) else (key,)): [int(data["size"]), float(data["mean"])]
            for key, data in groups.iterrows()
        })
    return table


def portable_pressure(actions, table):
    result = {}
    for role in ("actor", "receiver"):
        input_cells = actions.assign(role=role)
        mean = np.full(len(actions), .5)
        for levels, layer in zip(PRESSURE_LEVELS, table, strict=True):
            keys = ("|".join(row) for row in input_cells[list(levels)].itertuples(index=False, name=None))
            groups = np.asarray([layer.get(key, (0., 0.)) for key in keys])
            mean = (SHRINK * mean + groups[:, 0] * groups[:, 1]) / (SHRINK + groups[:, 0])
        result[f"{role}_pressure"] = mean
    return pd.DataFrame(result, index=actions.index)

PRIOR = "B_prior_no_clock"
BASE = "B0"
TWIN = "B_schedule"
PRIMARY = "paired_tournament_reserve"
UNGATED = "ungated_tournament_reserve"
INDIVIDUAL = "individual_tournament_reserve"
SWAPPED = "swapped_previous_day_diagnostic"
ARMS = (BASE, TWIN, PRIMARY, UNGATED, INDIVIDUAL)
HISTORY = ("actor_history", "receiver_history")
PRIOR_COLUMNS = ("family", "previous_family", "second_previous_family", "family_pair", "phase")
MATCH_FIELDS = ("source", "tier", "round_group", "sex")
SCHEDULE_FIELDS = (
    "typical", "n_prior_played", "n_missing_duration", "n_walkover", "n_measured_duration",
    "distinct_prior_dates", "last_entry_days_before", *(f"entries_day_{n}" for n in range(1, 8)),
)


def attach_exposures(matches, entries):
    """Materialize deterministic per-athlete work/schedule before expanding to contacts."""
    if matches.match_id.duplicated().any():
        raise ValueError("Expected exactly one metadata row per identified focal match")
    eligible = matches.loc[matches["calendar_verified"].fillna(False).astype(bool)].copy()
    if eligible["tournament_id"].isna().any():
        raise ValueError("Calendar-verified matches require a canonical tournament edition")
    if not entries["role"].isin(("a", "b")).all():
        raise ValueError("Prior entries must be linked to a fixed roster role")
    registry = dict(tuple(entries.groupby(["match_id", "role"], sort=False)))
    empty = entries.iloc[:0]
    features = []
    for match in eligible.match_id:
        item = {"match_id": match}
        for side in ("a", "b"):
            values = summarize_history(registry.get((match, side), empty))
            item.update({f"{side}_{name}": value for name, value in values.items()})
        features.append(item)
    if not features:
        return eligible
    return eligible.merge(pd.DataFrame(features), on="match_id", how="left", validate="one_to_one")


def model_blocks(predictors, attached, actions, pressure):
    by_match = attached.set_index("match_id")
    if not by_match.index.is_unique:
        raise ValueError("Tournament exposure must be one row per focal match")
    meta = by_match.loc[predictors["match_id"]].set_axis(predictors.index)
    role_a = predictors["actor_a"].fillna(False).to_numpy(dtype=bool)

    def rotate(field, role):
        return np.where(role_a == (role == "actor"), meta[f"a_{field}"], meta[f"b_{field}"])

    base = actions.join(pressure).join(meta[list(MATCH_FIELDS)].astype("string").fillna("unknown"))
    schedule = pd.DataFrame(index=base.index)
    for role in ("actor", "receiver"):
        for name in ("elo", "rank"):
            x = pd.to_numeric(pd.Series(rotate(name, role)), errors="coerce").to_numpy()
            missing = ~np.isfinite(x)
            if name == "rank":
                missing |= x < 1.
                x = np.log1p(np.where(missing, 0., x))
            base[f"{role}_{name}"] = np.where(missing, 0., x)
            base[f"{role}_{name}_missing"] = missing.astype(float)
        for field in SCHEDULE_FIELDS:
            schedule[f"{role}_{field}"] = rotate(field, role)
    for name in ("elo", "rank"):
        base[f"actor_minus_receiver_{name}"] = base[f"actor_{name}"] - base[f"receiver_{name}"]
    difference = schedule.actor_typical - schedule.receiver_typical
    schedule["actor_typical_pressure"] = difference * (.5 + pressure.actor_pressure)
    schedule["receiver_typical_pressure"] = -difference * (.5 + pressure.receiver_pressure)
    schedule = base.join(schedule)
    a_actual, r_actual = rotate("work", "actor"), rotate("work", "receiver")
    a_norm, r_norm = rotate("typical", "actor"), rotate("typical", "receiver")
    actual = role_excess(a_actual, r_actual, a_norm, r_norm, pressure.actor_pressure, pressure.receiver_pressure)
    ungated = role_excess(a_actual, r_actual, a_norm, r_norm, .5, .5)
    individual = (np.log((45. + a_actual) / (45. + a_norm)) * (.5 + pressure.actor_pressure),
                  np.log((45. + r_actual) / (45. + r_norm)) * (.5 + pressure.receiver_pressure))
    diagnostics = pd.DataFrame({
        "actor_measured_work_minutes": a_actual, "receiver_measured_work_minutes": r_actual,
        "actor_norm_minutes": a_norm, "receiver_norm_minutes": r_norm,
        "actor_expected_current_effort_percentile": pressure.actor_pressure,
        "receiver_expected_current_effort_percentile": pressure.receiver_pressure,
        "actor_schedule_excess": np.log((45. + a_actual) / (45. + a_norm)),
        "receiver_schedule_excess": np.log((45. + r_actual) / (45. + r_norm)),
        "tournament_id": meta.tournament_id,
    }, index=base.index)
    histories = {PRIMARY: actual, UNGATED: ungated, INDIVIDUAL: individual,
                 SWAPPED: tuple(-part for part in actual)}
    blocks = {PRIOR: actions[list(PRIOR_COLUMNS)], BASE: base, TWIN: schedule}
    for name, terms in histories.items():
        history = pd.DataFrame(dict(zip(HISTORY, terms, strict=True)), index=base.index)
        blocks[name] = schedule.join(history)
    return blocks, diagnostics
