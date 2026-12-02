"""Causal projected-leg recovery state and its typically loaded paired control."""

from collections import deque
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "fatigue_reserve"))
sys.path.insert(0, str(SOURCE.parent / "portable_end"))
from portable_features import SHOT_FAMILIES, _categories, _previous as previous  # noqa: E402

KEYS = ["match_id", "set_id", "rally_id", "stroke_no"]
ORDER = ["match_id", "set_id", "rally_ord", "stroke_no"]
REFERENCE_COUNT = 25.
TAU_FRAMES = 45 * 30
ROLES = ("actor", "receiver")
HISTORY = ("actor_history", "receiver_history")
OPPORTUNITY = ("actor_opportunity", "receiver_opportunity")
ANCHOR = "B_no_pose_history"
BASE = "B"
TWIN = "B_plus_U"
PRIMARY = "observed_loaded_recovery"
CORE = ("shot_family", "previous_family", "family_pair", "ordinal_band", "log_stroke", "log_previous_seconds")
TAU_KEYS = ("side", "shot_family", "distance_class", "direction", "amplitude_class", "player")
EFFORT_KEYS = ("role", "previous_family", "shot_family")


def state_arrays(frames, starts, actor, actual, typical, response):
    """Read H(t) before booking q_t, and use the fixed f+18 release condition."""
    names = ("prior_work", "typical_prior_work", "mature_count", "mature_weight", "last_age_s",
             "unweighted_decline", "expectation_interaction", "history_contrast", "mean_amplitude",
             "censor_rate", "quality", "reference_count")
    result = {name: np.zeros((len(frames), 2)) for name in names}
    fields = response[["z", "amplitude", "censored", "quality", "reference_count"]].to_numpy(dtype=float)
    work = np.zeros((2, 2))
    moments = np.zeros((2, 8))
    count = np.zeros(2)
    last = np.full(2, -1)
    pending = deque()
    for i, frame in enumerate(frames):
        if starts[i]:
            pending.clear()
            work.fill(0.)
            moments.fill(0.)
            count.fill(0)
            last.fill(-1)
        else:
            decay = np.exp(-(frame - frames[i - 1]) / TAU_FRAMES)
            work *= decay
            moments *= decay
        while pending and pending[0][0] < frame - 3:
            maturity, patient, observation = pending.popleft()
            moments[patient] += observation * np.exp(-(frame - maturity) / TAU_FRAMES)
            count[patient] += 1
            last[patient] = maturity
        weights = moments[:, 0]
        values = (
            work[:, 0], work[:, 1], count, weights, np.where(last < 0, 0., (frame - last) / 30.),
            moments[:, 1] / (2. + weights), moments[:, 2] / (2. + weights), moments[:, 3] / (2. + weights),
            *(moments[:, j] / np.maximum(weights, 1e-15) for j in (4, 5, 6, 7)),
        )
        for name, value in zip(names, values, strict=True):
            result[name][i] = value
        patient = actor[i]
        z, amplitude, censored, quality, references = fields[i]
        if patient >= 0 and np.isfinite(z):
            own = work[patient]
            exposure = own / (own + 4.)
            observation = np.array([
                1., z, exposure[1] * z, (exposure[0] - exposure[1]) * z, amplitude, censored, quality, references,
            ])
            pending.append((frame + 18, patient, observation))
        work[:, 0] += actual[i]
        work[:, 1] += typical[i]
    return result


def finite_values(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


class Contacts:
    """Named fixed-player trajectories from disjoint source-defined observation segments."""

    def __init__(self, table):
        if not table.index.is_unique or table.duplicated(KEYS).any() or table[ORDER].isna().any(axis=None):
            raise ValueError("Native contact keys must be complete and unique")
        self.x = x = table.sort_values(ORDER, kind="stable")
        self.index = x.index
        self.frame = x.frame.to_numpy(dtype=int)
        if "mature_frame" in x and not np.array_equal(x.mature_frame.to_numpy(), self.frame + 18):
            raise ValueError("Pose recovery release times disagree with the registered maturity")
        if "current_cutoff" in x and not np.array_equal(x.current_cutoff.to_numpy(), self.frame - 3):
            raise ValueError("Current pose must stop at F_t minus three frames")
        self.actor = np.zeros(len(x), dtype=int)
        self.actor[:] = -1
        for _, roster in x.groupby("match_id", sort=False):
            names = sorted(roster.player.dropna().astype(str).unique())
            if len(names) != 2:
                raise ValueError("Expected a verified two-player singles roster in each source match")
            slotted = roster.player.map({name: i for i, name in enumerate(names)}).fillna(-1).astype(int)
            self.actor[self.index.get_indexer(roster.index)] = slotted
        aliases = {"net_kill": "push"}
        categories = _categories(x.shot_type).astype(object)
        self.shot = pd.Series(categories, index=x.index).replace(aliases).to_numpy(dtype=str)
        families = {**SHOT_FAMILIES, "press": "press"}
        self.family = np.asarray([families.get(shot, "unknown") for shot in self.shot])
        self.previous_family = previous(self.family)
        self.known = (self.actor >= 0) & (self.family != "unknown")
        self.stroke = x.stroke_no.to_numpy(dtype=int)
        self.dt = (self.frame - previous(self.frame)) / 30.
        self.same_set = x[KEYS[:2]].eq(x[KEYS[:2]].shift()).all(axis=1).to_numpy()
        self.same_point = self.same_set & x["rally_id"].eq(x["rally_id"].shift()).to_numpy()
        self.linked = (
            self.same_point & (self.stroke - previous(self.stroke) == 1)
            & self.known & previous(self.known) & (self.actor != previous(self.actor))
            & (self.dt >= .15) & (self.dt <= 3.)
        )
        positioned = x[[f"{role}_court_{axis}" for role in ROLES for axis in ("x", "y")]]
        coords = positioned.to_numpy(dtype=float, na_value=np.nan).reshape(-1, 2, 2)
        self.position = self.roles(coords)
        self.delta = self.position - previous(self.position)
        self.distance = np.linalg.norm(self.delta, axis=-1)
        pose_frame = self.roles(x[[f"{role}_ground_pose_frame" for role in ROLES]].to_numpy(
            dtype=float, na_value=np.nan
        ))
        if (np.isfinite(pose_frame) & (pose_frame > self.frame[:, None] - 3)).any():
            raise ValueError("A ground observation uses a pose after the current cutoff")
        pose_elapsed = (pose_frame - previous(pose_frame)) / 30.
        speed = self.distance / np.maximum(pose_elapsed, .15)
        source_distance = (
            np.isfinite(x["actor_distance_m"].to_numpy(dtype=float, na_value=np.nan))
            & np.isfinite(x["receiver_distance_m"].to_numpy(dtype=float, na_value=np.nan))
        )
        self.motion = (
            self.linked & (pose_elapsed >= .15).all(axis=1) & (pose_elapsed <= 3.).all(axis=1)
            & (speed <= 8.).all(axis=1) & np.isfinite(speed).all(axis=1) & source_distance
        )
        if "segment_flag" in x:
            self.motion &= x.segment_flag.eq("observed").to_numpy()
        rally_ord = x.rally_ord.to_numpy(dtype=int)
        next_point = (
            self.same_set & ~self.same_point & (self.stroke == 1) & (rally_ord - previous(rally_ord) == 1)
            & x.shot_type.isin(("serve", "flick_serve")).to_numpy()
            & self.known & previous(self.known) & (self.dt > 0.) & (self.dt <= 60.)
        )
        if "certified_between" in x:
            self.between = next_point & x["certified_between"].fillna(False).to_numpy(dtype=bool)
        else:
            self.between = next_point
        self.starts = ~(self.motion | self.between)
        prior_hitter = previous(self.actor)[:, None] == np.arange(2)[None, :]
        smash_prior = (previous(self.shot) == "smash")[:, None] & prior_hitter
        self.work = np.where(self.motion[:, None], self.distance / 2. + .5 * (np.minimum(speed, 5.) / 3.) ** 2
                             + .5 * smash_prior, 0.)
        self.last_axis = self.roles(self.delta)[:, 0, :]
        self.actor_d = self.roles(self.distance)[:, 0]
        self.speed = np.where(self.motion[:, None], speed, 0.)

    def roles(self, values):
        actor_first = (self.actor == 0).reshape((-1,) + (1,) * (values.ndim - 1))
        return np.where(actor_first, values, values[:, ::-1])

    def kinetics(self):
        side_x, depth = self.last_axis.T
        direction = np.where(np.abs(side_x) >= np.abs(depth), "lateral", np.where(depth >= 0, "netward", "rearward"))
        amplitude = finite_values(self.x["amplitude"])
        return pd.DataFrame({
            "side": self.x.side, "shot_family": self.family,
            "distance_class": np.where(self.actor_d < 1.5, "medium", "long"), "direction": direction,
            "amplitude_class": np.searchsorted([.10, .20], amplitude, side="right").astype(str),
            "player": self.x.player,
        }, index=self.index).astype("string")

    def effort_cells(self):
        return pd.DataFrame({
            "role": np.tile(np.asarray(ROLES), len(self.index)),
            "previous_family": np.repeat(self.previous_family, 2),
            "shot_family": np.repeat(self.family, 2),
        })

    def can_measure(self):
        value = finite_values(self.x.response_seconds)
        return (self.motion & (self.actor_d >= .5) & self.x.response_valid.fillna(False).to_numpy(dtype=bool)
                & np.isfinite(value) & (value > 0.) & (value <= .5))


def reference_fit(cells, values, names):
    cells = cells.assign(value=values)
    if cells.empty:
        raise ValueError("At least one previous pose-motion task must support the training reference")
    references = []
    for layer in range(1, len(names) + 1):
        key_fields = list(names[:layer])
        ranges = cells.groupby(key_fields, observed=True, sort=True)["value"].agg(["median", "size"])
        references.append({
            "|".join(map(str, key if isinstance(key, tuple) else (key,))):
            [float(row["median"]), int(row["size"])] for key, row in ranges.iterrows()
        })
    return {"pooled_median": float(cells.value.median()), "pooled_n": len(cells), "levels": references}


def reference_predict(cells, reference, names):
    mean = np.full(len(cells), reference["pooled_median"])
    latest = np.full(len(cells), reference["pooled_n"])
    for layer, index in enumerate(reference["levels"], start=1):
        token = ("|".join(map(str, r)) for r in cells[list(names[:layer])].itertuples(index=False, name=None))
        values = np.asarray([index.get(key, (0., 0.)) for key in token])
        count = values[:, 1]
        mean = (REFERENCE_COUNT * mean + count * values[:, 0]) / (REFERENCE_COUNT + count)
        latest = np.where(count > 0., count, latest)
    return mean, latest


def fit_references(training):
    contacts = Contacts(training)
    donor = contacts.can_measure()
    measured = contacts.kinetics().loc[donor]
    tau = finite_values(contacts.x.response_seconds)[donor]
    effort = contacts.effort_cells().loc[np.repeat(contacts.motion, 2)]
    actual = contacts.roles(contacts.work)[contacts.motion].ravel()
    return {"responses": reference_fit(measured, tau, TAU_KEYS),
            "effort": reference_fit(effort, actual, EFFORT_KEYS)}


def response_events(contacts, reference):
    expected, support = reference_predict(contacts.kinetics(), reference, TAU_KEYS)
    raw = contacts.x
    recovered = finite_values(raw.response_seconds)
    eligible = contacts.can_measure()
    quality = (finite_values(raw.pre_count) / 5. + finite_values(raw.trough_count) / 8.
               + finite_values(raw.recovery_count) / 15.) / 3.
    return pd.DataFrame({
        "z": np.where(eligible, np.clip((recovered - expected) / .10, -2.5, 2.5), np.nan),
        "amplitude": np.nan_to_num(finite_values(raw.amplitude), nan=0.),
        "censored": np.nan_to_num(finite_values(raw.censored), nan=0.),
        "quality": np.nan_to_num(np.clip(quality, 0., 1.), nan=0.),
        "reference_count": support,
    }, index=contacts.index)


def blocks_for_event(strokes, fit):
    contacts = Contacts(strokes)
    exposure = response_events(contacts, fit["responses"])
    typical = reference_predict(contacts.effort_cells(), fit["effort"], EFFORT_KEYS)[0].reshape(-1, 2)
    typical = contacts.roles(np.where(contacts.motion[:, None], typical, 0.))
    states = state_arrays(contacts.frame, contacts.starts, contacts.actor, contacts.work, typical, exposure)
    x = contacts.x
    known_clock = contacts.linked | contacts.between
    dt = np.where(contacts.linked, contacts.dt, 0.)
    frame_t = contacts.frame
    start = np.maximum.accumulate(np.where(~contacts.same_point, np.arange(len(x)), 0))
    elapsed = np.maximum(0., (frame_t - frame_t[start]) / 30.)
    points = contacts.roles(contacts.position)
    movement = contacts.roles(np.where(contacts.motion[:, None, None], contacts.delta, 0.))
    speed = contacts.roles(contacts.speed)
    distance = np.linalg.norm(movement, axis=-1)
    q = contacts.roles(contacts.work)
    past_action = np.where(contacts.linked, contacts.previous_family, "unknown")
    baseline = {
        "shot_family": contacts.family, "previous_family": past_action,
        "family_pair": [f"{first}|{later}" for first, later in zip(past_action, contacts.family, strict=True)],
        "ordinal_band": np.searchsorted([4, 7, 13], contacts.stroke, side="right").astype(str),
        "log_stroke": np.log1p(contacts.stroke), "log_previous_seconds": np.log1p(dt),
        "rally_elapsed": np.log1p(elapsed), "set": x.set_id.astype(str), "actor_camera_side": x.side.astype(str),
        "certified_between": contacts.between.astype(float),
        "possible_rest_seconds": np.where(contacts.between, np.log1p(np.maximum(0., contacts.dt)), 0.),
        "known_time_link": known_clock.astype(float),
        "motion_usable": contacts.motion.astype(float), "episode_reset": contacts.starts.astype(float),
    }
    terms = {key: contacts.roles(state) for key, state in states.items()}
    interactions, history = {}, {}
    for j, role in enumerate(ROLES):
        point = points[:, j, :]
        available = f"{role}_ground_flag"
        if available in x:
            baseline[available] = x[available].fillna("unknown").astype(str)
        baseline.update({
            f"{role}_zone_x": np.nan_to_num(point[:, 0], nan=0.),
            f"{role}_zone_y": np.nan_to_num(point[:, 1], nan=0.),
            f"{role}_zone_observed": np.isfinite(point).all(axis=1).astype(float),
            f"{role}_incoming_x": movement[:, j, 0],
            f"{role}_incoming_y": movement[:, j, 1],
            f"{role}_current_distance": distance[:, j], f"{role}_current_speed": speed[:, j],
            f"{role}_current_work": np.log1p(q[:, j]),
        })
        for suffix in ("left_extension", "right_extension", "pose_age_frames", "box_height"):
            field = finite_values(x[f"{role}_{suffix}"])
            baseline[f"{role}_{suffix}_observed"] = np.isfinite(field).astype(float)
            baseline[f"{role}_{suffix}"] = np.nan_to_num(field, nan=0.)
        common_history = ("prior_work", "mature_count", "mature_weight", "last_age_s", "unweighted_decline",
                          "mean_amplitude", "censor_rate", "quality", "reference_count")
        for field in common_history:
            baseline[f"{role}_{field}"] = terms[field][:, j]
        interactions[f"{role}_opportunity"] = terms["expectation_interaction"][:, j]
        history[f"{role}_history"] = terms["history_contrast"][:, j]
    common = pd.DataFrame(baseline, index=contacts.index)
    twin = common.join(pd.DataFrame(interactions, index=common.index))
    primary = twin.join(pd.DataFrame(history, index=common.index))
    # The observation recorded after the present hit is not part of any risk feature.
    diagnostics = pd.DataFrame({
        "as_of_frame": frame_t - 3, "source_kinematics_supported": contacts.motion,
        "as_of_actor_mature_observations": terms["mature_count"][:, 0],
        "as_of_receiver_mature_observations": terms["mature_count"][:, 1],
        "as_of_actor_contrast": terms["history_contrast"][:, 0],
        "as_of_receiver_contrast": terms["history_contrast"][:, 1],
        "as_of_actor_typical_work": terms["typical_prior_work"][:, 0],
        "as_of_receiver_typical_work": terms["typical_prior_work"][:, 1],
    }, index=common.index)
    blocks = {ANCHOR: common[list(CORE)], BASE: common, TWIN: twin, PRIMARY: primary}
    return {key: block.reindex(strokes.index) for key, block in blocks.items()}, diagnostics.reindex(strokes.index)
