"""Shuttle match partitions, a causal three-contact prefix and separate rally truth."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
CONTACTS = ROOT / "01_data_16zone/results/processed/merged_elite_QF_SF_F.csv"
MANIFEST = ROOT / "01_data_16zone/results/splits/match_split_manifest.csv"
CLOCKS = ROOT / "15_fatigue_natural_transition/results/runs/20261201-natural-v3/clock_audit.csv"
LEDGER = ROOT / "14_stamina_policy_integration/results/runs/20261125-opening-cost-ledger-codex"
BUDGETS = LEDGER / "ledger_budget_table.csv"
PROVENANCE = (CONTACTS, MANIFEST, CLOCKS, CLOCKS.parent / "RUN.json", LEDGER / "RUN.json",
              LEDGER / "ledger_opening.parquet", LEDGER / "ledger_records.parquet", BUDGETS)
RALLY_KEY = ["match_id", "set_id", "rally_id"]
KEY = [*RALLY_KEY, "stroke_no"]
POSITION = ("a_x", "a_y", "b_x", "b_y")
SPLITS = ("train", "validation", "test")
MODELS = ("m0", "m3")
SOURCE_COORDS = ["player_x", "player_y", "opponent_x", "opponent_y"]
SHOT_NAMES = ("defensive_shot", "drive", "drop", "hairpin", "high_clear", "push", "smash", "under_clear")
SERVES = ("short_service", "long_service")


def _splits(split_names):
    names = (split_names,) if isinstance(split_names, str) else tuple(split_names)
    if not names or set(names) - set(SPLITS):
        raise ValueError("Use the released Shuttle train/validation/test match split names")
    return names


@lru_cache(maxsize=None)
def checked_output(path):
    manifest = json.loads((path.parent / "RUN.json").read_text(encoding="utf-8"))
    expected = {item["path"]: item["sha256"] for item in manifest["outputs"]}
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected.get(path.name) != actual:
        raise ValueError(f"Released artifact no longer matches the published bytes: {path.name}")
    return path


def load_contacts(split_names, *, with_targets=False, through_stroke=None):
    """Project source columns; headline opening reads no fourth-contact values."""
    names = _splits(split_names)
    manifest = pd.read_csv(MANIFEST, usecols=["match_id", "split", "video"])
    if manifest.match_id.duplicated().any() or manifest.video.duplicated().any():
        raise ValueError("A match or broadcast appears in two partitions")
    roles = ["player_A", "player_B", "hitter", "frame_num", "shot_type_standardized", "shot_target_zone"]
    columns = [*KEY, *roles, *SOURCE_COORDS]
    if with_targets:
        columns.extend(("terminal", "actual_rally_winner"))
    match = manifest.loc[manifest.split.isin(names), ["match_id", "split"]]
    selected = match.match_id.unique()
    slices = []
    for frame in pd.read_csv(CONTACTS, usecols=columns, chunksize=20000):
        mask = frame.match_id.isin(selected)
        if through_stroke is not None:
            mask &= frame.stroke_no.le(through_stroke)
        slices.append(frame.loc[mask])
    clock = pd.read_csv(checked_output(CLOCKS), usecols=["match_id", "fps", "clock_valid"])
    raw = pd.concat(slices, ignore_index=True).merge(match, on="match_id", validate="many_to_one").merge(
        clock, on="match_id", validate="many_to_one").sort_values(KEY, kind="stable")
    if raw.duplicated(KEY).any():
        raise ValueError("Duplicate source contacts in Shuttle partitions")
    frame = raw[KEY + ["split"]].copy()
    frame["time"] = raw.frame_num / raw.fps.where(raw.clock_valid)
    frame["actor_a"] = raw.hitter.eq("A").astype("boolean").where(raw.hitter.isin(["A", "B"]))
    frame["shot"] = raw.shot_type_standardized
    frame["zone"] = raw.shot_target_zone
    frame["a_x"], frame["a_y"] = raw.player_x, raw.player_y
    frame["b_x"], frame["b_y"] = -raw.opponent_x, 13.4 - raw.opponent_y
    frame["player_a"], frame["player_b"] = raw.player_A, raw.player_B
    if with_targets:
        frame["actual_win_a"] = raw.actual_rally_winner.eq("A").astype("boolean").where(
            raw.actual_rally_winner.isin(["A", "B"]))
        belongs = raw.actual_rally_winner.eq(raw.hitter) & raw.actual_rally_winner.isin(["A", "B"])
        frame["event"] = np.select([raw.terminal.eq(0), raw.terminal.eq(1) & belongs,
                                     raw.terminal.eq(1) & ~belongs & frame.actual_win_a.notna()],
                                    ["C2", "W1", "L0"], default="unknown")
    frame = frame.reset_index(drop=True)
    frame.attrs["inputs"] = [CONTACTS, MANIFEST, CLOCKS]
    return frame


def _archived_openings(names):
    columns = [*RALLY_KEY, "split", "state_i", "parity", "opening_A", "opening_B", "model_id"]
    rows = pd.read_parquet(checked_output(LEDGER / "ledger_opening.parquet"), columns=columns,
                           filters=[("split", "in", list(names))])
    merge = [*RALLY_KEY, "state_i", "parity"]
    parts = [rows.loc[rows.model_id.eq(f"{mode.upper()}_v2"), [*merge, "opening_A", "opening_B"]].rename(
        columns={f"opening_{p.upper()}": f"arch_open_{mode}_{p}" for p in "ab"}) for mode in MODELS]
    result = parts[0].merge(parts[1], on=merge, validate="one_to_one")
    if len(result) * len(MODELS) != len(rows):
        raise ValueError("The two released opening ledgers disagree on prefix membership")
    return result


def _prefix_pulses(names):
    columns = [*KEY, "model_id", "shot_charge_A", "shot_charge_B", "event_move_A", "event_move_B"]
    rows = pd.read_parquet(checked_output(LEDGER / "ledger_records.parquet"), columns=columns,
                           filters=[("split", "in", list(names)), ("stroke_no", "<=", 3)])
    if rows.duplicated([*KEY, "model_id"]).any():
        raise ValueError("Duplicate released event costs")
    modes = []
    for mode in MODELS:
        names = {f"{source}_{p.upper()}": f"{feature}_{mode}_{p}"
                 for source, feature in (("shot_charge", "swing"), ("event_move", "move")) for p in "ab"}
        modes.append(rows.loc[rows.model_id.eq(f"{mode.upper()}_v2"), [*KEY, *names]].rename(columns=names))
    return modes[0].merge(modes[1], on=KEY, validate="one_to_one")


def read_budgets(percentile=50):
    data = pd.read_csv(checked_output(BUDGETS))
    chosen = data.loc[data.definition.eq("hybrid") & data.percentile.eq(percentile)].set_index("model_id")
    budgets = {mode: float(chosen.at[f"{mode.upper()}_v2", "budget_J_per_kg"]) for mode in MODELS}
    if not np.isfinite(list(budgets.values())).all() or min(budgets.values()) <= 0:
        raise ValueError("Invalid released positive training budget")
    return budgets


def observed_movement(start, end, dt):
    """Check two same-role floor endpoints and the interval before using their displacements."""
    start, end, dt = np.asarray(start, float), np.asarray(end, float), np.asarray(dt, float)
    good = np.isfinite(start).all(axis=(1,2)) & np.isfinite(end).all(axis=(1,2))
    for positions in (start, end):
        inside = (np.abs(positions[...,0]) <= 5.05) & (positions[...,1] >= -2.) & (positions[...,1] <= 7.05)
        good &= inside.all(axis=-1)
    distances = np.linalg.norm(end-start, axis=-1)
    good &= (dt >= .15) & (dt <= 3.) & (distances <= 8.*dt[:,None]).all(axis=-1)
    return good, distances


def make_openings(contacts, archive, pulses, *, budgets=None):
    """Use only the first three contact frames and observed prior costs. A is the server.

    Budget affordability is a diagnostic; only a hard rollout assigns boundary outcomes.
    """
    cols = [*KEY, "split", "time", "actor_a", "shot", "zone", *POSITION, "player_a", "player_b"]
    raw = contacts.loc[contacts.stroke_no.le(3), cols].merge(pulses, on=KEY, validate="one_to_one")
    previous_counts = raw.groupby(RALLY_KEY, sort=False).stroke_no.transform("size")
    raw = raw.loc[previous_counts.eq(3)].sort_values(KEY, kind="stable")
    by = raw.groupby(RALLY_KEY, sort=False)
    within = by.cumcount() + 1
    row_ok = (raw.stroke_no.eq(within) & raw.actor_a.notna() & raw.zone.between(1, 16)
              & np.isfinite(raw[["time", *POSITION]]).all(axis=1))
    row_ok &= (within.eq(1) & raw.shot.isin(SERVES)) | (within.gt(1) & raw.shot.isin(SHOT_NAMES)
               & by.time.diff().gt(0) & raw.actor_a.ne(by.actor_a.shift()).fillna(False))
    whole = row_ok.groupby([raw[name] for name in RALLY_KEY], sort=False).transform("all")
    raw = raw.loc[whole].copy()
    pulse_cols = [f"{kind}_{mode}_{p}" for kind in ("swing", "move") for mode in MODELS for p in "ab"]
    raw.loc[raw.stroke_no.eq(3), [c for c in pulse_cols if c.startswith("move_")]] = 0.
    if not np.isfinite(raw[pulse_cols]).all(axis=None) or (raw[pulse_cols] < 0).any(axis=None):
        raise ValueError("Invalid opening motion cost")

    first = raw.loc[raw.stroke_no.eq(1)].set_index(RALLY_KEY)
    third = raw.loc[raw.stroke_no.eq(3)].set_index(RALLY_KEY)
    result = third[["split", *POSITION, "player_a", "player_b"]].copy()
    result["source_a_is_server"] = first.actor_a.astype(bool)
    result["legacy_parity"] = (~third.actor_a.astype(bool)).astype(np.int8)
    result["actor_a"] = False  # fourth striker alternates from the third, which is the server
    raw_time = raw.pivot(index=RALLY_KEY, columns="stroke_no", values="time")
    result["elapsed"] = raw_time[3] - raw_time[1]
    abs_coords = {}
    previous_positions = None
    for stroke in (1, 2, 3):
        current = raw.loc[raw.stroke_no.eq(stroke)].set_index(RALLY_KEY).reindex(result.index)
        result[f"z{stroke}"] = current.zone.astype(int)
        result[f"opening_shot_{stroke}"] = current.shot
        result[f"opening_dt_{stroke}"] = raw_time[stroke] - raw_time[max(stroke-1, 1)]
        result[f"opening_time_{stroke}"] = raw_time[stroke] - raw_time[1]
        for p, other in (("a", "b"), ("b", "a")):
            for axis in ("x", "y"):
                coords = current[f"{p}_{axis}"].where(result.source_a_is_server, current[f"{other}_{axis}"])
                if stroke > 1:
                    result[f"opening_{p}_d{axis}_{stroke}"] = coords - abs_coords[(p, axis)]
                abs_coords[p, axis] = coords
                if stroke == 3:
                    result[f"{p}_{axis}"] = coords
            for mode in MODELS:
                charges = current[f"swing_{mode}_{p}"] + current[f"move_{mode}_{p}"]
                other_charges = current[f"swing_{mode}_{other}"] + current[f"move_{mode}_{other}"]
                result[f"opening_{mode}_{p}_{stroke}"] = charges.where(result.source_a_is_server, other_charges)
        current_positions = np.column_stack([abs_coords[p, axis] for p in "ab" for axis in "xy"]).reshape(-1,2,2)
        if previous_positions is not None:
            observed, _ = observed_movement(previous_positions, current_positions, result[f"opening_dt_{stroke}"])
            result[f"opening_motion_valid_{stroke}"] = observed
        previous_positions = current_positions

    result[["player_a", "player_b"]] = np.where(result.source_a_is_server.to_numpy()[:, None],
                                                result[["player_a", "player_b"]], result[["player_b", "player_a"]])
    result["state_i"] = (result.z1-1)*256 + (result.z2-1)*16 + result.z3 - 1
    result = result.reset_index().merge(archive.rename(columns={"state_i": "archive_state", "parity": "archive_parity"}),
                                        on=RALLY_KEY, validate="one_to_one")
    if not result.archive_state.eq(result.state_i).all() or not result.archive_parity.eq(result.legacy_parity).all():
        raise ValueError("Released 16-zone history or fourth-hitter parity disagrees with the first three contacts")
    for mode in MODELS:
        for p in "ab":
            result[f"open_{mode}_{p}"] = result[[f"opening_{mode}_{p}_{k}" for k in (1, 2, 3)]].sum(axis=1)
        columns = [f"arch_open_{mode}_{p}" for p in "ab"]
        if set(columns).issubset(result):
            ar = result[columns].to_numpy(float)
            result[columns] = np.where(result.source_a_is_server.to_numpy()[:, None], ar, ar[:, ::-1])
            causal = result[[f"open_{mode}_{p}" for p in "ab"]].to_numpy(float)
            if not np.isfinite(ar).all() or np.any(result[columns].to_numpy() + 1e-7 < causal):
                raise ValueError("Causal prefix charges exceed the released arrival charges")
            if budgets is not None:
                result[f"archive_affordable_{mode}"] = (result[columns] < budgets[mode]).all(axis=1)
        if budgets is not None:
            result[f"causal_affordable_{mode}"] = (result[[f"open_{mode}_{p}" for p in "ab"]] < budgets[mode]).all(axis=1)
    result["entry_id"] = result.rally_id
    result = result.drop(columns=["archive_state", "archive_parity"]).reset_index(drop=True)
    result.attrs["inputs"] = list(PROVENANCE)
    return result


def openings(split_names, *, percentile=50):
    names = _splits(split_names)
    return make_openings(load_contacts(names, through_stroke=3), _archived_openings(names), _prefix_pulses(names),
                         budgets=read_budgets(percentile))


def make_targets(contacts, entries=None, *, start_stroke=4):
    """One outcome row per intact rally, linked without exposing labels to prefix generation."""
    contacts = contacts.sort_values(KEY, kind="stable")
    group = contacts.groupby(RALLY_KEY, sort=False)
    is_last = group.stroke_no.transform("max").eq(contacts.stroke_no)
    valid_event = contacts.event.isin(["L0", "W1", "C2"]) & contacts.event.ne("C2").eq(is_last)
    valid = (valid_event & contacts.actual_win_a.notna() & contacts.actor_a.notna()
             & contacts.stroke_no.eq(group.cumcount()+1) & group.actual_win_a.transform("nunique").eq(1))
    intact = valid.groupby([contacts[k] for k in RALLY_KEY], sort=False).transform("all")
    starts = contacts.loc[contacts.stroke_no.eq(start_stroke) & intact, [*RALLY_KEY, "shot", "zone", "event"]]
    starts = starts.rename(columns={"shot": "first_shot", "zone": "first_zone", "event": "first_event"})
    starts["first_zone"] = starts.first_zone.where(starts.first_event.eq("C2"))
    edge_dt = group.time.shift(-1) - contacts.time
    positions = contacts[list(POSITION)].to_numpy(float).reshape(-1,2,2)
    following = group[list(POSITION)].shift(-1).to_numpy(float).reshape(-1,2,2)
    observed, distances = observed_movement(positions, following, edge_dt)
    supported = (contacts.event.eq("C2") & observed & contacts.actor_a.ne(group.actor_a.shift(-1)).fillna(False))
    a_hits = contacts.actor_a.fillna(False).to_numpy(bool)
    first_indices = starts.index
    for name, distance in (("actor", np.where(a_hits,distances[:,0],distances[:,1])),
                           ("receiver", np.where(a_hits,distances[:,1],distances[:,0]))):
        starts[f"{name}_distance"] = pd.Series(distance, index=contacts.index).where(supported).reindex(first_indices)
    starts["first_dt"] = edge_dt.where(supported).reindex(first_indices)
    starts["first_shot_index"] = starts.first_shot.map(dict(zip(SHOT_NAMES, range(len(SHOT_NAMES))))).astype("Int64")
    starts["first_zone_index"] = (starts.first_zone-1).where(starts.first_zone.between(1, 16)).astype("Int64")
    server = group.actor_a.first().rename("source_a_is_server")
    truth = group.agg(remaining=("stroke_no", "size"), source_winner=("actual_win_a", "last"))
    truth["remaining"] -= start_stroke - 1
    truth["actual_win_a"] = truth.source_winner.eq(server)
    result = starts.merge(truth[["remaining", "actual_win_a"]], on=RALLY_KEY, validate="one_to_one")
    result["entry_id"] = result.rally_id
    if entries is not None:
        result = result.loc[result.entry_id.isin(entries.entry_id)]
    return result.reset_index(drop=True)


def targets(split_names, entries=None, *, start_stroke=4):
    return make_targets(load_contacts(split_names, with_targets=True), entries, start_stroke=start_stroke)
