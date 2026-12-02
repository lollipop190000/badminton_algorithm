"""Full-match contact history for the fatigue-reserve comparison."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "portable_end"))
from movement_end.data import ARCHIVE, BFMD_INPUT, KEY, MANIFEST, SHUTTLE, load_bfmd, load_shuttle  # noqa: E402
from external_bdb import FAMILIES, load_badmintondb  # noqa: E402

TOPIC = ARCHIVE.parents[2]
DEFAULT = TOPIC / "results/fatigue_reserve_inputs"
BDB_FILE = "badmintondb_history.parquet"
BFMD_FILE = "bfmd_history.parquet"
BDB_INVENTORY = HERE.parent / "portable_end" / "badmintondb_inventory.json"
POSITION_COLUMNS = ("a_x", "a_y", "b_x", "b_y")
PREDICTOR_COLUMNS = (
    *KEY, "time", "actor_a", "shot", "player_a", "player_b", "rally_ord", "history_valid", "rally_link",
)
TRAINING_COLUMNS = (*PREDICTOR_COLUMNS, *POSITION_COLUMNS)
MAX_BETWEEN_SECONDS = 60.
PLAYERS = {"T1P1": "Anthony Sinisuka Ginting", "T2P1": "Kento Momota"}
BFMD_SHOTS = {
    "clear": "high_clear", "lift": "under_clear", "net_shot": "hairpin", "block": "defensive_shot",
    "drop": "drop", "drive": "drive", "smash": "smash", "push": "push", "net_kill": "push",
    "serve": "short_service", "flick_serve": "long_service",
}


def _name(text):
    return str(text).strip().casefold()


def _fixed_rosters(strokes):
    frame = strokes.copy()
    first, second = frame.player_a.map(_name), frame.player_b.map(_name)
    display = {}
    for name in pd.concat([frame.player_a, frame.player_b]).dropna().unique():
        display.setdefault(_name(name), name)
    ascending = first.le(second)
    pair = pd.DataFrame({"first": first.where(ascending, second), "second": second.where(ascending, first),
                         "match": frame.match_id}, index=frame.index)
    if frame[["player_a", "player_b"]].isna().any(axis=None) or pair.first.eq(pair.second).any():
        raise ValueError("Named-player history requires two identified physical athletes")
    if (pair.groupby("match")[["first", "second"]].nunique() != 1).any(axis=None):
        raise ValueError("Registered player roster changes within a match")
    swapped = first.ne(pair["first"]).to_numpy()
    actor = pd.array(frame.actor_a, dtype="boolean")
    actor[swapped] = ~actor[swapped]
    frame["actor_a"] = actor
    frame["player_a"], frame["player_b"] = pair["first"].map(display), pair["second"].map(display)
    if set(POSITION_COLUMNS).issubset(frame.columns):
        coords = frame[list(POSITION_COLUMNS)].to_numpy(dtype=float, na_value=np.nan)
        coords = np.where(swapped[:, None], coords[:, [2, 3, 0, 1]], coords)
        frame[list(POSITION_COLUMNS)] = coords
    return frame


def prepare_history(strokes):
    """Normalize fixed names and certify only positive, adjacent same-set gaps."""
    frame = _fixed_rosters(strokes).sort_values(["match_id", "set_id", "rally_ord", "stroke_no"], kind="stable")
    frame = frame.reset_index(drop=True)
    if frame.duplicated(KEY).any():
        raise ValueError("Source contacts must have unique chronological keys")
    key = frame[KEY[:-1]]
    same_rally = key.eq(key.shift()).all(axis=1)
    same_set = key[KEY[:2]].eq(key[KEY[:2]].shift()).all(axis=1)
    dt = frame.time.diff()
    typed = frame.shot.notna() & frame.actor_a.notna() & np.isfinite(frame.time)
    valid = frame.history_valid.fillna(False).astype(bool) & typed
    switched = frame.actor_a.ne(frame.actor_a.shift()).fillna(False)
    in_order = same_rally & frame.stroke_no.diff().eq(1) & dt.gt(0) & switched
    segment_intact = valid & (frame.stroke_no.eq(1) | (in_order & valid.shift(fill_value=False)))
    prior_complete = segment_intact.groupby([frame[name] for name in KEY[:-1]], sort=False).cummin()
    clocked = dt.gt(0) & dt.le(MAX_BETWEEN_SECONDS)
    consecutive = same_set & ~same_rally & frame.rally_ord.diff().eq(1) & frame.stroke_no.eq(1)
    previous_observed = frame.prior_interval_observed.fillna(False).astype(bool).shift(fill_value=False)
    frame["rally_link"] = (consecutive & clocked & valid & previous_observed
                           & prior_complete.shift(fill_value=False)).astype(bool)
    frame["history_valid"] = valid.astype(bool)
    return frame


def _shuttle_history(split_names):
    manifest = pd.read_csv(MANIFEST, usecols=["match_id", "split"])
    manifest = manifest.loc[manifest.split.isin(split_names)]
    columns = [*KEY, "rally_local", "frame_num", "player_A", "player_B", "hitter", "shot_type_standardized",
               "player_x", "player_y", "opponent_x", "opponent_y"]
    chunks = pd.read_csv(SHUTTLE, usecols=columns, chunksize=20000)
    native = pd.concat([part.loc[part.match_id.isin(manifest.match_id)] for part in chunks], ignore_index=True)
    clocks = pd.read_csv(ARCHIVE / "clock_audit.csv", usecols=["match_id", "fps", "clock_valid"])
    native = native.merge(clocks, on="match_id", validate="many_to_one").merge(
        manifest, on="match_id", validate="many_to_one")
    native["actor_a"] = native.hitter.eq("A").astype("boolean").where(native.hitter.isin(["A", "B"]))
    native["history_valid"] = native.clock_valid.fillna(False)
    native["prior_interval_observed"] = native.history_valid
    native["time"] = native.frame_num / native.fps.where(native.clock_valid)
    native["a_x"], native["a_y"] = native.player_x, native.player_y
    native["b_x"], native["b_y"] = -native.opponent_x, 13.4 - native.opponent_y
    native = native.rename(columns={"rally_local": "rally_ord", "player_A": "player_a", "player_B": "player_b",
                                    "shot_type_standardized": "shot"})
    return prepare_history(native[[*KEY, "time", "actor_a", "shot", "player_a", "player_b", "rally_ord",
                                   "history_valid", "prior_interval_observed", *POSITION_COLUMNS, "split"]])


def load_shuttle_reserve(split_names=("train", "validation")):
    if not split_names or set(split_names) - {"train", "validation", "test"}:
        raise ValueError("Specify train, validation or test")
    history = _shuttle_history(split_names)
    labeled = load_shuttle(tuple(split_names))
    keep = [*KEY, "event", "source_class_known", "eligible", "f0_L", "f0_W", "f0_C", "f2_L", "f2_W", "f2_C"]
    frame = history.merge(labeled[keep], on=KEY, how="left", validate="one_to_one")
    frame["score_eligible"] = frame.source_class_known.fillna(False).astype(bool)
    frame["eligible"] = frame.eligible.fillna(False).astype(bool)
    frame.attrs["inputs"] = labeled.attrs["inputs"]
    return frame


def _bdb_rally_contacts(raw, match):
    rows = []
    point_ids = sorted((int(key.removeprefix("Point")), key) for key in raw)
    if [index for index, _ in point_ids] != list(range(1, len(raw) + 1)):
        raise ValueError(f"Nonconsecutive source point numbering: {match}")
    for ordinal, key in point_ids:
        record = raw[key]
        point = record["PointInfo"]
        hits = point["Rally"]
        if (len(hits) >= 2 and hits[0].get("StrokeType") == "Serve"
                and hits[0]["StrokeEnd"] is None and hits[0]["StrokeBegin"] is None
                and hits[1].get("StrokeType") == "Flick-Serve"):
            hits = hits[1:]
        video = record["VideoInfo"]
        observable = video["Visibility"] == "Visible" and video["Error"] is None
        set_id = 1 + sum(point[p]["Score"] for p in PLAYERS)
        for n, shot in enumerate(hits, 1):
            hitter = shot.get("Player")
            label = FAMILIES.get(shot.get("StrokeType", "").removesuffix("-Bh"))
            rows.append({
                "match_id": match, "set_id": set_id, "rally_id": f"{match}:{ordinal}", "stroke_no": n,
                "time": shot.get("StrokeEnd"), "actor_a": (hitter == "T1P1") if hitter in PLAYERS else None,
                "shot": label, "player_a": PLAYERS["T1P1"], "player_b": PLAYERS["T2P1"],
                "rally_ord": ordinal, "history_valid": observable, "prior_interval_observed": observable,
                "split": "external",
            })
    return rows


def _bfmd_rally_contacts(metadata, manual_frames, inferred_hits, match):
    players = (metadata["player1_name"], metadata["player2_name"])
    manual_frames = np.array(sorted(manual_frames), dtype=int)
    indexed_hits = defaultdict(list)
    for hit in inferred_hits:
        indexed_hits[hit["game"], hit["rally"]].append(hit)
    rows = []
    for game, record in metadata["games"].items():
        set_id = int(game.removeprefix("game"))
        for ordinal, interval in enumerate(record["rallies"]):
            start, end = interval["start"], interval["end"]
            first, last = np.searchsorted(manual_frames, start), np.searchsorted(manual_frames, end, side="right")
            official_frames = set(manual_frames[first:last])
            hits = defaultdict(list)
            for hit in indexed_hits[set_id, ordinal]:
                hits[hit["frame"]].append(hit)
            complete = (official_frames == set(hits) and len(official_frames) == last - first
                        and all(len(part) == 1 for part in hits.values()))
            for stroke, frame in enumerate(sorted(official_frames | set(hits)), 1):
                part = hits.get(frame, [])
                label = part[0] if len(part) == 1 else {}
                player = label.get("player")
                shot = BFMD_SHOTS.get(label.get("shot_type"))
                rows.append({
                    "match_id": match, "set_id": set_id, "rally_id": f"{match}:{set_id}:{ordinal}",
                    "stroke_no": stroke, "time": frame / 30., "shot": shot,
                    "actor_a": (player == players[0]) if player in players else None,
                    "player_a": players[0], "player_b": players[1], "rally_ord": ordinal,
                    "history_valid": frame in official_frames and len(part) == 1,
                    "prior_interval_observed": complete, "split": "external",
                })
    return rows


def _write_history(frame, sources, output, filename):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reserve-history-", dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        frame[[*PREDICTOR_COLUMNS, "split"]].to_parquet(stage / filename, index=False, compression="zstd")
        pd.DataFrame(sources).to_csv(stage / "source_hashes.csv", index=False)
        audit = frame.groupby("match_id").agg(contacts=("stroke_no", "size"), rallies=("rally_id", "nunique"),
                                               typed_history_contacts=("history_valid", "sum"),
                                               verified_rally_links=("rally_link", "sum"))
        audit.to_csv(stage / "history_coverage.csv")
        stage.rename(output)


def prepare_bfmd(annotations, output=DEFAULT / "bfmd"):
    """Keep short BFMD points and check annotation clocks and identities without labels."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose an unused full-history data directory: {output}")
    source_path = BFMD_INPUT.parent / "source_hashes.csv"
    trusted = pd.read_csv(source_path).set_index("source")
    names = sorted(Path(path).stem for path in trusted.index if path.startswith("metadata/"))
    rows, sources = [], []
    for match in names:
        parsed = {}
        for kind in ("metadata", "shot_type", "hit_inferred"):
            name = f"{kind}/{match}.json"
            raw = (Path(annotations) / name).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if len(raw) != trusted.at[name, "bytes"] or digest != trusted.at[name, "sha256"]:
                raise ValueError(f"Unverified BFMD annotation: {name}")
            parsed[kind] = json.loads(raw.decode("utf-8-sig"))
            sources.append({"path": name, "bytes": len(raw), "sha256": digest})
        metadata = parsed["metadata"]
        if isinstance(metadata, list):
            metadata, = metadata
        source = parsed["shot_type"]["annotations"][0]["result"]
        marks = [q["start"] for annotation in source if "hit" in annotation["value"].get("timelinelabels", [])
                 for q in annotation["value"].get("ranges", [])]
        rows.extend(_bfmd_rally_contacts(metadata, marks, parsed["hit_inferred"]["hits"], match))
    frame = prepare_history(pd.DataFrame(rows))
    _write_history(frame, sources, output, BFMD_FILE)
    return frame


def prepare_badmintondb(raw_dir, output=DEFAULT):
    """Build a source-verified predictor table without reading or reconstructing outcomes."""
    raw_dir, output = Path(raw_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose an unused full-history data directory: {output}")
    inventory = json.loads(BDB_INVENTORY.read_bytes())
    rows, sources = [], []
    for record in inventory:
        src = raw_dir / Path(record["path"]).name
        data = src.read_bytes()
        git_id = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if git_id != record["sha"] or len(data) != record["size"]:
            raise ValueError(f"Unverified BadmintonDB annotation: {src}")
        match = src.stem.split("-MS-")[0]
        rows.extend(_bdb_rally_contacts(json.loads(data.decode("utf-8-sig")), match))
        sources.append({"path": record["path"], "git_blob": git_id, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
    frame = prepare_history(pd.DataFrame(rows))
    if frame.match_id.nunique() != 9:
        raise ValueError("The pinned BadmintonDB history must contain nine matches")
    _write_history(frame, sources, output, BDB_FILE)
    return frame


def _join_outcomes(frame, scores):
    common = frame[KEY].merge(scores[KEY], on=KEY, validate="one_to_one")
    if len(common) != len(scores):
        raise ValueError("An archived score row is missing from full contact history")
    frame = frame.merge(scores[[*KEY, "event", "eligible"]], on=KEY, how="left", validate="one_to_one")
    frame["score_eligible"] = frame.eligible.fillna(False).astype(bool)
    return frame


def load_bfmd_reserve(path=None, *, with_outcomes=True, score_path=None):
    path = DEFAULT / "bfmd" / BFMD_FILE if path is None else Path(path)
    frame = pd.read_parquet(path)
    if frame.duplicated(KEY).any() or frame.match_id.nunique() != 12:
        raise ValueError("Invalid full-history BFMD table")
    inputs = [path, path.parent / "source_hashes.csv", path.parent / "history_coverage.csv"]
    if with_outcomes:
        scores = load_bfmd(score_path)
        frame = _join_outcomes(frame, scores)
        inputs.extend(scores.attrs["inputs"])
    frame.attrs["inputs"] = inputs
    return frame


def load_badmintondb_reserve(path=None, *, with_outcomes=False, score_path=None):
    path = DEFAULT / BDB_FILE if path is None else Path(path)
    frame = pd.read_parquet(path)
    if frame.duplicated(KEY).any() or frame.match_id.nunique() != 9:
        raise ValueError("Invalid full-history BadmintonDB table")
    inputs = [path, path.parent / "source_hashes.csv", path.parent / "history_coverage.csv"]
    if with_outcomes:
        scores = load_badmintondb(score_path)
        frame = _join_outcomes(frame, scores)
        inputs.extend(scores.attrs["inputs"])
    frame.attrs["inputs"] = inputs
    return frame


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-badmintondb", type=Path)
    source.add_argument("--bfmd-annotations", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.raw_badmintondb:
        data = prepare_badmintondb(args.raw_badmintondb, args.output or DEFAULT)
    else:
        data = prepare_bfmd(args.bfmd_annotations, args.output or DEFAULT / "bfmd")
    print(f"Prepared {len(data)} outcome-free history rows from {data.match_id.nunique()} matches.")
