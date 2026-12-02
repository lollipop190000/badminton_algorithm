"""Reconstruct contact times and verify point labels independently of predictors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from download_badmintondb import REVISION


TOPIC = Path(__file__).resolve().parents[3]
ROOT = TOPIC.parent
DEFAULT_INPUT = TOPIC / "results/portable_end_inputs/badmintondb_contacts.parquet"
PLAYERS = ("T1P1", "T2P1")
FAMILIES = {
    "Serve": "serve", "Flick-Serve": "serve", "Block": "defensive_shot", "Clear": "high_clear",
    "Drive": "drive", "Dropshot": "drop", "Net-Kill": "push", "Net-Lift": "under_clear",
    "Net-Shot": "hairpin", "Smash": "smash",
}


def score_winner(point, following):
    """Point/Score are pre-rally points and games; next server corroborates the increment."""
    if following is None:
        return None
    for field in ("Score", "Point"):
        diff = tuple(following[p][field] - point[p][field] for p in PLAYERS)
        if diff == (0, 0):
            continue
        winner = {(1, 0): PLAYERS[0], (0, 1): PLAYERS[1]}.get(diff)
        if winner is not None and following[winner]["Status"] == "server":
            return winner
        return None
    return None


def verify_disjoint():
    manifest = ROOT / "01_data_16zone/results/splits/match_split_manifest.csv"
    matches = pd.read_csv(manifest)
    # Both athletes are known in ShuttleSet, but no match between them is present.
    pair = (matches.player_A + " " + matches.player_B).str.lower()
    if (pair.str.contains("momota") & pair.str.contains("ginting")).any():
        raise ValueError("Athlete pair overlaps the Shuttle analysis cohort")
    past = ROOT / "08_bfmd_kinematics/results/bfmd_zago/match_split_manifest.csv"
    if not pd.read_csv(past).match_name.str.contains("2025").all():
        raise ValueError("Unexpected BFMD match years")
    return manifest, past


def prepare(raw_dir, out):
    checked = verify_disjoint()
    inventory = json.loads(Path(__file__).with_name("badmintondb_inventory.json").read_text(encoding="utf-8"))
    rows, audit, sources = [], [], []
    for record in inventory:
        source = raw_dir / Path(record["path"]).name
        blob = source.read_bytes()
        git_id = hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
        if git_id != record["sha"] or len(blob) != record["size"]:
            raise ValueError(f"Unverified annotation: {source.name}")
        sources.append({"path": record["path"], "revision": REVISION,
                        "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()})
        match = source.stem.split("-MS-")[0]
        games = json.loads(blob.decode("utf-8-sig"))
        point_ids = sorted((int(k.removeprefix("Point")), k) for k in games)
        if [i for i, _ in point_ids] != list(range(1, len(games) + 1)):
            raise ValueError(f"Non-consecutive point numbering in {source.name}")
        for i, key in point_ids:
            item = games[key]
            point = item["PointInfo"]
            following = games.get(f"Point{i + 1}", {}).get("PointInfo")
            winner = score_winner(point, following)
            strokes = point["Rally"]
            original_n = len(strokes)
            # The release can prepend an untimed default Serve before a timed Flick-Serve.
            if (len(strokes) >= 2 and strokes[0].get("StrokeType") == "Serve"
                    and strokes[0]["StrokeEnd"] is None and strokes[0]["StrokeBegin"] is None
                    and strokes[1].get("StrokeType") == "Flick-Serve"):
                strokes = strokes[1:]
            times = np.array([s["StrokeEnd"] for s in strokes], dtype=float)
            who = [s["Player"] for s in strokes]
            types = [s.get("StrokeType", "").removesuffix("-Bh") for s in strokes]
            status = "retained"
            if item["VideoInfo"]["Visibility"] != "Visible" or item["VideoInfo"]["Error"] is not None:
                status = "incomplete_video"
            elif winner is None:
                status = "no_corroborated_score_increment"
            elif not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
                status = "invalid_contact_clock"
            elif not set(who).issubset(PLAYERS) or any(a == b for a, b in zip(who, who[1:])):
                status = "player_sequence"
            elif types[0] not in ("Serve", "Flick-Serve") or who[0] != next(
                    (p for p in PLAYERS if point[p]["Status"] == "server"), None):
                status = "server_mismatch"
            elif any(t not in FAMILIES for t in types[:-1]) or types[-1] not in {*FAMILIES, "FAULT"}:
                status = "unrecognized_stroke"
            set_id = 1 + sum(point[p]["Score"] for p in PLAYERS)
            audit.append((match, set_id, i, original_n, len(times), status, types.count("FAULT")))
            if status != "retained":
                continue
            for n, (player, t, shot) in enumerate(zip(who, times, types), start=1):
                terminal = n == len(times)
                event = ("W1" if player == winner else "L0") if terminal else "C2"
                shot_family = FAMILIES.get(shot)
                # Outcome-coded FAULT is an actual contact but has no observed shot family.
                rows.append((match, set_id, f"{match}:{i}", n, float(t), player == PLAYERS[0],
                             shot_family, event, n >= 4 and shot_family is not None, "external"))
    frame = pd.DataFrame(rows, columns=["match_id", "set_id", "rally_id", "stroke_no", "time", "actor_a",
                                       "shot", "event", "eligible", "split"])
    if frame.match_id.nunique() != 9:
        raise ValueError("Missing a registered BadmintonDB match")
    out.mkdir(parents=True, exist_ok=False)
    frame.to_parquet(out / DEFAULT_INPUT.name, compression="zstd", index=False)
    pd.DataFrame(audit, columns=["match_id", "set_id", "point", "raw_rows", "timed_rows", "status",
                                "untyped_fault_contacts"]).to_csv(out / "rally_audit.csv", index=False)
    for path in checked:
        sources.append({"path": str(path.relative_to(ROOT).as_posix()), "revision": "Shuttle/BFMD comparison",
                        "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    pd.DataFrame(sources).to_csv(out / "source_hashes.csv", index=False)
    print(f"Prepared {len(frame)} contact rows across {frame.match_id.nunique()} matches.")


def load_badmintondb(path=None):
    path = DEFAULT_INPUT if path is None else Path(path)
    frame = pd.read_parquet(path)
    if frame.duplicated(["match_id", "set_id", "rally_id", "stroke_no"]).any() or frame.match_id.nunique() != 9:
        raise ValueError("BadmintonDB contacts are incomplete or duplicated")
    frame.attrs["inputs"] = [path, path.parent / "source_hashes.csv", path.parent / "rally_audit.csv"]
    return frame


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=DEFAULT_INPUT.parent)
    args = cli.parse_args()
    prepare(args.source, args.output)
