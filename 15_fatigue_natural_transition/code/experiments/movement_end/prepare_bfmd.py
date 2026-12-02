"""Convert audited BFMD contacts to the same own-half coordinate convention as ShuttleSet."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import BFMD_INPUT, ROOT


SHOT = {"clear": "high_clear", "lift": "under_clear", "net_shot": "hairpin", "block": "defensive_shot",
        "drop": "drop", "drive": "drive", "smash": "smash", "push": "push", "net_kill": "push",
        "serve": "short_service", "flick_serve": "long_service"}
INTEGRITY = ROOT / "08_bfmd_kinematics/results/bfmd_zago/rally_integrity_audit.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def score_increment(previous, record):
    score = record.get("score_after_rally", {})
    current = tuple(score.get(k) for k in ("player1", "player2"))
    if not all(type(x) is int for x in current):
        return None, None
    change = tuple(x - y for x, y in zip(current, previous)) if previous is not None else None
    winner = {(1, 0): "player1", (0, 1): "player2"}.get(change)
    if record.get("winner") not in (None, winner):
        winner = None
    return current, winner


def own_half(xy, top):
    # World coordinates start at a doubles sideline and the far baseline.
    return np.where(top, 3.05 - xy[:, 0], xy[:, 0] - 3.05), np.where(top, xy[:, 1], 13.4 - xy[:, 1])


def extract(annotations, trajectories, out):
    out.mkdir(exist_ok=False, parents=True)
    integrity = pd.read_csv(INTEGRITY)
    good = set(integrity.loc[integrity.eligible, ["match_name", "game", "rally"]].itertuples(index=False, name=None))
    names = sorted(integrity.match_name.unique())
    sources = {"topic08/rally_integrity_audit.csv": INTEGRITY}
    contacts, audit = [], []
    for name in names:
        paths = {k: annotations / k / (name + ".json") for k in ["metadata", "shot_type", "hit_inferred"]}
        track_path = trajectories / (name + ".parquet")
        paths["trajectories"] = track_path
        sources.update({f"{k}/{p.name}": p for k, p in paths.items()})
        meta = read_json(paths["metadata"])
        if isinstance(meta, list):
            (meta,) = meta
        players = [meta["player1_name"], meta["player2_name"]]
        shots = read_json(paths["shot_type"])["annotations"][0]["result"]
        marks = np.array(sorted(q["start"] for s in shots if "hit" in s["value"].get("timelinelabels", [])
                                for q in s["value"].get("ranges", [])), dtype=int)
        hits = pd.DataFrame(read_json(paths["hit_inferred"])["hits"]).sort_values("frame")
        tracks = pd.read_parquet(track_path, columns=["frame", "player_name", "position_qc_valid",
                                                     "pipeline_position_interpolated", "x_m", "y_m"])
        tracks = tracks.loc[tracks.position_qc_valid & ~tracks.pipeline_position_interpolated]
        tracks = tracks.drop_duplicates(["frame", "player_name"], keep=False).set_index(["frame", "player_name"])
        for game_name, game in meta["games"].items():
            game_no = int(game_name.removeprefix("game"))
            by_rally = dict(tuple(hits.loc[hits.game.eq(game_no)].groupby("rally")))
            scores = {(s["rally_start"], s["rally_end"]): s for s in game["score_events"]}
            if len(scores) != len(game["score_events"]):
                raise ValueError(f"Duplicate score interval in {name} {game_name}")
            previous = (0, 0)
            for rally, interval in enumerate(game["rallies"]):
                start, end = interval["start"], interval["end"]
                part = by_rally.get(rally, hits.iloc[:0]).reset_index(drop=True)
                manual = marks[np.searchsorted(marks, start):np.searchsorted(marks, end, side="right")]
                previous, winner = score_increment(previous, scores.get((start, end), {}))
                next_rally = by_rally.get(rally + 1)
                next_server = None
                if next_rally is not None and next_rally.shot_type.iloc[0] in ("serve", "flick_serve"):
                    next_server = next_rally.player.iloc[0]
                winner_name = players[int(winner[-1]) - 1] if winner else None
                status = "retained"
                if len(part) < 4:
                    status = "under_four_contacts"
                elif (name, game_no, rally) not in good:
                    status = "failed_contact_integrity"
                elif not np.array_equal(part.frame, manual):
                    status = "manual_contact_mismatch"
                elif winner_name is None or not part.player.isin(players).all():
                    status = "unconfirmed_score_or_identity"
                elif next_server is not None and next_server != winner_name:
                    status = "winner_server_disagreement"
                audit.append((name, game_no, rally, len(part), len(manual), status))
                if status != "retained":
                    continue
                part["match_id"], part["set_id"], part["rally_id"] = name, game_no, f"{name}:{game_no}:{rally}"
                part["stroke_no"] = np.arange(1, len(part) + 1)
                part["time"], part["actor_a"] = part.frame / 30., part.player.eq(players[0])
                part["shot"], part["event"], part["split"] = part.shot_type.map(SHOT), 2, "external"
                part.loc[len(part) - 1, "event"] = int(part.player.iloc[-1] == winner_name)
                a_top = part.actor_a.eq(part.side.eq("top")).to_numpy()
                if not np.all(a_top == a_top[0]):
                    raise ValueError(f"Inconsistent side in {name} {game_no} {rally}")
                for player, label, top in [(players[0], "a", a_top), (players[1], "b", ~a_top)]:
                    idx = pd.MultiIndex.from_arrays([part.frame, [player] * len(part)])
                    xy = tracks.reindex(idx)[["x_m", "y_m"]].to_numpy()
                    part[label + "_x"], part[label + "_y"] = own_half(xy, top)
                part["eligible"] = part.stroke_no.ge(4) & part.shot.isin(set(SHOT.values()) - {"short_service", "long_service"})
                contacts.append(part[["match_id", "set_id", "rally_id", "stroke_no", "time", "actor_a", "shot",
                                      "a_x", "a_y", "b_x", "b_y", "event", "eligible", "split"]])
    frame = pd.concat(contacts, ignore_index=True)
    frame.to_parquet(out / "bfmd_contacts.parquet", index=False, compression="zstd")
    pd.DataFrame(audit, columns=["match_id", "set_id", "rally", "inferred_hits", "manual_hits", "status"]).to_csv(
        out / "rally_audit.csv", index=False)
    with (out / "source_hashes.csv").open("w", encoding="utf-8", newline="") as stream:
        records = []
        for label, source in sorted(sources.items()):
            with source.open("rb") as f:
                records.append((label, source.stat().st_size, hashlib.file_digest(f, "sha256").hexdigest()))
        pd.DataFrame(records, columns=["source", "bytes", "sha256"]).to_csv(stream, index=False)
    print(f"Prepared {len(frame)} contacts from {frame.match_id.nunique()} matches.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--annotations", required=True, type=Path)
    cli.add_argument("--trajectories", required=True, type=Path)
    cli.add_argument("--output", type=Path, default=BFMD_INPUT.parent)
    args = cli.parse_args()
    extract(args.annotations, args.trajectories, args.output)
