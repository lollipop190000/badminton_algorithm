"""Place the original ShuttleSet impact annotation on the common nine-region court."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
TOPIC = HERE.parents[2]
ROOT = TOPIC.parent
DATA = ROOT / "01_data_16zone"
sys.path.insert(0, str(DATA / "code/scripts"))
from build_processed_dataset import (  # noqa: E402
    HALF_COURT_LENGTH_M, SINGLES_HALF_WIDTH_M, apply_homography,
    canonical_to_meter, parse_homography_matrix, to_actor_coordinates,
)

KEY = ["match_id", "set_id", "rally_id", "stroke_no"]
DEFAULT = TOPIC / "results/shuttle_contact_inputs"


def contact_region(x, depth_from_baseline):
    """1..9 from front-left to back-right. 0 marks missing or out-of-half-court contacts."""
    x, y = np.asarray(x, dtype=float), np.asarray(depth_from_baseline, dtype=float)
    inside = (np.isfinite(x) & np.isfinite(y) & (abs(x) <= SINGLES_HALF_WIDTH_M)
              & (y >= 0) & (y <= HALF_COURT_LENGTH_M))
    col = np.searchsorted([-SINGLES_HALF_WIDTH_M / 3, SINGLES_HALF_WIDTH_M / 3], x, side="right")
    depth = np.searchsorted([HALF_COURT_LENGTH_M / 3, 2 * HALF_COURT_LENGTH_M / 3],
                            HALF_COURT_LENGTH_M - y, side="right")
    return np.where(inside, 1 + 3 * depth + col, 0).astype("uint8")


def record(path, label):
    return {"path": label, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size}


def prepare(raw_root, out):
    """Use the original pixel of the present strike. The current outgoing landing is never read."""
    manifest = DATA / "results/splits/match_split_manifest.csv"
    merged = DATA / "results/processed/merged_elite_QF_SF_F.csv"
    splits = pd.read_csv(manifest)
    selected = pd.read_csv(merged, usecols=[*KEY, "frame_num"])
    sources = [record(p, p.relative_to(ROOT).as_posix()) for p in (manifest, merged)]
    rows = []
    for dataset, games in splits.groupby("dataset"):
        base = Path(raw_root) / dataset / "set"
        map_path = base / "homography.csv"
        matrices = pd.read_csv(map_path).set_index("video").homography_matrix
        sources.append(record(map_path, f"{dataset}/set/{map_path.name}"))
        for match in games.itertuples():
            matrix = parse_homography_matrix(matrices[match.video])
            for set_id in sorted(selected.loc[selected.match_id.eq(match.match_id), "set_id"].unique()):
                path = base / match.video / f"set{set_id}.csv"
                raw = pd.read_csv(path, usecols=["rally", "ball_round", "frame_num", "hit_x", "hit_y",
                                                "player_location_x", "player_location_y"])
                sources.append(record(path, f"{dataset}/set/{match.video}/{path.name}"))
                hits = apply_homography(raw.hit_x, raw.hit_y, matrix)
                players = apply_homography(raw.player_location_x, raw.player_location_y, matrix)
                x, y = canonical_to_meter(*hits)
                _, actor_depth = canonical_to_meter(*players)
                rel_x, rel_y = to_actor_coordinates(x, y, actor_depth)
                region = contact_region(rel_x, rel_y)
                raw = raw.assign(match_id=match.match_id, set_id=set_id, stroke_no=raw.ball_round,
                                 rally_id=match.match_id + ":" + str(set_id) + ":" +
                                 raw.rally.astype("Int64").astype("string"), actor_zone=region)
                rows.append(raw[[*KEY, "frame_num", "actor_zone"]])
    # Join on frame as a second independent check on the original retained stroke.
    links = [*KEY, "frame_num"]
    all_raw = pd.concat(rows, ignore_index=True)
    eligible_keys = selected.loc[selected.match_id.isin(splits.match_id), links]
    # The unfiltered source also contains flagged rallies excluded by topic 01, including duplicate clocks.
    retained = pd.MultiIndex.from_frame(all_raw[links]).isin(pd.MultiIndex.from_frame(eligible_keys))
    all_raw = all_raw.loc[retained]
    matched = eligible_keys.merge(all_raw, on=links, how="left", validate="one_to_one")
    if matched.actor_zone.isna().any():
        raise ValueError("Retained Shuttle contact has no unique raw frame/actor-location annotation row")
    matched["actor_zone"] = matched.actor_zone.astype("uint8")
    matched = matched.sort_values(KEY).reset_index(drop=True)
    if len(splits) != 91 or len(matched) != len(eligible_keys):
        raise ValueError("Unexpected coverage of archived Shuttle cohort")
    out.mkdir(parents=True, exist_ok=False)
    matched.to_parquet(out / "shuttle_contact_zones.parquet", compression="zstd", index=False)
    pd.DataFrame(sources).to_csv(out / "source_hashes.csv", index=False)
    audit = matched.assign(inside=matched.actor_zone.gt(0)).groupby("match_id")["inside"].agg(["size", "sum"])
    audit.rename(columns={"size": "raw_rows", "sum": "in_half_court"}).to_csv(out / "coverage.csv")
    print(f"Linked {len(matched)} strokes in {len(splits)} matches, {int(audit['sum'].sum())} in half court.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw-root", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    args = cli.parse_args()
    prepare(args.raw_root, args.output)
