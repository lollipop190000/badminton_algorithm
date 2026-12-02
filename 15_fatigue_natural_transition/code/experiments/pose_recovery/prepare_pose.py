"""Extract observed two-player body landmarks and known contact times from the BFMD release.

The intermediate cache is used to reduce past movement windows. It contains no rally
outcomes. All coordinates are original detector coordinates in image pixels.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TOPIC = HERE.parents[2]
SOURCE_AUDIT = ROOT / "08_bfmd_kinematics/results/bfmd_zago/rally_integrity_audit.csv"
JOINTS = {
    "left_shoulder": 5, "right_shoulder": 6, "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16,
}
POSE_COLUMNS = [f"{name}_{field}" for name in JOINTS for field in ("x", "y", "confidence")]
FAR_NEAR_GAP_PX = 20.
RALLY_KEY = re.compile(r"rally_\d+_(\d+)_(\d+)\Z")


def source_record(path, relative):
    with path.open("rb") as stream:
        return {"path": relative, "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def json_source(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rally_windows(meta):
    """Only read the recorded rally interval and set number, independent of score."""
    windows = {}
    for game, body in meta["games"].items():
        set_id = int(game.removeprefix("game"))
        for rally, row in enumerate(body["rallies"]):
            span = int(row["start"]), int(row["end"])
            if span[0] > span[1] or span in windows:
                raise ValueError("Invalid or duplicated match-frame interval")
            windows[span] = (set_id, rally)
    return windows


def native_frame(frame, detections, width, height):
    """Native bbox bottom edges identify court side where both bodies are distinguishable."""
    if len(detections) != 2:
        return [], "body_count"
    boxes = np.asarray([det.get("bbox", []) for det in detections], dtype=float)
    poses = np.asarray([det.get("keypoints", []) for det in detections], dtype=float)
    if boxes.shape != (2, 4) or poses.shape != (2, 17, 3):
        raise ValueError("Unexpected native pose or bounding-box shape")
    if not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        return [], "bad_box"
    order = np.argsort(boxes[:, 3], kind="stable")
    gap = boxes[order[1], 3] - boxes[order[0], 3]
    if gap < FAR_NEAR_GAP_PX:
        return [], "ambiguous_side"
    out = []
    for side, i in zip(("top", "bottom"), order, strict=True):
        selected = poses[i, list(JOINTS.values()), :].copy()
        good = (np.isfinite(selected).all(axis=1) & (selected[:, :2] >= 0).all(axis=1)
                & (selected[:, :2] <= 1).all(axis=1) & (selected[:, 2] >= 0) & (selected[:, 2] <= 1))
        selected[~good] = np.nan
        selected[:, 0] *= width
        selected[:, 1] *= height
        out.append((frame, side, gap, boxes[i, 1], boxes[i, 3] - boxes[i, 1], *selected.ravel()))
    return out, "separated"


def contacts_for_match(match, path, rosters):
    columns = ["frame", "game", "rally", "side", "player", "shot_type"]
    h = pd.DataFrame(json_source(path)["hits"])[columns].copy()
    h = h.rename(columns={"game": "set_id", "rally": "rally_ord"}).sort_values("frame", kind="stable")
    if h["frame"].duplicated().any() or not h.side.isin(("top", "bottom")).all() or not h.player.isin(rosters).all():
        raise ValueError(f"Unresolved same-time contact, player or side in {match}")
    h["stroke_no"] = h.groupby(["set_id", "rally_ord"], sort=False).cumcount() + 1
    h["match_id"] = match
    h["rally_id"] = match + ":" + h.set_id.astype(str) + ":" + h.rally_ord.astype(str)
    return h.reset_index(drop=True)


def extract_match(match, annotations, stage):
    from ijson import kvitems
    files = {name: annotations / name / f"{match}.json" for name in ("metadata", "hit_inferred", "pose")}
    meta = json_source(files["metadata"])
    if isinstance(meta, list):
        (meta,) = meta
    rosters = (meta["player1_name"], meta["player2_name"])
    if len(set(rosters)) != 2:
        raise ValueError(f"Expected two singles players in {match}")
    windows = rally_windows(meta)
    contacts = contacts_for_match(match, files["hit_inferred"], rosters)
    chunks, coverage, seen = [], [], set()
    cols = ["frame", "side", "side_gap_px", "bbox_top", "bbox_height", *POSE_COLUMNS]
    with files["pose"].open("rb") as stream:
        for key, data in kvitems(stream, "videos", use_float=True):
            found = RALLY_KEY.fullmatch(key)
            if found is None:
                raise ValueError(f"Unrecognized source rally key: {key}")
            span = tuple(map(int, found.groups()))
            # Several source pose files contain windows independent of the official match brackets.
            # Unmatched windows are counted and cannot contribute a contact observation.
            if span not in windows:
                coverage.append({"match_id": match, "set_id": None, "rally_ord": None,
                                 "start": span[0], "end": span[1], "unmatched_window": 1})
                continue
            if span in seen:
                raise ValueError("Duplicated native pose window")
            seen.add(span)
            set_id, rally = windows[span]
            if (data["width"], data["height"], data["fps"]) != (1280, 720, 30):
                raise ValueError(f"Unexpected BFMD frame convention in {match}")
            rows, flags = [], Counter()
            for frame_key, detections in data["frames"].items():
                frame = int(frame_key)
                if not span[0] <= frame <= span[1]:
                    flags["out_of_window"] += 1
                    continue
                current, flag = native_frame(frame, detections, data["width"], data["height"])
                rows.extend(current)
                flags[flag] += 1
            if rows:
                frames = pd.DataFrame.from_records(rows, columns=cols)
                frames["set_id"], frames["rally_ord"] = set_id, rally
                chunks.append(frames)
            coverage.append({"match_id": match, "set_id": set_id, "rally_ord": rally,
                             "start": span[0], "end": span[1], **flags})
    for (start, end), (set_id, rally) in windows.items():
        if (start, end) not in seen:
            coverage.append({"match_id": match, "set_id": set_id, "rally_ord": rally,
                             "start": start, "end": end, "missing_pose_window": 1})
    if not chunks:
        raise ValueError(f"No matched pose frames in {match}")
    frames = pd.concat(chunks, ignore_index=True)
    if frames.duplicated(["set_id", "rally_ord", "frame", "side"]).any():
        raise ValueError("Duplicated pose key")
    frames = frames.sort_values(["set_id", "rally_ord", "frame", "side"], kind="stable")
    frames.to_parquet(stage / f"{match}.parquet", index=False, compression="zstd")
    inputs = [source_record(source, source.relative_to(annotations).as_posix()) for source in files.values()]
    return contacts, coverage, inputs


def extract(annotations, output):
    annotations, output = annotations.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new temporary pose cache: {output}")
    names = sorted(pd.read_csv(SOURCE_AUDIT, usecols=["match_name"]).match_name.unique())
    if len(names) != 12:
        raise ValueError("The archived BFMD singles cohort changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        contacts, coverage = [], []
        inputs = [source_record(SOURCE_AUDIT, SOURCE_AUDIT.relative_to(ROOT).as_posix())]
        for match in names:
            hits, audit, records = extract_match(match, annotations, stage)
            contacts.append(hits)
            coverage.extend(audit)
            inputs.extend(records)
        pd.concat(contacts, ignore_index=True).to_parquet(stage / "contacts.parquet", index=False, compression="zstd")
        pd.DataFrame(coverage).to_csv(stage / "coverage.csv", index=False)
        provenance = {
            "data": "https://github.com/Ning-D/BFMD", "inputs": inputs,
            "extractor": source_record(Path(__file__), Path(__file__).resolve().relative_to(ROOT).as_posix()),
            "outputs": [source_record(p, p.name) for p in sorted(stage.iterdir())],
            "side_measure": "Native bbox bottoms separated by at least 20 px on the same frame",
            "units": "x,y in 1280 x 720 pixels. Confidence is detector output. No pose interpolation.",
        }
        (stage / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--annotations", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    extract(args.annotations, args.output)
