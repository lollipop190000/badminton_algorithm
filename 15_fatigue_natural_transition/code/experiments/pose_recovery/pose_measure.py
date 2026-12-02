"""Measure completed, view-projected leg recovery after a recorded contact.

A response attached to an earlier hit is released only after frame f+18. Forecast
code must apply that maturity bound against the next prediction cutoff.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from prepare_pose import JOINTS, POSE_COLUMNS, ROOT, json_source, source_record
from pose_ground import CourtCalibration, preceding_segment

INDEX = {name: i for i, name in enumerate(JOINTS)}
OFFSETS = np.arange(-10, 19)


def leg_ratios(points, leg):
    indices = [INDEX[f"{leg}_{part}"] for part in ("shoulder", "hip", "knee", "ankle")]
    chosen = points[:, indices, :]
    good = np.isfinite(chosen).all(axis=(1, 2)) & (chosen[:, :, 2].min(axis=1) >= .50)
    coords = chosen[:, :, :2]
    torso, thigh, shin = np.linalg.norm(coords[:, 1:] - coords[:, :-1], axis=2).T
    good &= (torso >= 8.) & (thigh >= .25 * torso) & (shin >= .25 * torso)
    good &= np.maximum(thigh, shin) <= 2.5 * np.minimum(thigh, shin)
    ratio = np.full(len(points), np.nan)
    np.divide(np.linalg.norm(coords[:, 1] - coords[:, 3], axis=1), thigh + shin, out=ratio, where=good)
    return ratio


def leading_leg(points, height):
    start, end = 3, 9  # offsets -7, -1 in a -10..+18 window
    feet = points[[start, end]][:, [INDEX["left_ankle"], INDEX["right_ankle"]]]
    if not np.isfinite(feet).all() or not (feet[:, :, 2] >= .5).all() or not (height[[start, end]] >= 30).all():
        return None, "unobserved_leading_feet"
    feet_xy = feet[:, :, :2]
    approach = feet_xy[1].mean(axis=0) - feet_xy[0].mean(axis=0)
    motion = np.linalg.norm(approach)
    if motion < .06 * height[end]:
        return None, "small_approach"
    lead = (feet_xy[1, 0] - feet_xy[1, 1]) @ (approach / motion)
    if abs(lead) < .03 * height[end]:
        return None, "ambiguous_leading_foot"
    return ("left" if lead > 0 else "right"), None


def recovery_response(points, height):
    leg, issue = leading_leg(points, height)
    row = {"leg": leg, "reason": issue, "response_seconds": np.nan, "censored": None,
           "pre_count": 0, "trough_count": 0, "recovery_count": 0,
           "pre_ratio": np.nan, "min_ratio": np.nan, "amplitude": np.nan, "trough_offset": np.nan}
    if issue:
        return row
    adjacent = np.isfinite(height[1:]) & np.isfinite(height[:-1])
    ratios = height[1:][adjacent] / height[:-1][adjacent]
    if np.any((ratios < .7) | (ratios > 1.43)):
        return row | {"reason": "abrupt_view_change"}
    extension = leg_ratios(points, leg)
    pre, trough = extension[:5], extension[6:14]
    row["pre_count"], row["trough_count"] = int(np.isfinite(pre).sum()), int(np.isfinite(trough).sum())
    if row["pre_count"] < 4 or row["trough_count"] < 6:
        return row | {"reason": "incomplete_pre_or_trough"}
    where = 6 + int(np.nanargmin(trough))
    low, reference = float(extension[where]), float(np.nanmedian(pre))
    amplitude = reference - low
    row.update(pre_ratio=reference, min_ratio=low, amplitude=amplitude, trough_offset=int(OFFSETS[where]))
    if amplitude < .04:
        return row | {"reason": "no_observed_flexion"}
    recovery = extension[where + 1:where + 16]
    good = np.isfinite(recovery)
    row["recovery_count"] = int(good.sum())
    if good.sum() < 12 or ((~good[:-2]) & (~good[1:-1]) & (~good[2:])).any():
        return row | {"reason": "incomplete_recovery"}
    risen = recovery >= low + .5 * amplitude
    pair = np.flatnonzero(risen[:-1] & risen[1:])
    return row | {"reason": "observed", "response_seconds": (int(pair[0]) + 1) / 30. if len(pair) else .5,
                  "censored": not len(pair)}


def gather_frames(cache, keys):
    points = np.full((len(keys), len(JOINTS), 3), np.nan)
    height = np.full(len(keys), np.nan)
    frames, coords, dimensions = cache
    loc = np.searchsorted(frames, keys).clip(max=len(frames) - 1)
    valid = frames[loc] == keys
    points[valid] = coords[loc[valid]]
    height[valid] = dimensions[loc[valid]]
    return points, height




def measure(body_cache, annotations, output):
    body_cache, output = body_cache.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new derived-input directory: {output}")
    hits = pd.read_parquet(body_cache / "contacts.parquet").sort_values(["match_id", "frame"], kind="stable")
    support = pd.read_csv(body_cache / "coverage.csv").dropna(subset=["set_id", "rally_ord"])
    windows = {(r.match_id, int(r.set_id), int(r.rally_ord)): (int(r.start), int(r.end))
               for r in support.itertuples()}
    results, court_sources = [], []
    for match, group in hits.groupby("match_id", sort=True):
        poses = pd.read_parquet(body_cache / f"{match}.parquet")
        court_path = annotations / "court_perframe" / f"{match}.json"
        court = CourtCalibration(json_source(court_path))
        court_sources.append(source_record(court_path, court_path.relative_to(annotations).as_posix()))
        side_frames = {}
        for key, data in poses.groupby(["set_id", "rally_ord", "side"], sort=False):
            side_frames[key] = (data.frame.to_numpy(dtype=int), data[POSE_COLUMNS].to_numpy().reshape(-1, len(JOINTS), 3),
                                data.bbox_height.to_numpy())
        previous = None
        for hit in group.itertuples(index=False):
            t = int(hit.frame)
            start, end = windows[(match, int(hit.set_id), int(hit.rally_ord))]
            row = hit._asdict() | {"mature_frame": t + 18, "current_cutoff": t - 3}
            for role, side in (("actor", hit.side), ("receiver", "bottom" if hit.side == "top" else "top")):
                src = side_frames.get((hit.set_id, hit.rally_ord, side))
                for leg in ("left", "right"):
                    row[f"{role}_{leg}_extension"] = np.nan
                row[f"{role}_pose_age_frames"] = np.nan
                row[f"{role}_box_height"] = np.nan
                for field in ("court_x", "court_y", "ground_pose_frame", "calibration_frame"):
                    row[f"{role}_{field}"] = np.nan
                row[f"{role}_ground_flag"] = "missing_pose"
                if src is None:
                    continue
                # The latest available frame within the fixed 3–6 frame pre-contact window.
                sample, size = gather_frames(src, np.arange(t-6, t-2))
                valid = np.flatnonzero(np.isfinite(size))
                if not len(valid):
                    continue
                j = int(valid[-1])
                row[f"{role}_box_height"], row[f"{role}_pose_age_frames"] = size[j], 6-j
                pose_frame = t - 6 + j
                feet = sample[j, [INDEX["left_ankle"], INDEX["right_ankle"]]]
                x, y, stamp, flag = court.project(pose_frame, feet, side)
                row[f"{role}_court_x"], row[f"{role}_court_y"] = x, y
                row[f"{role}_ground_pose_frame"], row[f"{role}_calibration_frame"] = pose_frame, stamp
                row[f"{role}_ground_flag"] = flag
                for leg in ("left", "right"):
                    row[f"{role}_{leg}_extension"] = leg_ratios(sample[j:j+1], leg)[0]
            row.update(preceding_segment(row, previous))
            previous = row
            actor_frames = side_frames.get((hit.set_id, hit.rally_ord, hit.side))
            if actor_frames is None or t - 10 < start or t + 18 > end:
                row["reason"] = "outside_same_rally_pose"
            elif not np.isfinite(row["actor_distance_m"]) or row["actor_distance_m"] < .50:
                row["reason"] = "incoming_distance_not_established"
            elif not court.stable_window(t - 10, t + 18):
                row["reason"] = "incomplete_stable_camera"
            else:
                points, height = gather_frames(actor_frames, t + OFFSETS)
                row.update(recovery_response(points, height))
            results.append(row)
    out = pd.DataFrame(results)
    out["response_valid"] = out.reason.eq("observed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()
        out.to_parquet(stage / "responses.parquet", index=False, compression="zstd")
        out.groupby(["match_id", "reason"], dropna=False).size().rename("contacts").to_csv(stage / "coverage.csv")
        inventory = json.loads((body_cache / "sources.json").read_text(encoding="utf-8"))
        raw_inputs = inventory["inputs"] + court_sources
        inputs = [
            source_record(body_cache / "sources.json", "body_cache/sources.json"),
            source_record(Path(__file__).resolve(), Path(__file__).resolve().relative_to(ROOT).as_posix()),
            source_record(Path(__file__).with_name("pose_ground.py"), (Path(__file__).parent / "pose_ground.py").resolve().relative_to(ROOT).as_posix()),
            inventory["extractor"],
        ]
        metadata = {
            "raw_inputs": raw_inputs, "inputs": inputs, "cache_outputs": inventory["outputs"],
            "results": [source_record(p, p.name) for p in sorted(stage.iterdir())],
            "native_frame": "30 fps, 1280 by 720 pixels", "release_frame": "f+18 < next contact frame minus 3",
            "sources": ["https://github.com/Ning-D/BFMD", "https://pubmed.ncbi.nlm.nih.gov/36978693/"],
        }
        (stage / "source_hashes.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--body-cache", type=Path, required=True)
    cli.add_argument("--annotations", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    measure(args.body_cache, args.annotations, args.output)
