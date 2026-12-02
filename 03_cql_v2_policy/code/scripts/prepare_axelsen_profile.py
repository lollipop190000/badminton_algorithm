"""Fit the fixed-state Axelsen opponent distribution from the supplied ShuttleSet archive."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd


PINNED_TRAIN_SHA256 = "fb46c2827711708cb3b8dcbbe0c249152e2f4b4b8c0032d2b9010b3b3ce19ccc"
DATASETS = ("ShuttleSet", "ShuttleSet22")
ARCHIVE_ROOT = "axelsen_raw_20_matches/"
ALPHAS = (50.0, 200.0, 1000.0)


def sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def unpack_data(zip_path: Path, workspace: Path) -> pd.DataFrame:
    with ZipFile(zip_path) as archive:
        def read_table(file_name: str) -> pd.DataFrame:
            return pd.read_csv(io.BytesIO(archive.read(ARCHIVE_ROOT + file_name)))

        manifest = read_table("matches.csv")
        checksums = read_table("file_checksums.csv").set_index("archive_path")
        if not checksums.index.is_unique:
            raise ValueError("Duplicate archive checksum records")
        allowed = re.compile(r"ShuttleSet(?:22)?/set/(?:match\.csv|homography\.csv|[^/\\:]+/set[1-9]\d*\.csv)")
        names = [
            entry.removeprefix(ARCHIVE_ROOT)
            for entry in archive.namelist()
            if entry.startswith(ARCHIVE_ROOT) and allowed.fullmatch(entry.removeprefix(ARCHIVE_ROOT))
        ]
        if len(names) != len(set(names)) or len(names) != 49:
            raise ValueError("Expected 45 set files and four source metadata tables")
        for name in names:
            parts = PurePosixPath(name).parts
            if any(part in {".", ".."} for part in parts):
                raise ValueError("Unsafe archive member")
            content = archive.read(ARCHIVE_ROOT + name)
            if hashlib.sha256(content).hexdigest() != checksums.loc[name, "sha256"]:
                raise ValueError(f"Archive checksum mismatch: {name}")
            target = workspace.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    if (
        len(manifest) != 20
        or manifest.duplicated(["dataset", "source_match_id"]).any()
        or set(manifest.dataset) != set(DATASETS)
    ):
        raise ValueError("Unexpected match manifest")
    return manifest


def source_events(archive: Path) -> tuple[pd.DataFrame, list[str], dict]:
    from src.merge_datasets import canonicalize_dataset
    from src.estimate_parity_markov import build_parity_events

    with TemporaryDirectory(prefix="axelsen-raw-") as scratch:
        root = Path(scratch)
        manifest = unpack_data(archive, root)
        wanted = set(manifest.dataset + ":" + manifest.source_match_id.astype(str))
        frames = []
        preprocessing = {}
        for dataset in DATASETS:
            frame, audit = canonicalize_dataset(dataset, root / dataset)
            missing_winner = frame.loc[~frame.actual_rally_winner.isin(["A", "B"]), "rally_id"].unique()
            frame = frame.loc[~frame.rally_id.isin(missing_winner)].copy()
            preprocessing[dataset] = {
                "raw_strokes": int(audit["raw_strokes"]),
                "raw_rallies": int(audit["raw_rallies"]),
                "rallies_rejected_in_preprocessing": int(audit["excluded_rallies_total"]),
                "rallies_with_no_verified_winner_after_preprocessing": len(missing_winner),
            }
            frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    if set(frame.match_id) != wanted:
        raise ValueError("Canonicalized data did not retain all expected matches")
    keys = ["match_id", "set_id", "rally_id", "stroke_no"]
    events = build_parity_events(frame, "axelsen").events.merge(
        frame[keys + ["player_A", "player_B"]],
        on=keys, validate="one_to_one",
    )
    player_a = events.player_A.str.contains("axelsen", case=False, regex=False)
    player_b = events.player_B.str.contains("axelsen", case=False, regex=False)
    if not (player_a ^ player_b).all():
        raise ValueError("Every shot should belong to an Axelsen match")
    selected = events.loc[(player_a & events.hitter.eq("A")) | (player_b & events.hitter.eq("B"))].copy()
    if set(selected.match_id) != wanted:
        raise ValueError("Missing eligible Axelsen shots in at least one match")
    return selected, sorted(wanted), preprocessing


def parameters(events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    from src.fatigue_baseline import count_levels, probabilities_at_order

    levels = count_levels(events)
    event_p = probabilities_at_order(levels, ALPHAS, 3).reshape(4096, 8, 18)
    pi = event_p.sum(axis=-1)
    continuing = event_p[..., :16]
    target = continuing / continuing.sum(axis=-1, keepdims=True)
    for name, value in (("shot", pi), ("destination", target)):
        if not np.isfinite(value).all() or (value <= 0).any() or not np.allclose(value.sum(-1), 1, atol=1e-12, rtol=0):
            raise ValueError(f"Invalid {name} distribution")
    return pi, target, levels


def predictive_scores(events: pd.DataFrame, pi: np.ndarray, target: np.ndarray) -> dict:
    state = events.state_i.to_numpy(dtype=int)
    shot = events.action_index.to_numpy(dtype=int)
    continuing = events.terminal.eq(0).to_numpy()
    zone = events.loc[continuing, "next_zone"].to_numpy(dtype=int) - 1
    shot_nll = -np.log(pi[state, shot])
    target_nll = -np.log(target[state[continuing], shot[continuing], zone])
    return {
        "shots": int(len(events)),
        "continuing": int(continuing.sum()),
        "shot_nll_sum": float(shot_nll.sum()),
        "destination_nll_sum": float(target_nll.sum()),
    }


def evaluate_matches(events: pd.DataFrame, matches: list[str], generic_train: Path) -> tuple[list[str], dict]:
    from src.estimate_parity_markov import build_parity_events

    baseline = pd.read_csv(generic_train)
    overlap = sorted(set(baseline.match_id).intersection(matches))
    held_out_prior = baseline.loc[~baseline.match_id.isin(matches)]
    if set(held_out_prior.match_id).intersection(matches):
        raise ValueError("Evaluation prior contains Axelsen source matches")
    generic_events = build_parity_events(held_out_prior, "generic_excluding_axelsen").events
    generic_pi, generic_target, _ = parameters(generic_events)
    folds = []
    for match in matches:
        test = events.loc[events.match_id.eq(match)]
        other = events.loc[~events.match_id.eq(match)]
        fitted_pi, fitted_target, _ = parameters(other)
        folds.append({
            "match_id": match,
            "axelsen": predictive_scores(test, fitted_pi, fitted_target),
            "generic": predictive_scores(test, generic_pi, generic_target),
        })

    summary = {}
    for estimator in ("axelsen", "generic"):
        populations = [row[estimator] for row in folds]
        totals = {k: sum(pop[k] for pop in populations) for k in populations[0]}
        summary[estimator] = {
            "shot_nll": totals["shot_nll_sum"] / totals["shots"],
            "destination_nll": totals["destination_nll_sum"] / totals["continuing"],
            "shots": totals["shots"],
            "continuing": totals["continuing"],
        }
    return overlap, {"folds": folds, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--research", required=True, type=Path)
    parser.add_argument("--generic-train", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for topic in ("01_data_16zone", "04_markov_parity", "05_energy_budget"):
        sys.path.append(str(args.research / topic / "code"))
    if sha256(args.generic_train) != PINNED_TRAIN_SHA256:
        raise ValueError("Generic train data differs from the formal comparison input")

    events, matches, preprocessing = source_events(args.archive)
    pi, target, counts = parameters(events)
    overlap, validation = evaluate_matches(events, matches, args.generic_train)
    profile_path = args.output / "profile.npz"
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(profile_path, pi=pi, target=target)
    audit = {
        "schema_version": 1,
        "profile": "axelsen_three_zone",
        "archive_sha256": sha256(args.archive),
        "generic_train_sha256": PINNED_TRAIN_SHA256,
        "profile_sha256": sha256(profile_path),
        "match_count": len(matches),
        "matches": matches,
        "preprocessing": preprocessing,
        "eligible_archival_axelsen_shots": int(len(events)),
        "eligible_continuing_shots": int(events.terminal.eq(0).sum()),
        "populated_contexts_by_history": [int(np.count_nonzero(level.sum(axis=-1))) for level in counts],
        "alphas": ALPHAS,
        "generic_train_overlap_matches": overlap,
        "validation": validation,
    }
    (args.output / "profile_provenance.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "matches": len(matches), "overlap": len(overlap),
        "eligible_shots": len(events), "profile_sha256": audit["profile_sha256"],
        "validation": validation["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
