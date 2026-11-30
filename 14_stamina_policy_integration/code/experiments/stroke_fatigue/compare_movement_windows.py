"""Repeat the movement comparison with earlier workload measured in seconds."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_prior_movement import DISTANCE, MODELS, score_endpoints, summaries
from features import ALL, KEYS, MERGED, RALLY, ROOT, load_events, sha
from run import Candidate, SEED, match_folds, predict_grid, prediction_rows

WINDOWS = (5, 10, 20)
CANDIDATES = MODELS[:2] + [
    Candidate(f"{model}{window}_6", base + (f"earlier_{window}s",), .05)
    for window in WINDOWS for model, base in (("C", ()), ("D", MODELS[1].load))
]


def window_distance(times, incoming, seconds):
    cumulative = np.cumsum(incoming)
    anchor = times[:-1]
    before_start = np.interp(anchor - seconds, times, cumulative, left=0.)
    return np.r_[0., cumulative[:-1] - before_start]


def attach_windows(events, legacy_fps):
    usecols = KEYS + ["frame_num", "hitter"] + DISTANCE
    first = pd.read_csv(MERGED, usecols=usecols, float_precision="round_trip")
    all_strokes = pd.read_csv(ALL, usecols=usecols, float_precision="round_trip")
    strokes = pd.concat([first, all_strokes.loc[~all_strokes.match_id.isin(first.match_id)]])
    clocks = events[["match_id", "set_id", "fps"]].drop_duplicates()
    if legacy_fps:
        clocks = clocks.assign(fps=30)
    rally_keys = events[RALLY].drop_duplicates()
    strokes = (strokes.merge(clocks, on=["match_id", "set_id"], validate="many_to_one")
               .merge(rally_keys, on=RALLY, validate="many_to_one")
               .sort_values(KEYS))
    source_match = events[["match_id", "split"]].drop_duplicates().set_index("match_id").split
    pieces = []
    rally_lengths = []
    for rally, group in strokes.groupby(RALLY, sort=False):
        times = group.frame_num.to_numpy() / group.fps.iloc[0]
        times -= times[0]
        durations = np.diff(times)
        if not np.isfinite(times).all() or (durations <= 0.).any():
            raise ValueError(f"Unexpected frame order in eligible rally {rally}")
        distances = group[DISTANCE].to_numpy()
        valid = np.r_[False, (durations >= 1 / 30 - 1e-9) & (durations <= 10)]
        distances = np.where(valid[:, None] & np.isfinite(distances), distances, 0.)
        hitter_a = group.hitter.eq("A").to_numpy()
        additions = {}
        for window in WINDOWS:
            a, b = [window_distance(times, distances[:, i], window) for i in range(2)]
            additions[f"earlier_{window}s_actor"] = np.log1p(np.where(hitter_a, a, b))
            additions[f"earlier_{window}s_receiver"] = np.log1p(np.where(hitter_a, b, a))
        additions["earlier_two_seconds"] = np.r_[np.zeros(3), times[2:-1] - times[:-3]][:len(group)]
        additions["available_earlier_seconds"] = np.r_[0., times[:-1]]
        pieces.append(group[KEYS].assign(**additions))
        rally_lengths.append((source_match.loc[rally[0]], times[-1]))
    added = events.merge(pd.concat(pieces, ignore_index=True), on=KEYS, validate="one_to_one")
    assert len(added) == len(events)
    development = added.loc[added.split.isin(["train", "validation"])]
    elapsed = pd.DataFrame(rally_lengths, columns=["split", "rally_seconds"])
    audit = {
        "development_rallies_with_eligible_strokes": int(elapsed.split.isin(["train", "validation"]).sum()),
        "rally_seconds_dev_median": float(elapsed.loc[elapsed.split.isin(["train", "validation"]),
                                                   "rally_seconds"].median()),
        "earlier_two_seconds_dev_quantiles": development.earlier_two_seconds.quantile([.25, .5, .75]).tolist(),
        "dev_fraction_with_entire_prior_window": {
            window: float(development.available_earlier_seconds.ge(window).mean()) for window in WINDOWS
        },
    }
    return added, audit


def evaluate(training, evaluation, scope, fold):
    assert set(training.match_id).isdisjoint(evaluation.match_id)
    rows = []
    for candidate, probability, causes in predict_grid(training, evaluation, CANDIDATES):
        result = prediction_rows(evaluation, scope, candidate.family.split("_")[0], probability, causes, fold)
        result["shot_type"] = evaluation.shot_type_standardized
        rows.append(result)
    return rows


def run(run_id, legacy_fps):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,90}", run_id):
        raise ValueError("Invalid run identifier")
    out = ROOT / "14_stamina_policy_integration/results/runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    events, source_audit, hashes = load_events(legacy_fps)
    events, timing = attach_windows(events, legacy_fps)
    development = events.loc[events.split.isin(["train", "validation"])]
    predictions = []
    for fold, (train, validation) in enumerate(match_folds(development, 5, SEED), 1):
        predictions.extend(evaluate(train, validation, "development_cv", fold))
        print(f"Development fold {fold} complete", flush=True)
    for split, scope in (("test", "published_test"), ("external", "out_of_scope_matches")):
        predictions.extend(evaluate(development, events.loc[events.split.eq(split)], scope, 0))
    predictions = pd.concat(predictions, ignore_index=True)
    scores = score_endpoints(predictions)
    grouped = [[], [], []]
    for window in WINDOWS:
        selected = scores.loc[scores.model.isin(["A", "B", f"C{window}", f"D{window}"])].copy()
        selected["model"] = selected.model.str[0]
        for frames, data in zip(grouped, summaries(selected)):
            frames.append(data.reset_index(drop="scope" in data.columns).assign(window_seconds=window))
    for file, frames in zip(("metrics.csv", "match_losses.csv", "paired_intervals.csv"), grouped):
        pd.concat(frames, ignore_index=True).to_csv(out / file, index=False)
    predictions.to_csv(out / "predictions.csv.gz", index=False)
    (out / "audit.json").write_text(json.dumps(dict(timing=timing, source=source_audit),
                                              indent=2), encoding="utf-8")
    for name in ("compare_movement_windows.py", "compare_prior_movement.py", "features.py", "run.py"):
        path = Path(__file__).with_name(name)
        hashes[str(path.relative_to(ROOT))] = sha(path)
    metadata = dict(run_id=run_id, seed=SEED, legacy_fps=legacy_fps, regularization_C=.05,
                    prior_windows=list(WINDOWS), inputs=hashes,
                    outputs={p.name: sha(p) for p in out.iterdir()})
    (out / "RUN.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--legacy-fps", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.run_id, args.legacy_fps)
