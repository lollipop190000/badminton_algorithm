"""Reconstruct losses and check splits and artifacts for the movement comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import KEYS, ROOT, sha


def verify(folder):
    metadata = json.loads((folder / "RUN.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") == 1:
        for record in metadata["outputs"]:
            assert sha(folder / record["path"]) == record["sha256"], record["path"]
        metadata = json.loads((folder / "source_run.json").read_text(encoding="utf-8"))
        data = pd.read_parquet(folder / "predictions.parquet")
    else:
        for name, digest in metadata["inputs"].items():
            assert sha(ROOT / name) == digest, name
        for name, digest in metadata["outputs"].items():
            assert sha(folder / name) == digest, name
        data = pd.read_csv(folder / "predictions.csv.gz")
    assert not data.duplicated(["scope", "model"] + KEYS).any()
    cuts = data[["scope", "match_id"]].drop_duplicates()
    assert cuts.match_id.is_unique
    prob = data[["p_continue", "p_win", "p_loss"]].to_numpy()
    np.testing.assert_allclose(prob.sum(axis=1), 1., atol=1e-12, rtol=0)
    np.testing.assert_allclose(data.log_loss, -np.log(prob[np.arange(len(data)), data.result]))
    original_folds = folder.parent / "20261201-stroke-fatigue-v2/outer_folds.csv"
    original = pd.read_csv(original_folds).set_index("match_id").outer_fold.sort_index()
    observed = (data.loc[data.scope.eq("development_cv"), ["match_id", "fold"]]
                .drop_duplicates().set_index("match_id").fold.sort_index())
    pd.testing.assert_series_equal(observed, original, check_names=False)

    metrics = pd.read_csv(folder / "metrics.csv")
    paired = pd.read_csv(folder / "paired_intervals.csv")
    for window in metadata.get("prior_windows", [None]):
        model_suffix = str(window) if window else ""
        part = data.loc[data.model.isin(["A", "B", "C" + model_suffix, "D" + model_suffix])].copy()
        part["model"] = part.model.str[0]
        smashes = part.loc[part.shot_type.eq("smash")].copy()
        p = smashes.p_net_loss + smashes.p_out_loss
        is_error = smashes.cause.isin([3, 4])
        smashes["log_loss"] = -np.log(np.where(is_error, p, 1 - p))
        for endpoint, source in [("all_strokes", part), ("smash_net_or_out", smashes)]:
            grouped = source.groupby(["scope", "model"]).log_loss.agg(["mean", "size"])
            actual = metrics.loc[metrics.endpoint.eq(endpoint)]
            rows = paired.loc[paired.endpoint.eq(endpoint) & paired.reference.eq("B")]
            if window is not None:
                actual = actual.loc[actual.window_seconds.eq(window)]
                rows = rows.loc[rows.window_seconds.eq(window)]
            actual = actual.set_index(["scope", "model"]).sort_index()
            np.testing.assert_allclose(grouped["mean"], actual.log_loss, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(grouped["size"], actual.n)
            losses = grouped["mean"].unstack()
            expected_delta = losses.D - losses.B
            np.testing.assert_allclose(expected_delta, rows.set_index("scope").delta.reindex(losses.index),
                                       atol=1e-12, rtol=0)
    print(f"{folder.name}: verified {len(data):,} predictions and paired comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for folder in parser.parse_args().runs:
        verify(folder)
