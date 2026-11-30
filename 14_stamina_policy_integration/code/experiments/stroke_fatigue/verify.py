"""Verify published predictions and independently reproduce the historical comparator."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import EXPORT, KEYS, ROOT, load_events, sha
from run import CAUSES, collapse_reasons


def verify_run(out):
    run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
    if run.get("schema_version") == 1:
        for record in run["outputs"]:
            assert sha(out / record["path"]) == record["sha256"], record["path"]
    else:
        for file, expected in run["outputs"].items():
            assert sha(out / file) == expected, file
        for file, expected in run["inputs"].items():
            assert sha(ROOT / file) == expected, file
    parquet = sorted(out.glob("predictions*.parquet"))
    data = (pd.concat([pd.read_parquet(path) for path in parquet], ignore_index=True)
            if parquet else pd.read_csv(out / "predictions.csv.gz"))
    p = data[["p_continue", "p_win", "p_loss"]].to_numpy()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(data.log_loss, -np.log(p[np.arange(len(data)), data.result]))
    np.testing.assert_allclose(data.brier, np.square(p - np.eye(3)[data.result]).sum(axis=1))
    assert not data.duplicated(["scope", "model"] + KEYS).any()
    cause = data[["p_" + label for label in CAUSES]].dropna()
    np.testing.assert_allclose(collapse_reasons(cause.to_numpy()), p[cause.index], atol=1e-12, rtol=0)
    counts = {"nested_dev": (37181, 76), "published_test": (6960, 15), "out_of_scope_matches": (1216, 3)}
    for (scope, _), rows in data.groupby(["scope", "model"]):
        assert (len(rows), rows.match_id.nunique()) == counts[scope]
    cohorts = [set(rows.match_id) for _, rows in data.groupby("scope")]
    assert len(set.union(*cohorts)) == sum(map(len, cohorts))
    folds = pd.read_csv(out / "outer_folds.csv")
    assert folds.match_id.is_unique and folds.outer_fold.nunique() == 5
    observed_folds = data.loc[data.scope.eq("nested_dev"), ["match_id", "fold"]].drop_duplicates()
    joined = folds.merge(observed_folds, on="match_id", validate="one_to_one")
    assert len(joined) == 76 and joined.outer_fold.eq(joined.fold).all()
    trials = pd.read_csv(out / "selection.csv")
    selected = trials.loc[trials.fold.eq("selected")]
    assert len(selected) == 6 * 13
    assert (trials.loc[~trials.fold.eq("selected")].groupby("stage").size() == 3 * 82).all()
    expected = data.groupby(["scope", "model"]).log_loss.mean()
    actual = pd.read_csv(out / "metrics.csv").set_index(["scope", "model"]).log_loss
    np.testing.assert_allclose(actual, expected)
    print(f"{out.name}: {len(data):,} predictions, {len(actual)} model/cohort evaluations verified")


def archived_check():
    current, _, _ = load_events(legacy_fps=True)
    path = (EXPORT / "12_integrated_stamina_refit/results/runs"
            / "20261104-integrated-cost-fixed-q-refit")
    columns = [f"{mode}_D_{p}" for mode in ("M0", "M3") for p in ("A", "B", "H", "R")]
    original = pd.read_parquet(path / "pre_shot_load.parquet")
    cost = current[KEYS + columns].merge(original[KEYS + columns], on=KEYS,
                                         suffixes=("_current", "_old"), validate="one_to_one")
    assert len(cost) == 44141
    difference = cost[[c + "_current" for c in columns]].to_numpy() - cost[[c + "_old" for c in columns]].to_numpy()
    np.testing.assert_allclose(difference, 0, atol=2e-12)
    rows = pd.read_parquet(path / "conditional_predictions.parquet")
    rows = rows.loc[rows.split.eq("test")]
    assert len(rows) == 816
    results = {}
    for model in ("no_fatigue", "M0", "M3"):
        prob = rows[f"rho_{model}"].to_numpy()
        rho = np.where(rows.y.eq(1), prob, 1 - prob)
        results[model] = float(-np.log(rho).mean())
    expected = pd.read_csv(path / "metrics.csv")
    expected = expected[expected.split.eq("test")].set_index("model").conditional_log_loss
    np.testing.assert_allclose([expected[m] for m in results], list(results.values()), atol=1e-12, rtol=0)
    print("Topic 12", results, "maximum load deviation", np.abs(difference).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    for path in args.runs:
        verify_run(path)
    if args.archived:
        archived_check()
