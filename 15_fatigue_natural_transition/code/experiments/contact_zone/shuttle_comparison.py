"""Evaluate the Fine-selected mechanism against the original sixteen-zone F0 on its historical test."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
from tempfile import TemporaryDirectory
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from evaluate_contact_zone import common, shared, source_version
from movement_end.data import load_shuttle
from shuttle_contacts import DEFAULT as ZONES
from zone_features import (
    BILATERAL_ACTOR_PREFIX, BILATERAL_MODELS, BILATERAL_RECEIVER_PREFIX, FeatureTransformer,
    PREDICTOR_COLUMNS, fit_features, valid_feature_rows,
)

DEFAULT_OUTPUT = common.TOPIC / "results/runs/20261202-contact-zone-shuttle"


def load_split(split, areas):
    raw = load_shuttle((split,))
    sources = raw.attrs["inputs"]
    frame = raw.merge(areas, on=common.KEYS, validate="one_to_one", how="left")
    if frame.actor_zone.isna().any():
        raise ValueError("Missing original projected contact record")
    # The two service lengths use a common action in the Fine records.
    frame["shot"] = frame.shot.replace({"short_service": "serve", "long_service": "serve"})
    x = frame.loc[:, list(PREDICTOR_COLUMNS)]
    rows, coverage = common.cohort(frame, valid_feature_rows(x), split)
    if rows.match_id.nunique() != {"train": 62, "test": 15}[split]:
        raise ValueError("Unexpected number of original Shuttle matches")
    return x, rows, coverage, sources


def run(freeze, required_hash, out):
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    if common.file_digest(freeze) != required_hash:
        raise ValueError("Fine selection SHA256 does not match")
    frozen = json.loads(freeze.read_text(encoding="utf-8"))
    head, code = source_version()
    if frozen["code_commit"] != head:
        raise ValueError("Run using the pre-score source revision recorded by Fine")
    selected = frozen["selected"]
    models = tuple(dict.fromkeys(("G9", selected, frozen["ablation"])))
    models = tuple(model for model in models if model is not None)
    areas_file = ZONES / "shuttle_contact_zones.parquet"
    areas = pd.read_parquet(areas_file, columns=[*common.KEYS, "actor_zone"])
    train_x, train, cover1, paths = load_split("train", areas)
    test_x, test, cover2, _ = load_split("test", areas)
    if set(train.match_id) & set(test.match_id):
        raise ValueError("Historical training and test matches overlap")
    transformer = fit_features(train_x)
    train_blocks = transformer.transform(train_x, models=models)
    test_blocks = transformer.transform(test_x, models=models)
    fine_blocks = FeatureTransformer.from_state(frozen["feature_transform"]).transform(test_x, models=models)
    outcomes = train.event.to_numpy()
    predictions = common.archived_probabilities(test)
    fits = {}
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for name in models:
            matrix = common.blocked_features(train_blocks, name, train, train_x.index)
            if name in BILATERAL_MODELS:
                fit = common.fit_bilateral(matrix, outcomes, (BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX))
            else:
                fit = common.fit_model(matrix, outcomes)
            fits[name] = fit
            for label, block, model in (("refit", test_blocks, fit), ("fine_frozen", fine_blocks, frozen["models"][name])):
                matrix = common.blocked_features(block, name, test, test_x.index)
                predictions[f"{label}_{name}"] = common.predict(model, matrix)
    metrics, classes, losses, per_contact, by_match = shared.probability_metrics("shuttle_reused_test", test, predictions)
    paired, details = [], []
    for label in ("refit", "fine_frozen"):
        for reference in dict.fromkeys(("F0", "F2", *(f"{label}_{name}" for name in models if name != selected))):
            ci, groups = shared.compare("shuttle_reused_test", test, losses, f"{label}_{selected}", reference)
            paired.extend(ci)
            details.extend(groups)
    inputs = [common.file_record(p) for p in [*paths, areas_file, ZONES / "source_hashes.csv", freeze]]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bridge-", dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.mkdir()
        for name, rows in (("metrics", metrics), ("per_class", classes), ("per_match", by_match),
                           ("paired_intervals", paired), ("paired_matches", details), ("coverage", cover1 + cover2)):
            common.save_csv(staged / f"{name}.csv", rows)
        per_contact.to_parquet(staged / "predictions.parquet", index=False)
        common.write_json(staged / "refit_coefficients.json", {"transform": transformer.to_state(), "models": fits})
        output_records = [common.file_record(p, staged) for p in sorted(staged.iterdir()) if p.is_file()]
        script, source, target = [shlex.quote(common.text_path(p)) for p in (Path(__file__), freeze, out)]
        common.write_json(staged / "RUN.json", {
            "schema_version": 1, "run_id": out.name, "status": "completed", "code_commit": head,
            "command": f"python {script} --selection {source} --sha256 {required_hash} --output {target}",
            "seed": common.SEED, "split": "Shuttle 62 training / 15 reused test; selected by independent Fine development.",
            "environment": {"python": platform.python_version(), "packages": {
                package: version(package) for package in ("numpy", "pandas", "scikit-learn", "pyarrow")}},
            "config": common.file_record(Path(__file__).with_name("PROTOCOL.md")),
            "selected": selected, "selection_sha256": required_hash, "inputs": inputs, "source": code,
            "metrics": "metrics.csv and paired_intervals.csv", "outputs": output_records,
            "limitations": ["Reused test; secondary evidence. Projected impact zones approximate nine equal regions.",
                            "F0 and F2 use the exact original probabilities. Refit and transport results are separate.",
                            "Natural per-stroke prediction conditional on the observed shot, without a physiological fatigue measurement."],
        })
        staged.rename(out)
    print(f"Scored {len(test)} historical strokes from {test.match_id.nunique()} matches for {selected}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = cli.parse_args()
    run(args.selection, args.sha256, args.output)
