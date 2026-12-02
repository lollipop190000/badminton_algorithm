"""Test the selected correction on the original 16-zone baseline, with Shuttle's own annotation vocabulary."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

import evaluate_mechanics as evaluation
import mechanics_data as data
from mechanics_features import ABLATIONS, CONTROL, NATIVE_CONTROL, PREDICTOR_COLUMNS, fit_features
from contact_offset.historical_anchor import ARCHIVE, crossfit_original_f0
from portable_end import evaluate_portable as shared


common = evaluation.common
offset = evaluation.offset
DEFAULT_OUTPUT = common.TOPIC / "results/runs/20261202-stroke-mechanics-shuttle"


def prepare(split):
    strokes = data.load_shuttle_mechanics(split)
    predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)]
    rows, coverage = common.cohort(strokes, offset.zone_features.valid_feature_rows(predictors), split)
    if rows.match_id.nunique() != {"train": 62, "test": 15}[split]:
        raise ValueError("Unexpected historical Shuttle split")
    return predictors, rows, coverage, shared.input_records(strokes)


def run(selection, digest, out):
    if out.exists() or common.file_digest(selection) != digest:
        raise ValueError("Supply the frozen Fine selection hash and a new run directory")
    head, sources = evaluation.source_version()
    state = json.loads(selection.read_text(encoding="utf-8"))
    if state["code_commit"] != head:
        raise ValueError("Run on the pre-score source commit")
    selected, ablation = state["selected"], state["ablation"]
    if ablation != ABLATIONS.get(selected):
        raise ValueError("Registered ablation does not match the frozen selection")
    names = tuple(name for name in dict.fromkeys((selected, CONTROL, NATIVE_CONTROL, ablation)) if name)
    train_x, train, cover1, inputs1 = prepare("train")
    test_x, test, cover2, inputs2 = prepare("test")
    if set(train.match_id) & set(test.match_id):
        raise ValueError("Overlapping original train and test matches")
    _, folds = offset.assign_folds(train_x.match_id)
    lookup = {v["group_id"]: v["anchor_fold"] for v in folds}
    anchor, reconstruction = crossfit_original_f0(train, lookup)
    predictions = common.archived_probabilities(test)
    transformer = fit_features(train_x, groups=train_x.match_id, group_folds=lookup)
    fit_blocks = transformer.transform(train_x, models=names, crossfit=True)
    native = transformer.transform(test_x, models=names)
    fits = {}
    with threadpool_limits(limits=1):
        for name in names:
            fits[name] = evaluation.fit_registered(name, fit_blocks[name].loc[train.index], train.event.to_numpy(), anchor)
            predictions[f"refit_{name}"] = offset.predict_offset(fits[name], native[name].loc[test.index], predictions["F0"])
    cohort = "shuttle_reused_test"
    metrics, classes, losses, contacts, match = shared.probability_metrics(cohort, test, predictions)
    intervals, comparisons = [], []
    full = f"refit_{selected}"
    for reference in ("F0", "F2", *(f"refit_{item}" for item in names if item != selected)):
        summary, details = shared.compare(cohort, test, losses, full, reference)
        intervals.extend(summary)
        comparisons.extend(details)
    extra = [common.file_record(ARCHIVE / "selection_frozen.json"), common.file_record(selection)]
    inputs = {item["path"]: item for item in (*inputs1, *inputs2, *extra)}
    extra_sources = [common.file_record(evaluation.SOURCE.parent / "contact_offset/historical_anchor.py"),
                     common.file_record(common.TOPIC / "code/src/natural_transition.py")]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        for table, values in (("metrics", metrics), ("per_class", classes), ("per_match", match),
                              ("paired_intervals", intervals), ("paired_matches", comparisons),
                              ("training_folds", folds), ("coverage", cover1 + cover2)):
            common.save_csv(stage / f"{table}.csv", values)
        contacts.to_parquet(stage / "predictions.parquet", index=False)
        common.write_json(stage / "refit_coefficients.json", {"models": fits, "transform": transformer.to_state()})
        script, frozen_path, target = (shlex.quote(common.text_path(p)) for p in (Path(__file__), selection, out))
        common.write_json(stage / "RUN.json", {
            "schema_version": 1, "run_id": out.name, "status": "completed", "code_commit": head,
            "command": f"python {script} --selection {frozen_path} --sha256 {digest} --output {target}",
            "seed": common.SEED, "split": "Original 62 training and 15 previously analyzed test matches.",
            "environment": {"python": platform.python_version(), "packages": {p: version(p) for p in
                            ("numpy", "pandas", "scikit-learn", "scipy", "pyarrow")}},
            "config": common.file_record(evaluation.SOURCE / "PROTOCOL.md"), "selected": selected,
            "selection_sha256": digest, "inputs": list(inputs.values()), "source": [*sources, *extra_sources],
            "training_anchor_reconstruction_max_error": reconstruction,
            "outputs": [common.file_record(p, stage) for p in sorted(stage.iterdir())],
            "metrics": "metrics.csv and paired_intervals.csv", "limitations": [
                "This historic test is descriptive. The fresh Fine dyads decide adoption.",
                "Missing Shuttle swing or flight descriptors indicate no matching source annotation. Jump, slice, and unrecorded flight details cannot be validated on Shuttle.",
                "The correction is fitted on the 62 original matches, using the Shuttle-native annotation vocabulary and exactly the archived 16-zone F0 at test time. The complete Fine correction is unobservable on these matches.",
                "Neither source measures physiological fatigue or the real effect of a policy.",
            ],
        })
        stage.rename(out)
    print(f"{selected}: {len(test)} historical contacts; baseline {len(train)} residual-training contacts, {reconstruction:.3g} reconstruction error.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = cli.parse_args()
    run(args.selection.resolve(), args.sha256, args.output.resolve())
