"""Test the Fine-selected correction on top of the original frozen F0 probability."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_offset as offset
from historical_anchor import ARCHIVE, crossfit_original_f0
from contact_zone.shuttle_comparison import ZONES, load_split
from portable_end import evaluate_portable as shared
import offset_features as features

common = offset.common
DEFAULT_OUTPUT = common.TOPIC / "results/runs/20261202-contact-offset-shuttle"


def run(selection, digest, out):
    if out.exists():
        raise FileExistsError(f"Use an unused output path: {out}")
    if common.file_digest(selection) != digest:
        raise ValueError("Unexpected hash of Fine's selection")
    frozen = json.loads(selection.read_text(encoding="utf-8"))
    head, sources = offset.source_version()
    if frozen["code_commit"] != head:
        raise ValueError("Use the exact pre-score code revision")
    selected = frozen["selected"]
    names = tuple(dict.fromkeys((features.CONTROL, selected, frozen["ablation"])))
    areas_file = ZONES / "shuttle_contact_zones.parquet"
    areas = pd.read_parquet(areas_file, columns=[*common.KEYS, "actor_zone"])
    train_x, train, train_coverage, paths = load_split("train", areas)
    test_x, test, test_coverage, _ = load_split("test", areas)
    if set(train.match_id) & set(test.match_id):
        raise ValueError("Historical match leakage")
    _, fold_rows = offset.assign_folds(train.match_id)
    fold_by_match = {r["group_id"]: r["anchor_fold"] for r in fold_rows}
    anchor_oof, reconstruction = crossfit_original_f0(train, fold_by_match)
    predictions = common.archived_probabilities(test)
    anchor_test = predictions["F0"]
    # Every numeric feature learned from training is also computed without its own match fold.
    transformer, oof_blocks = offset.crossfit_feature_blocks(train_x, train_x.match_id, names)
    test_blocks = transformer.transform(test_x, models=names)
    fine_transform = features.FeatureTransformer.from_state(frozen["feature_transform"])
    transported = fine_transform.transform(test_x, models=names)
    fits = {}
    with threadpool_limits(limits=1):
        for name in names:
            fit = offset.fit_registered_offset(name, oof_blocks[name].loc[train.index],
                                               train.event.to_numpy(), anchor_oof)
            fits[name] = fit
            for label, block, model in (("refit", test_blocks, fit),
                                        ("fine_frozen", transported, frozen["models"][name])):
                predictions[f"{label}_{name}"] = offset.predict_offset(model, block[name].loc[test.index], anchor_test)
    metrics, classes, losses, contact, by_match = shared.probability_metrics("shuttle_reused_test", test, predictions)
    intervals, match_details = [], []
    for label in ("refit", "fine_frozen"):
        chosen = f"{label}_{selected}"
        comparisons = ["F0", "F2", *(f"{label}_{name}" for name in names if name != selected)]
        for reference in dict.fromkeys(comparisons):
            summary, details = shared.compare("shuttle_reused_test", test, losses, chosen, reference)
            intervals.extend(summary)
            match_details.extend(details)
    inputs = [common.file_record(p) for p in [*paths, ARCHIVE / "selection_frozen.json", areas_file,
                                             ZONES / "source_hashes.csv", selection]]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".anchor-bridge-", dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        for table, rows in (("metrics", metrics), ("per_class", classes), ("per_match", by_match),
                            ("paired_intervals", intervals), ("paired_matches", match_details),
                            ("training_folds", fold_rows), ("coverage", train_coverage + test_coverage)):
            common.save_csv(stage / f"{table}.csv", rows)
        contact.to_parquet(stage / "predictions.parquet", index=False)
        common.write_json(stage / "refit_coefficients.json", {"transform": transformer.to_state(), "models": fits})
        script, frozen_path, target = [shlex.quote(common.text_path(p)) for p in (Path(__file__), selection, out)]
        outputs = [common.file_record(p, stage) for p in sorted(stage.iterdir())]
        common.write_json(stage / "RUN.json", {
            "schema_version": 1, "run_id": out.name, "status": "completed", "code_commit": head,
            "command": f"python {script} --selection {frozen_path} --sha256 {digest} --output {target}",
            "seed": common.SEED, "split": "Original 62 training and 15 reused test matches; Fine development choice fixed.",
            "environment": {"python": platform.python_version(), "packages": {p: version(p) for p in
                            ("numpy", "pandas", "scikit-learn", "scipy", "pyarrow")}},
            "config": common.file_record(Path(__file__).with_name("PROTOCOL.md")),
            "selected": selected, "selection_sha256": digest, "inputs": inputs, "source": sources,
            "training_anchor_reconstruction_max_error": reconstruction, "outputs": outputs,
            "metrics": "metrics.csv and paired_intervals.csv", "limitations": [
                "Historic 15-match test. Decision about the selected mechanism uses Fine's untouched dyads.",
                "Both refit and Fine coefficient transfer use the exact 16-zone F0 probabilities at deployment.",
                "Shuttle projected impact coordinates are reduced to a 3-by-3 equal-region court; eligible events only.",
                "The association is conditional on the played shot. Actual fatigue and policy-induced win rate were not observed.",
            ],
        })
        stage.rename(out)
    print(f"Scored {selected} on the exact original F0, {len(test)} strokes from {test.match_id.nunique()} matches.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = cli.parse_args()
    run(args.selection, args.sha256, args.output)
