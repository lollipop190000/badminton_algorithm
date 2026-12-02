"""Freeze and test movement-demand models on dyad-disjoint Fine contact annotations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent))
from movement_end import evaluate as common  # noqa: E402
from portable_end import evaluate_portable as shared  # noqa: E402

ROOT = common.ROOT
TOPIC = common.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-contact-zone-comparison"
FRESH_UPPER_QUANTILE = 0.99375
ACTIVE_CONTROLS = ("C9", "G9", "C9_ridge")
C9_COLUMNS = ("shot", "zone_cur", "zone_prev1", "zone_prev2")
C9_SHRINK = 20.0
G9_NONINFERIORITY_MARGIN = 0.001
FRESH_DYADS = 24
TRAIN_DYADS = 30
VALIDATION_DYADS = 13


def contact_keys(features):
    return features.loc[:, list(C9_COLUMNS)].astype(str).itertuples(index=False, name=None)


def fit_c9(features, outcomes):
    """Fit C9 train-only count hierarchy with a fixed parent-weighted shrinkage."""
    counts = [{} for _ in C9_COLUMNS]
    classes = {event: index for index, event in enumerate(common.EVENTS)}
    marginal = np.ones(len(classes))
    for key, outcome in zip(contact_keys(features), outcomes, strict=True):
        event = classes[outcome]
        marginal[event] += 1
        for depth, table in enumerate(counts, 1):
            cells = table.setdefault(json.dumps(key[:depth]), [0, 0, 0])
            cells[event] += 1
    return {
        "likelihood": "categorical_backoff", "marginal": (marginal / marginal.sum()).tolist(),
        "pseudocounts": C9_SHRINK, "keys": list(C9_COLUMNS), "levels": counts,
    }


def predict_c9(model, features):
    probabilities = []
    for key in contact_keys(features):
        p = np.asarray(model["marginal"])
        for depth, table in enumerate(model["levels"], 1):
            cells = table.get(json.dumps(key[:depth]))
            if cells is None:
                break
            p = (cells + model["pseudocounts"] * p) / (sum(cells) + model["pseudocounts"])
        probabilities.append(p)
    return np.asarray(probabilities)


def c9_ridge_features(features):
    categories = features.loc[:, list(C9_COLUMNS)].astype("string")
    return categories.assign(shot_by_origin=categories["shot"].str.cat(categories["zone_cur"], sep="|"))


def check_group_splits(strokes, expected):
    if set(strokes["split"].unique()) != set(expected):
        raise ValueError(f"Expected only the prespecified splits {expected}")
    if strokes["group_id"].isna().any():
        raise ValueError("Every contact must have a canonical dyad")
    if strokes.groupby("group_id")["split"].nunique().gt(1).any():
        raise ValueError("A canonical dyad crosses the recorded splits")
    if strokes.groupby("match_id")["group_id"].nunique().gt(1).any():
        raise ValueError("A match belongs to more than one canonical dyad")


def normalized_events(strokes):
    event = strokes["event"]
    if pd.api.types.is_numeric_dtype(event):
        return strokes.assign(event=event.map(dict(enumerate(common.EVENTS))))
    return strokes


def compare_dyads(name, rows, losses, model, reference, *, upper_quantile=0.975):
    summaries, details = [], []
    for metric in ("nll", "brier"):
        labels = {"cohort": name, "model": model, "reference": reference, "metric": metric}
        summary, groups = shared.match_comparison(
            losses[model][metric] - losses[reference][metric], rows["group_id"],
            upper_quantile=upper_quantile,
        )
        rename = {
            "matches": "dyads", "match_wins": "dyad_wins", "match_ties": "dyad_ties",
            "match_mean_delta": "dyad_mean_delta",
        }
        summaries.append({**labels, **{rename.get(k, k): value for k, value in summary.items()}})
        details.extend({
            **labels, "group_id": group["match_id"],
            **{key: value for key, value in group.items() if key != "match_id"},
        } for group in groups)
    return summaries, details


def passes_acute_guard(result):
    return result["delta"] <= 0 and result["ci_high"] < G9_NONINFERIORITY_MARGIN


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    own_path = common.text_path(SOURCE)
    shared_files = ["movement_end/evaluate.py", "portable_end/evaluate_portable.py"]
    shared_paths = [common.text_path(SOURCE.parent / relative) for relative in shared_files]
    needed = {f"{own_path}/{name}" for name in (
        "PROTOCOL.md", "evaluate_contact_zone.py", "fine_data.py", "zone_features.py"
    )} | set(shared_paths)
    tracked = git("ls-files", "--", own_path, *shared_paths).splitlines()
    if not needed.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", own_path, *shared_paths
    ):
        raise ValueError("Commit the Fine input, protocol and evaluation code before scoring")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / path) for path in tracked]


def split_rows(strokes):
    return (
        strokes.groupby(["split", "group_id", "match_id"], sort=True).size()
        .rename("contacts_before_model_filter").reset_index().to_dict(orient="records")
    )


def cohort(strokes, feature_mask, name):
    rows, coverage = common.cohort(strokes, feature_mask, name)
    eligible = strokes["eligible"].astype(bool)
    for record, group in zip(
        coverage, (strokes, strokes.loc[eligible], rows, strokes.loc[eligible & ~feature_mask]),
        strict=True,
    ):
        record["dyads"] = group["group_id"].nunique()
    return rows, coverage


def feature_rows(blocks, name, scores, predictors):
    base = "C9" if name == "C9_ridge" else name
    matrix = common.blocked_features(blocks, base, scores, predictors.index)
    return c9_ridge_features(matrix) if name == "C9_ridge" else matrix


def predict_all(fits, blocks, scores, predictors):
    probabilities = {}
    for name, model in fits.items():
        matrix = feature_rows(blocks, name, scores, predictors)
        probabilities[name] = (
            predict_c9(model, matrix) if name == "C9" else common.predict(model, matrix)
        )
    return probabilities


def summarize(name, rows, probabilities):
    metrics, classes, losses, predictions, match_metrics = shared.probability_metrics(
        name, rows, probabilities
    )
    predictions.insert(1, "group_id", rows["group_id"].to_numpy())
    dimensions = rows[["group_id", "shot", "actor_zone", "event"]].reset_index(drop=True)
    subgroups = []
    dyad_metrics = []
    for model, loss in losses.items():
        ledger = dimensions.assign(nll=loss["nll"], brier=loss["brier"])
        by_group = ledger.groupby("group_id", sort=True).agg(
            strokes=("nll", "size"), nll=("nll", "mean"), brier=("brier", "mean")
        )
        dyad_metrics.extend(
            {"cohort": name, "model": model, **value}
            for value in by_group.reset_index().to_dict(orient="records")
        )
        for subgroup in ("shot", "actor_zone", "event"):
            for level, group in ledger.groupby(subgroup, sort=True):
                subgroups.append({
                    "cohort": name, "model": model, "subgroup": subgroup, "level": level,
                    "strokes": len(group), "dyads": group["group_id"].nunique(),
                    "nll": group["nll"].mean(), "brier": group["brier"].mean(),
                })
    stats = {
        "metrics": metrics, "per_class": classes, "per_video_metrics": match_metrics,
        "per_dyad_metrics": dyad_metrics, "subgroups": subgroups,
    }
    for row in metrics:
        row["dyads"] = rows["group_id"].nunique()
    return stats, losses, predictions


def comparisons(name, scores, losses, selected, ablation, candidates=(), *, upper_quantile=0.975):
    references = [(selected, comparator) for comparator in ACTIVE_CONTROLS]
    if ablation is not None and ablation not in (*ACTIVE_CONTROLS, selected):
        references.extend(((selected, ablation), (ablation, "G9"), (ablation, "C9")))
    if candidates:
        references.extend((candidate, comparator) for candidate in candidates for comparator in ("C9", "G9"))
    intervals, ledger = [], []
    for model, reference in dict.fromkeys(references):
        paired, groups = compare_dyads(
            name, scores, losses, model, reference, upper_quantile=upper_quantile
        )
        intervals.extend(paired)
        ledger.extend(groups)
    return intervals, ledger


def primary_gates(intervals, selected):
    primary = {
        row["reference"]: row for row in intervals
        if row["model"] == selected and row["metric"] == "nll"
    }
    return {
        "C9": {**primary["C9"], "met": common.clears_gate(primary["C9"])},
        "G9": {**primary["G9"], "met": passes_acute_guard(primary["G9"])},
    }


def sensitivities(name, rows, probabilities, losses, selected, ablation, candidates=()):
    """Use only existing frozen-fit probabilities for outcome-label sensitivity."""
    verified_mask = rows["rally_label_verified"].to_numpy(dtype=bool)
    verified = rows.loc[verified_mask]
    results = {}
    if not verified.empty:
        verified_probabilities = {
            model: probability[verified_mask] for model, probability in probabilities.items()
        }
        verified_cohort = f"{name}_verified_terminal_rally"
        metrics, classes, verified_losses, _ = common.summarize(
            verified_cohort, verified, verified_probabilities
        )
        for row in metrics:
            row["dyads"] = verified["group_id"].nunique()
        results.update(verified_rally_metrics=metrics, verified_rally_per_class=classes)
        if verified["group_id"].nunique() >= 2:
            paired, _ = comparisons(
                verified_cohort, verified, verified_losses, selected, ablation, candidates
            )
            results["verified_rally_paired_intervals"] = paired
    group = rows["group_id"].astype(str)
    participants = {
        key: tuple(key.split("__")) for key in group.unique()
    }
    if any(len(pair) != 2 for pair in participants.values()):
        raise ValueError("Canonical Fine group IDs must encode the two normalized player names")
    people = sorted({person for pair in participants.values() for person in pair})
    masks = {person: ~group.isin([key for key, pair in participants.items() if person in pair])
             for person in people}
    most_active = min(people, key=lambda person: (int(masks[person].sum()), person))
    records = []
    for person, mask in masks.items():
        if not mask.any():
            continue
        for reference in ("C9", "G9"):
            for metric in ("nll", "brier"):
                delta = losses[selected][metric] - losses[reference][metric]
                records.append({
                    "cohort": name, "omitted_canonical_player": person, "most_active": person == most_active,
                    "model": selected, "reference": reference, "metric": metric,
                    "excluded_strokes": int((~mask).sum()), "retained_strokes": int(mask.sum()),
                    "excluded_dyads": rows.loc[~mask, "group_id"].nunique(),
                    "retained_dyads": rows.loc[mask, "group_id"].nunique(),
                    "delta": float(delta[mask.to_numpy()].mean()),
                })
    if records:
        results["leave_player_out"] = records
    return results


def write_run_manifest(out, artifacts, frozen, inputs, *, confirmation=None):
    script = shlex.quote(common.text_path(Path(__file__)))
    target = shlex.quote(common.text_path(out))
    command = f"python {script} develop --output {target}"
    limitations = [
        "Nine-zone contact origins are coarse and observable at the stroke. C9 is a Fine-compatible "
        "analogue of F0 and uses no historical checkpoint probabilities.",
        "Receiver-side inputs are derived from past observed contacts and are position proxies.",
        "Conditional analysis uses timed, typed contacts in retained Fine rallies.",
        "Prespecified group split is disjoint by unordered player pair. A player can appear with other opponents.",
        "Contact-based movement demand is a predictive proxy for this annotation and cannot identify physiological fatigue.",
    ]
    metrics = "development_metrics.csv; development_paired_intervals.csv; development_predictions.parquet"
    if confirmation is not None:
        command += (
            f" && python {script} confirm --output {target}"
            f" --freeze-sha256 {common.file_digest(out / 'selection_frozen.json')}"
        )
        metrics += "; confirmation/metrics.csv; confirmation/paired_intervals.csv; confirmation/gate.json"
    else:
        limitations.append("The fresh Fine confirmation outcomes remained sealed after the development gate.")
    outputs = [
        common.file_record(path, artifacts) for path in sorted(artifacts.iterdir())
        if path.is_file() and not path.name.startswith(".")
    ]
    if confirmation is not None:
        outputs.extend(
            {**common.file_record(path, confirmation), "path": f"confirmation/{path.name}"}
            for path in sorted(confirmation.iterdir()) if path.is_file()
        )
    return {
        "schema_version": 1, "run_id": out.name, "status": "completed",
        "code_commit": frozen["code_commit"], "command": command, "seed": common.SEED,
        "reproduction": "Use a new output directory and pass the SHA256 printed by its own development stage.",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl"
            )},
        },
        "inputs": list({(item["path"], item["sha256"]): item for item in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"), "metrics": metrics,
        "outputs": outputs, "limitations": limitations,
        "split": "Fine contact annotations grouped by unordered player dyad; "
                 "registered novelty/old-dyad allocation, then 13 validation and 24 confirmation dyads.",
    }


def develop(out):
    from fine_data import load_finebadminton
    from zone_features import (
        ABLATIONS, BILATERAL_ACTOR_PREFIX, BILATERAL_MODELS, BILATERAL_RECEIVER_PREFIX,
        CANDIDATES, MEMORY_MODELS, PREDICTOR_COLUMNS, fit_features, valid_feature_rows,
    )

    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    if len(CANDIDATES) != 10 or len(set(CANDIDATES)) != 10:
        raise ValueError("Expected the ten registered Fine movement hypotheses")
    code_commit, sources = source_version()
    raw = load_finebadminton(split_names=("train", "validation"))
    inputs = shared.input_records(raw)
    strokes = normalized_events(raw)
    check_group_splits(strokes, ("train", "validation"))
    train = strokes.loc[strokes["split"] == "train"]
    val = strokes.loc[strokes["split"] == "validation"]
    if (train["group_id"].nunique(), val["group_id"].nunique()) != (TRAIN_DYADS, VALIDATION_DYADS):
        raise ValueError("Unexpected number of predeclared development dyads")
    train_x = train.loc[:, list(PREDICTOR_COLUMNS)]
    val_x = val.loc[:, list(PREDICTOR_COLUMNS)]
    train_rows, train_coverage = cohort(train, valid_feature_rows(train_x), "train")
    val_rows, val_coverage = cohort(val, valid_feature_rows(val_x), "validation")
    transformer = fit_features(train_x)
    names = (*ACTIVE_CONTROLS, *CANDIDATES)
    wanted = tuple(model for model in names if model != "C9_ridge")
    train_blocks = transformer.transform(train_x, models=wanted)
    val_blocks = transformer.transform(val_x, models=wanted)
    train_outcomes = train_rows["event"].to_numpy()

    def fit_one(name, blocks):
        features = feature_rows(blocks, name, train_rows, train_x)
        if name == "C9":
            return fit_c9(features, train_outcomes)
        if name in BILATERAL_MODELS:
            return common.fit_bilateral(
                features, train_outcomes, (BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX)
            )
        return common.fit_model(features, train_outcomes)

    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        with ThreadPoolExecutor(max_workers=3) as workers:
            models = dict(zip(names, workers.map(lambda name: fit_one(name, train_blocks),
                                                 names), strict=True))
    predicted = predict_all(models, val_blocks, val_rows, val_x)
    metrics, _, _, _ = common.summarize("validation", val_rows, predicted)
    order = {name: index for index, name in enumerate(CANDIDATES)}
    ranked = sorted(
        (row for row in metrics if row["model"] in order),
        key=lambda row: (row["nll"], row["brier"], order[row["model"]]),
    )
    selected = ranked[0]["model"]
    rank_by_model = {row["model"]: rank for rank, row in enumerate(ranked, 1)}
    ablation = ABLATIONS.get(selected)
    if ablation is not None and ablation not in models:
        train_ablation = transformer.transform(train_x, models=(ablation,))
        val_ablation = transformer.transform(val_x, models=(ablation,))
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("error", ConvergenceWarning)
            models[ablation] = fit_one(ablation, train_ablation)
        predicted.update(predict_all({ablation: models[ablation]}, val_ablation, val_rows, val_x))
    tables, losses, predictions = summarize("validation", val_rows, predicted)
    for row in tables["metrics"]:
        if row["model"] in rank_by_model:
            row["candidate_rank"] = rank_by_model[row["model"]]
    tables["metrics"].sort(key=lambda row: row.get("candidate_rank", len(CANDIDATES) + 1))
    intervals, dyads = comparisons("validation", val_rows, losses, selected, ablation, CANDIDATES)
    gates = primary_gates(intervals, selected)
    frozen_names = tuple(name for name in dict.fromkeys((*ACTIVE_CONTROLS, selected, ablation))
                         if name is not None)
    frozen = {
        "schema_version": 1, "frozen_at_utc": common.utc_now(), "code_commit": code_commit,
        "source": sources, "development_inputs": inputs,
        "development_groups": sorted(strokes["group_id"].astype(str).unique().tolist()),
        "selected": selected, "ablation": ablation, "selected_has_memory": selected in MEMORY_MODELS,
        "candidate_order": list(CANDIDATES), "event_order": list(common.EVENTS),
        "inverse_ridge_penalty": common.INVERSE_PENALTY, "feature_transform": transformer.to_state(),
        "development_gate": {"comparisons": gates, "met": all(row["met"] for row in gates.values())},
        "models": {name: models[name] for name in frozen_names},
    }
    tables.update(paired_intervals=intervals, paired_dyads=dyads,
                  split_manifest=split_rows(strokes), coverage=[*train_coverage, *val_coverage])
    tables.update(sensitivities("validation", val_rows, predicted, losses, selected, ablation, CANDIDATES))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fine-develop-", dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.mkdir()
        for name, rows in tables.items():
            common.save_csv(staged / f"development_{name}.csv", rows)
        predictions.to_parquet(staged / "development_predictions.parquet", index=False)
        common.write_json(staged / "selection_frozen.json", frozen)
        if not frozen["development_gate"]["met"]:
            common.write_json(staged / "RUN.json", write_run_manifest(out, staged, frozen, inputs))
        staged.rename(out)
    print(json.dumps({
        "selected": selected, "development_gate": frozen["development_gate"],
        "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
    }))


def score_frozen(out, frozen):
    from fine_data import load_finebadminton
    from zone_features import FeatureTransformer, PREDICTOR_COLUMNS, valid_feature_rows

    raw = load_finebadminton(split_names=("test",))
    inputs = shared.input_records(raw)
    expected_inputs = {item["path"]: item["sha256"] for item in frozen["development_inputs"]}
    if any(expected_inputs.get(item["path"]) not in (None, item["sha256"]) for item in inputs):
        raise ValueError("Fine source was modified after selection")
    strokes = normalized_events(raw)
    check_group_splits(strokes, ("test",))
    if set(strokes["group_id"].astype(str)) & set(frozen["development_groups"]):
        raise ValueError("A held-out Fine dyad overlaps a development dyad")
    if strokes["group_id"].nunique() != FRESH_DYADS:
        raise ValueError(f"Expected {FRESH_DYADS} predeclared held-out dyads")
    predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)]
    rows, coverage = cohort(strokes, valid_feature_rows(predictors), "fine_fresh")
    models = frozen["models"]
    estimator = FeatureTransformer.from_state(frozen["feature_transform"])
    wanted = tuple(name for name in models if name != "C9_ridge")
    blocks = estimator.transform(predictors, models=wanted)
    predicted = predict_all(models, blocks, rows, predictors)
    tables, losses, predictions = summarize("fine_fresh", rows, predicted)
    selected, ablation = frozen["selected"], frozen["ablation"]
    intervals, dyads = comparisons("fine_fresh", rows, losses, selected, ablation,
                                  upper_quantile=FRESH_UPPER_QUANTILE)
    groups = primary_gates(intervals, selected)
    extension = [
        {**row, "met": common.clears_gate(row)} for row in intervals
        if row["model"] == selected and row["reference"] in {"G9", ablation} and row["metric"] == "nll"
    ]
    passed = all(row["met"] for row in groups.values())
    acute_superiority = any(row["reference"] == "G9" and row["met"] for row in extension)
    gate = {
        "selected": selected, "selection_sha256": common.file_digest(out / "selection_frozen.json"),
        "primary_comparisons": groups, "all_prespecified_comparisons_met": passed,
        "superiority_delta_minimum_nll": common.MIN_IMPROVEMENT,
        "g9_noninferiority_margin": G9_NONINFERIORITY_MARGIN,
        "paired_upper_quantile": FRESH_UPPER_QUANTILE,
        "secondary_g9_and_matched_ablations": extension,
        "incremental_movement_prediction_supported": passed and acute_superiority,
        "incremental_memory_prediction_supported": (
            passed and acute_superiority and frozen["selected_has_memory"] and
            any(row["reference"] == ablation and row["met"] for row in extension)
        ),
        "completed_at_utc": common.utc_now(),
    }
    tables.update(coverage=coverage, split_manifest=split_rows(strokes),
                  paired_intervals=intervals, paired_dyads=dyads)
    tables.update(sensitivities("fine_fresh", rows, predicted, losses, selected, ablation))
    return tables, predictions, gate, inputs


def confirm(out, sha):
    freeze = out / "selection_frozen.json"
    if common.file_digest(freeze) != sha:
        raise ValueError("Confirmation requires the development freeze SHA256")
    frozen = json.loads(freeze.read_text(encoding="utf-8"))
    if not frozen["development_gate"]["met"]:
        raise ValueError("Development gate failed; Fine confirmation outcomes remain sealed")
    if (out / "RUN.json").exists() or (out / "confirmation").exists():
        raise FileExistsError(f"Confirmation already saved at {out}")
    _, sources = source_version()
    if sources != frozen["source"]:
        raise ValueError("Contact-zone evaluation source changed after selection")
    with TemporaryDirectory(prefix=".fine-confirm-", dir=out.parent) as temporary:
        staged = Path(temporary) / "confirmation"
        staged.mkdir()
        lock = out / ".confirmation-lock"
        with lock.open("x", encoding="ascii") as stream:
            stream.write(common.utc_now())
        try:
            if (out / "RUN.json").exists() or (out / "confirmation").exists():
                raise FileExistsError(f"Confirmation already saved at {out}")
            tables, predictions, gate, inputs = score_frozen(out, frozen)
            for name, rows in tables.items():
                common.save_csv(staged / f"{name}.csv", rows)
            predictions.to_parquet(staged / "predictions.parquet", index=False)
            common.write_json(staged / "gate.json", gate)
            report = write_run_manifest(
                out, out, frozen, [*frozen["development_inputs"], *inputs], confirmation=staged
            )
            manifest = Path(temporary) / "RUN.json"
            common.write_json(manifest, report)
            staged.rename(out / "confirmation")
            manifest.rename(out / "RUN.json")
        finally:
            lock.unlink()
    print(json.dumps(gate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    development = modes.add_parser("develop")
    confirmation = modes.add_parser("confirm")
    confirmation.add_argument("--freeze-sha256", required=True)
    for mode in (development, confirmation):
        mode.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    else:
        confirm(args.output.resolve(), args.freeze_sha256)


if __name__ == "__main__":
    main()
