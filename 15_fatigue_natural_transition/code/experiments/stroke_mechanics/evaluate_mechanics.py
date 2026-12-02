"""Develop and freeze predictive models using observed stroke mechanics."""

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
sys.path.insert(0, str(SOURCE.parent / "contact_offset"))
from contact_offset import evaluate_offset as offset  # noqa: E402

zone = offset.zone
common = offset.common
ROOT, TOPIC = offset.ROOT, offset.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-stroke-mechanics-comparison"
PRIMARY_ANCHOR = "C9_ridge"
RELATIVE_MINIMUM = .02
FRESH_UPPER_QUANTILE = .9984375
DIRECT_TAG_MODELS = ("swing_form", "incoming_profile")
WORKLOAD_PROXY_MODELS = ("repeated_attack", "between_rally_work")


def effect_gate(comparison, reference_nll, *, relative_minimum=0.0):
    """Both improvement scales and the paired upper bound must pass."""
    if not np.isfinite(reference_nll) or reference_nll <= 0:
        raise ValueError("Relative improvement requires positive finite reference NLL")
    relative = -comparison["delta"] / reference_nll
    return {
        **comparison, "reference_nll": float(reference_nll), "relative_improvement": float(relative),
        "relative_minimum": relative_minimum,
        "absolute_minimum": common.MIN_IMPROVEMENT,
        "met": common.clears_gate(comparison) and relative >= relative_minimum,
    }


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    own = common.text_path(SOURCE)
    imported = [
        "contact_offset/evaluate_offset.py", "contact_offset/offset_features.py",
        "contact_zone/build_fine_cohort.py",
        "contact_zone/evaluate_contact_zone.py", "contact_zone/fine_data.py",
        "contact_zone/fetch_finebadminton.py", "contact_zone/zone_features.py", "contact_zone/shuttle_contacts.py",
        "contact_zone/finebadminton_cohort.csv", "contact_zone/finebadminton_aliases.json",
        "contact_zone/PROTOCOL.md", "portable_end/evaluate_portable.py", "movement_end/evaluate.py",
        "movement_end/data.py",
    ]
    shared_paths = [common.text_path(SOURCE.parent / relative) for relative in imported]
    required = {f"{own}/{name}" for name in (
        "PROTOCOL.md", "evaluate_mechanics.py", "mechanics_data.py", "mechanics_features.py"
    )} | set(shared_paths)
    tracked = git("ls-files", "--", own, *shared_paths).splitlines()
    if not required.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", own, *shared_paths
    ):
        raise ValueError("Commit the mechanics protocol and source before scoring")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / path) for path in tracked]


def control_names():
    from mechanics_features import CONTROL, DIAGNOSTIC_CONTROLS, NATIVE_CONTROL

    return ("C9", PRIMARY_ANCHOR, CONTROL, NATIVE_CONTROL, *DIAGNOSTIC_CONTROLS)


def paired_tables(name, rows, losses, selected, ablation, *, candidates=(), quantile=.975):
    from mechanics_features import CONTROL

    pairs = [(selected, name) for name in control_names() if name in losses]
    if ablation is not None and ablation not in control_names() and ablation != selected:
        pairs.extend(((selected, ablation), (ablation, PRIMARY_ANCHOR)))
    pairs.extend(
        (candidate, reference)
        for candidate in candidates
        for reference in ("C9", PRIMARY_ANCHOR, CONTROL)
    )
    intervals, dyads = [], []
    for model, reference in dict.fromkeys(pairs):
        summary, ledger = zone.compare_dyads(
            name, rows, losses, model, reference, upper_quantile=quantile,
        )
        intervals.extend(summary)
        dyads.extend(ledger)
    return intervals, dyads


def primary_gates(intervals, metrics, selected):
    from mechanics_features import CONTROL

    rows = {row["reference"]: row for row in intervals
            if row["model"] == selected and row["metric"] == "nll"}
    baseline_nll = {row["model"]: row["nll"] for row in metrics}
    availability = rows[CONTROL]
    return {
        "C9": effect_gate(rows["C9"], baseline_nll["C9"]),
        PRIMARY_ANCHOR: effect_gate(
            rows[PRIMARY_ANCHOR], baseline_nll[PRIMARY_ANCHOR], relative_minimum=RELATIVE_MINIMUM,
        ),
        CONTROL: {
            **availability, "met": zone.passes_acute_guard(availability),
        },
    }


def descriptive_checks(name, strokes, rows, probabilities, selected, ablation, candidates=()):
    """Hold the fitted distributions fixed while describing annotation support."""
    subsets = {}
    if "rally_label_verified" in rows:
        subsets["verified_terminal_rally"] = rows["rally_label_verified"].astype(bool)
    flags = ("native_swing_available", "prior_flight_available")
    for column in flags:
        if column in rows:
            available = rows[column].astype(bool)
            subsets[f"{column}_yes"] = available
            subsets[f"{column}_no"] = ~available
    if set(flags).issubset(rows.columns):
        subsets["both_tag_groups_available"] = rows[list(flags)].astype(bool).all(axis=1)
    ordered = strokes.sort_values(common.KEYS)
    incoming = ordered.groupby(common.KEYS[:-1], sort=False)["time"].diff().reindex(rows.index)
    subsets.update(
        incoming_gap_below_half_second=incoming.lt(.5),
        incoming_gap_half_to_one_second=incoming.ge(.5) & incoming.lt(1.0),
        incoming_gap_one_second_or_more=incoming.ge(1.0),
    )
    support, metrics, classes, paired = [], [], [], []
    for label, mask in subsets.items():
        cohort = f"{name}_{label}"
        part = rows.loc[mask]
        n_groups = part["group_id"].nunique()
        support.append({
            "cohort": cohort, "source_cohort": name, "strokes": len(part), "dyads": n_groups,
            **{event: int(part["event"].eq(event).sum()) for event in common.EVENTS},
        })
        if part.empty:
            continue
        values, detail, losses, _ = common.summarize(
            cohort, part, {model: probability[mask.to_numpy()] for model, probability in probabilities.items()}
        )
        metrics.extend({**row, "dyads": n_groups} for row in values)
        classes.extend(detail)
        if label in ("verified_terminal_rally", "both_tag_groups_available") and n_groups >= 2:
            comparison, _ = paired_tables(
                cohort, part, losses, selected, ablation, candidates=candidates
            )
            paired.extend(comparison)
    return {
        name: table for name, table in {
            "annotation_support": support, "annotation_sensitivity_metrics": metrics,
            "annotation_sensitivity_per_class": classes,
            "annotation_sensitivity_paired_intervals": paired,
        }.items() if table
    }


def save_run_manifest(out, artifacts, frozen, inputs, confirmation=None):
    script = shlex.quote(common.text_path(Path(__file__)))
    output = shlex.quote(common.text_path(out))
    command = f"python {script} develop --output {output}"
    metrics = (
        "development_metrics.csv; development_paired_intervals.csv; "
        "development_annotation_support.csv; anchor_crossfit_groups.csv"
    )
    limitations = [
        "Fine confirmation measures dyad transport with shared individual athletes possible.",
        "Mechanical categories are observational annotations of the stroke and previous flight.",
        "Annotation support metrics distinguish coding availability, native subtypes and physical hypotheses.",
        "Use of the same Fine validation cohort connects model development across study rounds.",
    ]
    outputs = [
        common.file_record(path, artifacts) for path in sorted(artifacts.iterdir())
        if path.is_file() and not path.name.startswith(".")
    ]
    if confirmation is None:
        limitations.append("The preregistered development gate kept the fresh Fine dyads unscored.")
    else:
        command += (
            f" && python {script} confirm --output {output}"
            f" --freeze-sha256 {common.file_digest(out / 'selection_frozen.json')}"
        )
        metrics += "; confirmation/metrics.csv; confirmation/paired_intervals.csv; confirmation/gate.json"
        outputs.extend(
            {**common.file_record(path, confirmation), "path": f"confirmation/{path.name}"}
            for path in sorted(confirmation.iterdir()) if path.is_file()
        )
    return {
        "schema_version": 1, "run_id": out.name, "status": "completed",
        "code_commit": frozen["code_commit"], "command": command, "seed": common.SEED,
        "reproduction": "Use a new output directory and pass the SHA256 from its develop invocation.",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl"
            )},
        },
        "inputs": list({(item["path"], item["sha256"]): item for item in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"), "metrics": metrics,
        "outputs": outputs, "limitations": limitations,
        "split": "Same Fine dyads as prior registrations: 30 train, 13 validation, 24 fresh test; "
                 "five whole-dyad training anchor folds.",
    }


def fit_registered(name, features, outcomes, anchor):
    from mechanics_features import BILATERAL_COLUMNS

    if name in BILATERAL_COLUMNS:
        actor_columns, receiver_columns = BILATERAL_COLUMNS[name]
        return offset.fit_bilateral_offset(features, outcomes, anchor, actor_columns, receiver_columns)
    return offset.fit_offset(features, outcomes, anchor)


def predict_frozen(frozen, predictors, rows, *, only=None):
    from mechanics_features import FeatureTransformer

    names = tuple(frozen["models"]) if only is None else tuple(only)
    zone_transform = offset.zone_features.FeatureTransformer.from_state(frozen["zone_transform"])
    original = zone_transform.transform(predictors, models=("C9",))
    c9 = common.blocked_features(original, "C9", rows, predictors.index)
    anchor = common.predict(frozen["models"][PRIMARY_ANCHOR], zone.c9_ridge_features(c9))
    probabilities = {}
    if PRIMARY_ANCHOR in names:
        probabilities[PRIMARY_ANCHOR] = anchor
    if "C9" in names:
        probabilities["C9"] = zone.predict_c9(frozen["models"]["C9"], c9)
    added = tuple(name for name in names if name not in ("C9", PRIMARY_ANCHOR))
    if added:
        transformer = FeatureTransformer.from_state(frozen["feature_transform"])
        blocks = transformer.transform(predictors, models=added)
        for name in added:
            matrix = common.blocked_features(blocks, name, rows, predictors.index)
            fitted = frozen["models"][name]
            probabilities[name] = offset.predict_offset(fitted, matrix, anchor)
    return probabilities


def develop(out):
    from mechanics_data import load_fine_mechanics
    from mechanics_features import ABLATIONS, CANDIDATES, PREDICTOR_COLUMNS, fit_features

    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    controls = control_names()
    if len(CANDIDATES) != 10 or len(set(CANDIDATES)) != 10 or set(CANDIDATES) & set(controls):
        raise ValueError("Expected ten registered stroke mechanics hypotheses")
    code_commit, sources = source_version()
    raw = load_fine_mechanics(split_names=("train", "validation"))
    inputs = zone.shared.input_records(raw)
    strokes = zone.normalized_events(raw)
    zone.check_group_splits(strokes, ("train", "validation"))
    train = strokes.loc[strokes["split"] == "train"]
    validation = strokes.loc[strokes["split"] == "validation"]
    if (train["group_id"].nunique(), validation["group_id"].nunique()) != (
        zone.TRAIN_DYADS, zone.VALIDATION_DYADS
    ):
        raise ValueError("The registered Fine development dyads changed")
    train_x = train.loc[:, list(PREDICTOR_COLUMNS)]
    val_x = validation.loc[:, list(PREDICTOR_COLUMNS)]
    train_rows, train_coverage = zone.cohort(train, offset.zone_features.valid_feature_rows(train_x), "train")
    val_rows, val_coverage = zone.cohort(validation, offset.zone_features.valid_feature_rows(val_x), "validation")
    outcomes = train_rows["event"].to_numpy()
    zone_transform = offset.zone_features.fit_features(train_x)
    original = zone_transform.transform(train_x, models=("C9",))
    c9 = common.blocked_features(original, "C9", train_rows, train_x.index)
    anchor, anchor_oof, anchor_audit = offset.fit_anchor_crossfit(c9, outcomes, train_rows["group_id"])
    _, folds = offset.assign_folds(train["group_id"])
    feature_transform = fit_features(
        train_x, groups=train["group_id"],
        group_folds={row["group_id"]: row["anchor_fold"] for row in folds},
    )
    registered = (*controls[2:], *CANDIDATES)
    train_blocks = feature_transform.transform(train_x, models=registered, crossfit=True)

    def fit(name, blocks):
        values = common.blocked_features(blocks, name, train_rows, train_x.index)
        return fit_registered(name, values, outcomes, anchor_oof)

    with warnings.catch_warnings(), threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as workers:
        warnings.simplefilter("error", ConvergenceWarning)
        fits = dict(zip(registered, workers.map(lambda name: fit(name, train_blocks), registered), strict=True))
    state = {
        "schema_version": 1, "frozen_at_utc": common.utc_now(), "code_commit": code_commit,
        "source": sources, "development_inputs": inputs,
        "development_groups": sorted(strokes["group_id"].astype(str).unique().tolist()),
        "models": {"C9": zone.fit_c9(c9, outcomes), PRIMARY_ANCHOR: anchor, **fits},
        "zone_transform": zone_transform.to_state(), "feature_transform": feature_transform.to_state(),
        "event_order": list(common.EVENTS), "candidate_order": list(CANDIDATES),
        "anchor_inverse_ridge_penalty": common.INVERSE_PENALTY,
        "offset_ridge_penalty": offset.OFFSET_PENALTY, "anchor_fold_seed": offset.FOLD_SEED,
    }
    probabilities = predict_frozen(state, val_x, val_rows)
    individual, _, _, _ = common.summarize("validation", val_rows, probabilities)
    order = {name: index for index, name in enumerate(CANDIDATES)}
    ranks = sorted(
        (row for row in individual if row["model"] in order),
        key=lambda row: (row["nll"], row["brier"], order[row["model"]]),
    )
    selected = ranks[0]["model"]
    rank_by_model = {row["model"]: index for index, row in enumerate(ranks, 1)}
    ablation = ABLATIONS.get(selected)
    if ablation is not None and ablation not in state["models"]:
        submodel = feature_transform.transform(train_x, models=(ablation,), crossfit=True)
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("error", ConvergenceWarning)
            state["models"][ablation] = fit(ablation, submodel)
        probabilities.update(predict_frozen(state, val_x, val_rows, only=(ablation,)))
    tables, losses, scored = zone.summarize("validation", val_rows, probabilities)
    for row in tables["metrics"]:
        if row["model"] in rank_by_model:
            row["candidate_rank"] = rank_by_model[row["model"]]
    tables["metrics"].sort(key=lambda row: row.get("candidate_rank", 1 + len(CANDIDATES)))
    intervals, by_dyad = paired_tables(
        "validation", val_rows, losses, selected, ablation, candidates=CANDIDATES,
    )
    primary = primary_gates(intervals, tables["metrics"], selected)
    frozen_names = tuple(name for name in dict.fromkeys((*controls, selected, ablation)) if name is not None)
    state.update(
        selected=selected, ablation=ablation, models={name: state["models"][name] for name in frozen_names},
        selected_uses_direct_tags=selected in DIRECT_TAG_MODELS,
        selected_uses_workload_proxy=selected in WORKLOAD_PROXY_MODELS,
        development_gate={"comparisons": primary, "met": all(item["met"] for item in primary.values())},
    )
    tables.update(
        coverage=[*train_coverage, *val_coverage], split_manifest=zone.split_rows(strokes),
        paired_intervals=intervals, paired_dyads=by_dyad,
    )
    tables.update(descriptive_checks("validation", validation, val_rows, probabilities, selected, ablation, CANDIDATES))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mechanics-develop-", dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.mkdir()
        for name, rows in tables.items():
            common.save_csv(staged / f"development_{name}.csv", rows)
        common.save_csv(staged / "anchor_crossfit_groups.csv", anchor_audit)
        scored.to_parquet(staged / "development_predictions.parquet", index=False)
        common.write_json(staged / "selection_frozen.json", state)
        if not state["development_gate"]["met"]:
            common.write_json(staged / "RUN.json", save_run_manifest(out, staged, state, inputs))
        staged.rename(out)
    print(json.dumps({
        "selected": selected, "development_gate": state["development_gate"],
        "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
    }))


def score_frozen(out, state):
    from mechanics_data import load_fine_mechanics
    from mechanics_features import CONTROL, DIAGNOSTIC_CONTROLS, NATIVE_CONTROL, PREDICTOR_COLUMNS

    raw = load_fine_mechanics(split_names=("test",))
    inputs = zone.shared.input_records(raw)
    expected = {item["path"]: item["sha256"] for item in state["development_inputs"]}
    if any(expected.get(item["path"]) not in (None, item["sha256"]) for item in inputs):
        raise ValueError("Fine input changed after the development freeze")
    strokes = zone.normalized_events(raw)
    zone.check_group_splits(strokes, ("test",))
    if set(strokes["group_id"].astype(str)) & set(state["development_groups"]):
        raise ValueError("A fresh dyad overlaps development")
    if strokes["group_id"].nunique() != zone.FRESH_DYADS:
        raise ValueError(f"Expected {zone.FRESH_DYADS} registered Fine confirmation dyads")
    predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)]
    rows, coverage = zone.cohort(strokes, offset.zone_features.valid_feature_rows(predictors), "fine_fresh")
    selected, ablation = state["selected"], state["ablation"]
    names = tuple(
        model for model in state["models"]
        if model not in DIAGNOSTIC_CONTROLS or model == ablation
    )
    probabilities = predict_frozen(state, predictors, rows, only=names)
    tables, losses, scored = zone.summarize("fine_fresh", rows, probabilities)
    intervals, by_dyad = paired_tables(
        "fine_fresh", rows, losses, selected, ablation, quantile=FRESH_UPPER_QUANTILE,
    )
    primary = primary_gates(intervals, tables["metrics"], selected)
    diagnostic = {
        row["reference"]: {**row, "met": common.clears_gate(row)}
        for row in intervals if row["model"] == selected and row["metric"] == "nll"
        and row["reference"] in {CONTROL, NATIVE_CONTROL, ablation}
    }
    adoption = all(row["met"] for row in primary.values())
    additional_observed_terms = (
        adoption and diagnostic.get(CONTROL, {}).get("met", False)
        and diagnostic.get(ablation, {}).get("met", False)
    )
    gate = {
        "selected": selected, "selection_sha256": common.file_digest(out / "selection_frozen.json"),
        "primary_comparisons": primary, "all_prespecified_comparisons_met": adoption,
        "relative_minimum_vs_C9_ridge": RELATIVE_MINIMUM,
        "paired_upper_quantile": FRESH_UPPER_QUANTILE, "diagnostic_comparisons": diagnostic,
        "additional_prediction_above_saturated_tags_supported": (
            adoption and diagnostic.get(NATIVE_CONTROL, {}).get("met", False)
        ),
        "additional_prediction_above_mechanism_ablation_supported": (
            adoption and diagnostic.get(ablation, {}).get("met", False)
        ),
        "additional_tag_content_supported": additional_observed_terms and state["selected_uses_direct_tags"],
        "additional_mechanics_supported": additional_observed_terms and not state["selected_uses_direct_tags"],
        "additional_workload_proxy_supported": additional_observed_terms and state["selected_uses_workload_proxy"],
        "completed_at_utc": common.utc_now(),
    }
    tables.update(
        coverage=coverage, split_manifest=zone.split_rows(strokes),
        paired_intervals=intervals, paired_dyads=by_dyad,
    )
    tables.update(descriptive_checks("fine_fresh", strokes, rows, probabilities, selected, ablation))
    return tables, scored, gate, inputs


def confirm(out, expected_sha):
    checkpoint = out / "selection_frozen.json"
    if common.file_digest(checkpoint) != expected_sha:
        raise ValueError("Confirmation requires the development freeze SHA256")
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    if not state["development_gate"]["met"]:
        raise ValueError("Development gate failed; Fine confirmation outcomes remain sealed")
    _, sources = source_version()
    if state["source"] != sources:
        raise ValueError("Mechanics source changed after selection")
    report = out / "RUN.json"
    if report.exists() or (out / "confirmation").exists():
        raise FileExistsError(f"Confirmation already saved at {out}")
    with TemporaryDirectory(prefix=".mechanics-confirm-", dir=out.parent) as temporary:
        staged = Path(temporary) / "confirmation"
        staged.mkdir()
        lock = out / ".confirmation-lock"
        with lock.open("x", encoding="ascii") as stream:
            stream.write(common.utc_now())
        try:
            if report.exists() or (out / "confirmation").exists():
                raise FileExistsError(f"Confirmation already saved at {out}")
            tables, scored, gate, inputs = score_frozen(out, state)
            for name, values in tables.items():
                common.save_csv(staged / f"{name}.csv", values)
            scored.to_parquet(staged / "predictions.parquet", index=False)
            common.write_json(staged / "gate.json", gate)
            manifest = save_run_manifest(out, out, state, [*state["development_inputs"], *inputs], staged)
            staged_manifest = Path(temporary) / "RUN.json"
            common.write_json(staged_manifest, manifest)
            staged.rename(out / "confirmation")
            staged_manifest.rename(report)
        finally:
            lock.unlink()
    print(json.dumps(gate))


def predict_file(checkpoint, source, out, model):
    from mechanics_features import PREDICTOR_COLUMNS

    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    model = state["selected"] if model is None else model
    if model not in state["models"]:
        raise ValueError(f"Model is not in the checkpoint: {model}")
    predictors = pd.read_parquet(source, columns=list(PREDICTOR_COLUMNS))
    if not predictors.index.is_unique or predictors.duplicated(common.KEYS).any():
        raise ValueError("Deployment contacts must be unique")
    mask = offset.zone_features.valid_feature_rows(predictors)
    if not mask.any():
        raise ValueError("No eligible four-contact prefixes in the prediction file")
    rows = predictors.loc[mask]
    predicted = predict_frozen(state, predictors, rows, only=(model,))[model]
    keys = rows[common.KEYS].copy()
    for suffix, probability in zip(common.PROBABILITY_SUFFIXES, predicted.T, strict=True):
        keys[f"p_{suffix}"] = probability
    keys.attrs.clear()
    with out.open("xb") as stream:
        keys.to_parquet(stream, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    develop_stage = stages.add_parser("develop")
    confirm_stage = stages.add_parser("confirm")
    confirm_stage.add_argument("--freeze-sha256", required=True)
    inference = stages.add_parser("predict")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--input", type=Path, required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--model")
    for stage in (develop_stage, confirm_stage):
        stage.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    elif args.stage == "confirm":
        confirm(args.output.resolve(), args.freeze_sha256)
    else:
        predict_file(args.checkpoint, args.input, args.output, args.model)


if __name__ == "__main__":
    main()
