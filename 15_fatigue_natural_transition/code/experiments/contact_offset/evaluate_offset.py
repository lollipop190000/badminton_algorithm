"""Fit, freeze and score movement residuals around the fixed C9 ridge anchor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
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
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent))
sys.path.insert(0, str(SOURCE.parent / "contact_zone"))
from contact_zone import evaluate_contact_zone as zone  # noqa: E402
from contact_zone import fine_data, zone_features  # noqa: E402

common = zone.common
ROOT, TOPIC = zone.ROOT, zone.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-contact-offset-comparison"
ANCHOR = "C9_ridge"
CONTROLS = ("C9", ANCHOR, "G9", "O_time")
FRESH_UPPER_QUANTILE = 0.996875
OFFSET_PENALTY = 4.0
ANCHOR_FOLDS = 5
FOLD_SEED = "r30-fine-offset-fold-v1|"
MODEL_SCHEMA = 1
DOSE_PROXY_MODELS = ("direction_repetition", "dual_recovery", "bilateral_residual")


def assign_folds(groups):
    """Sort training group IDs by a fixed hash and deal them round-robin."""
    groups = np.asarray(groups)
    if pd.isna(groups).any():
        raise ValueError("Expected one known training group per contact")
    groups = groups.astype(str)
    ordered = sorted(
        set(groups), key=lambda group: (sha256((FOLD_SEED + group).encode("utf-8")).hexdigest(), group)
    )
    folds = min(ANCHOR_FOLDS, len(ordered))
    if folds < 2:
        raise ValueError("Cross-fitting requires multiple training groups")
    assignment = {group: index % folds for index, group in enumerate(ordered)}
    row_fold = np.array([assignment[group] for group in groups])
    audit = [
        {
            "group_id": group, "anchor_fold": assignment[group],
            "group_strokes": int((groups == group).sum()),
            "fold_training_groups": len(ordered) - sum(other == assignment[group] for other in assignment.values()),
        }
        for group in ordered
    ]
    return row_fold, audit


def fit_anchor_crossfit(c9_features, outcomes, groups):
    """Use whole-group holdout predictions for the residual fitting offset."""
    if len(groups) != len(outcomes) or len(groups) != len(c9_features):
        raise ValueError("Expected one group and outcome per contact")
    row_fold, audit = assign_folds(groups)
    outcomes = np.asarray(outcomes)
    matrix = zone.c9_ridge_features(c9_features)
    oof = np.empty((len(matrix), len(common.EVENTS)))
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for fold in np.unique(row_fold):
            held = row_fold == fold
            anchor = common.fit_model(matrix.loc[~held], outcomes[~held])
            oof[held] = common.predict(anchor, matrix.loc[held])
        deployed = common.fit_model(matrix, outcomes)
    return deployed, oof, audit


def anchor_log_probability(probabilities, n, k):
    anchor = np.asarray(probabilities, dtype=float)
    if (
        anchor.shape != (n, k) or not np.isfinite(anchor).all()
        or (anchor < 0).any() or (anchor > 1).any()
        or not np.allclose(anchor.sum(axis=1), 1, atol=2e-6, rtol=0)
    ):
        raise ValueError("Anchor must supply a probability vector for every contact")
    return np.log(np.maximum(anchor, common.PROBABILITY_FLOOR))


def fit_residual(features, event_index, anchor, *, scale_from=None):
    """Estimate a zero-intercept ridge adjustment. The last event is the reference."""
    values = features.to_numpy(dtype=float)
    if not features.columns.is_unique or not len(features.columns) or not np.isfinite(values).all():
        raise ValueError("Residual predictors must be named, unique and finite")
    event_index = np.asarray(event_index, dtype=int)
    if not len(values):
        raise ValueError("Cannot fit a residual without training contacts")
    n, k = np.asarray(anchor).shape
    if event_index.shape != (len(values),) or not ((0 <= event_index) & (event_index < k)).all():
        raise ValueError("Expected one recognized event per residual fitting contact")
    logits = anchor_log_probability(anchor, len(values), k)
    target = np.eye(k)[event_index]
    standardization = values if scale_from is None else scale_from.to_numpy(dtype=float)
    scaler = StandardScaler().fit(standardization)
    scaled = scaler.transform(values)
    shape = (scaled.shape[1], k - 1)
    row = np.arange(n)

    def loss(params):
        coefficient = params.reshape(shape)
        adjusted = logits.copy()
        adjusted[:, :-1] += scaled @ coefficient
        log_norm = logsumexp(adjusted, axis=1)
        nll = (log_norm - adjusted[row, event_index]).mean()
        probability = np.exp(adjusted - log_norm[:, None])
        penalty = OFFSET_PENALTY / n
        derivative = scaled.T @ (probability[:, :-1] - target[:, :-1]) / n + penalty * coefficient
        return nll + 0.5 * penalty * np.dot(params, params), derivative.ravel()

    result = minimize(
        loss, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
        options={"maxiter": 1200, "ftol": 1e-13, "gtol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Offset optimization did not converge: {result.message}")
    return {
        "likelihood": "anchored_ridge", "columns": features.columns.tolist(), "num_outcomes": k,
        "center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "coefficient": result.x.reshape(shape).tolist(), "iterations": int(result.nit),
        "penalty": OFFSET_PENALTY,
    }


def fit_offset(features, outcomes, anchor):
    """Fit ordered L/W logit adjustments, keeping C as the reference."""
    index = pd.Series(outcomes).map(dict(zip(common.EVENTS, range(len(common.EVENTS))))).to_numpy()
    if not np.isfinite(index).all():
        raise ValueError("Offset fit received an unknown event")
    anchor_log_probability(anchor, len(features), len(common.EVENTS))
    return fit_residual(features, index, anchor)


def predict_residual(model, features, anchor):
    values = features.loc[:, model["columns"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite inference features on the shared cohort")
    matrix = (values - model["center"]) / model["scale"]
    adjusted = anchor_log_probability(anchor, len(values), model["num_outcomes"])
    adjusted[:, :-1] += matrix @ np.asarray(model["coefficient"])
    return softmax(adjusted, axis=1)


def conditional_anchors(anchor):
    p = np.asarray(anchor, dtype=float)
    p = np.exp(anchor_log_probability(p, len(p), len(common.EVENTS)))
    p /= p.sum(axis=1, keepdims=True)
    actor = np.column_stack((p[:, 0], p[:, 1] + p[:, 2]))
    reception = p[:, [2, 1]] / np.maximum(actor[:, 1:], common.PROBABILITY_FLOOR)
    return actor, reception


def fit_bilateral_offset(features, outcomes, anchor, actor_columns, receiver_columns):
    """Fit corrections to actor loss and reception conditional on no actor loss."""
    outcomes = np.asarray(outcomes)
    if not set(outcomes).issubset(common.EVENTS):
        raise ValueError("Bilateral offset fit received an unknown event")
    loss_anchor, reception_anchor = conditional_anchors(anchor)
    non_loss = outcomes != "L0"
    return {
        "likelihood": "factorized_anchor",
        "loss": fit_residual(features.loc[:, actor_columns], non_loss.astype(int), loss_anchor),
        "reception": fit_residual(
            features.loc[non_loss, receiver_columns],
            (outcomes[non_loss] != "C2").astype(int), reception_anchor[non_loss],
            scale_from=features.loc[:, receiver_columns],
        ),
    }


def predict_offset(model, features, anchor):
    if model["likelihood"] == "factorized_anchor":
        loss_anchor, reception_anchor = conditional_anchors(anchor)
        loss = predict_residual(model["loss"], features, loss_anchor)[:, 0]
        reception = predict_residual(model["reception"], features, reception_anchor)[:, 0]
        return np.column_stack((loss, (1 - loss) * (1 - reception), (1 - loss) * reception))
    return predict_residual(model, features, anchor)


def fit_feature_transform(predictors, groups, eligible=None):
    """Fit residual feature norms with the shared whole-group training fold assignment."""
    from offset_features import fit_features

    if len(groups) != len(predictors) or not predictors.index.is_unique:
        raise ValueError("Cross-fitting requires unique indexed contacts with aligned group IDs")
    _, audit = assign_folds(groups)
    assignment = {row["group_id"]: row["anchor_fold"] for row in audit}
    return fit_features(predictors, groups=groups, eligible=eligible, group_folds=assignment)


def crossfit_feature_blocks(predictors, groups, models, eligible=None):
    """Build residual matrices with feature statistics learned outside each held dyad."""
    transformer = fit_feature_transform(predictors, groups, eligible=eligible)
    return transformer, transformer.transform(predictors, models=models, crossfit=True)


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    own = common.text_path(SOURCE)
    imported = [
        "contact_zone/build_fine_cohort.py", "contact_zone/fetch_finebadminton.py",
        "contact_zone/fine_data.py", "contact_zone/zone_features.py",
        "contact_zone/evaluate_contact_zone.py", "contact_zone/PROTOCOL.md",
        "contact_zone/finebadminton_cohort.csv", "contact_zone/finebadminton_aliases.json",
        "movement_end/evaluate.py",
        "portable_end/evaluate_portable.py",
    ]
    shared_paths = [common.text_path(SOURCE.parent / relative) for relative in imported]
    required = {f"{own}/{name}" for name in (
        "PROTOCOL.md", "evaluate_offset.py", "offset_features.py"
    )} | set(shared_paths)
    tracked = git("ls-files", "--", own, *shared_paths).splitlines()
    if not required.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", own, *shared_paths
    ):
        raise ValueError("Commit the residual protocol and score code before evaluation")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / path) for path in tracked]


def compare_models(name, rows, losses, selected, ablation, candidates=(), *, upper_quantile=.975):
    references = [(selected, control) for control in CONTROLS if control in losses]
    if ablation and ablation not in (*CONTROLS, selected):
        references.extend(((selected, ablation), (ablation, ANCHOR)))
    references.extend(
        (candidate, control)
        for candidate in candidates for control in ("C9", ANCHOR, "O_time")
    )
    intervals, per_dyad = [], []
    for model, reference in dict.fromkeys(references):
        paired, ledger = zone.compare_dyads(
            name, rows, losses, model, reference, upper_quantile=upper_quantile
        )
        intervals.extend(paired)
        per_dyad.extend(ledger)
    return intervals, per_dyad


def verified_rally_sensitivity(name, rows, probabilities, selected, ablation, candidates=()):
    """Rescore the same forecasts only where the terminal annotation was corroborated."""
    mask = rows["rally_label_verified"].to_numpy(dtype=bool)
    retained = rows.loc[mask]
    if retained.empty:
        return {}
    cohort = f"{name}_verified_terminal_rally"
    metrics, classes, losses, _ = common.summarize(
        cohort, retained, {model: prediction[mask] for model, prediction in probabilities.items()}
    )
    for item in metrics:
        item["dyads"] = retained["group_id"].nunique()
    tables = {"verified_rally_metrics": metrics, "verified_rally_per_class": classes}
    if retained["group_id"].nunique() >= 2:
        paired, _ = compare_models(cohort, retained, losses, selected, ablation, candidates)
        tables["verified_rally_paired_intervals"] = paired
    return tables


def primary_gates(intervals, selected):
    result = {
        row["reference"]: row for row in intervals
        if row["model"] == selected and row["metric"] == "nll"
    }
    return {
        name: {**result[name], "met": checker(result[name])}
        for name, checker in (
            ("C9", common.clears_gate), (ANCHOR, common.clears_gate),
            ("O_time", zone.passes_acute_guard),
        )
    }


def save_run_manifest(out, artifacts, frozen, inputs, confirmation=None):
    script = shlex.quote(common.text_path(Path(__file__)))
    target = shlex.quote(common.text_path(out))
    command = f"python {script} develop --output {target}"
    metrics = "development_metrics.csv; development_paired_intervals.csv; anchor_crossfit_groups.csv"
    limitations = [
        "Residuals are fitted against training-only out-of-fold anchor probabilities; holdouts are scored "
        "with full-train anchor probabilities.",
        "Fine inputs are coarse contact origins rather than continuous movement or physiological measurements.",
        "Novelty refers to unordered athlete pairs. Individual athletes can recur.",
        "Validation was reused to guide construction of the low-dimensional residual approach.",
    ]
    outputs = [
        common.file_record(path, artifacts) for path in sorted(artifacts.iterdir())
        if path.is_file() and not path.name.startswith(".")
    ]
    if confirmation is None:
        limitations.append("The fresh Fine confirmation cohort remains unscored after development.")
    else:
        command += (
            f" && python {script} confirm --output {target}"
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
        "reproduction": "Use a new output directory with the SHA256 printed by its own develop command.",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl"
            )},
        },
        "inputs": list({(item["path"], item["sha256"]): item for item in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"), "metrics": metrics,
        "outputs": outputs, "limitations": limitations,
        "split": "Exact registered original Fine dyad split. Train 30, reused development 13, "
                 "fresh confirmation 24, with entire dyads excluded from each anchor fold.",
    }


def fit_registered_offset(name, features, outcomes, anchor):
    from offset_features import BILATERAL_COLUMNS

    if name in BILATERAL_COLUMNS:
        actor_columns, receiver_columns = BILATERAL_COLUMNS[name]
        return fit_bilateral_offset(features, outcomes, anchor, actor_columns, receiver_columns)
    return fit_offset(features, outcomes, anchor)


def predict_frozen(frozen, predictors, scores, only=None):
    """Compute frozen probabilities for any requested named model on fixed rows."""
    from offset_features import FeatureTransformer

    original = zone_features.FeatureTransformer.from_state(frozen["zone_transform"])
    names = tuple(frozen["models"]) if only is None else tuple(only)
    original_names = ("C9", "G9") if "G9" in names else ("C9",)
    origin = original.transform(predictors, models=original_names)
    c9_frame = common.blocked_features(origin, "C9", scores, predictors.index)
    anchor = common.predict(frozen["models"][ANCHOR], zone.c9_ridge_features(c9_frame))
    result = {
        name: probability for name, probability in ((ANCHOR, anchor),)
        if name in names
    }
    if "C9" in names:
        result["C9"] = zone.predict_c9(frozen["models"]["C9"], c9_frame)
    if "G9" in names:
        base = common.blocked_features(origin, "G9", scores, predictors.index)
        result["G9"] = common.predict(frozen["models"]["G9"], base)
    residuals = tuple(name for name in names if name not in (ANCHOR, "C9", "G9"))
    if residuals:
        residual = FeatureTransformer.from_state(frozen["feature_transform"])
        blocks = residual.transform(predictors, models=residuals)
        result.update({
            name: predict_offset(
                frozen["models"][name], common.blocked_features(blocks, name, scores, predictors.index),
                anchor,
            )
            for name in residuals
        })
    return result


def develop(out):
    from offset_features import ABLATIONS, CANDIDATES, MEMORY_MODELS, PREDICTOR_COLUMNS

    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    if len(CANDIDATES) != 10 or len(set(CANDIDATES)) != 10 or set(CANDIDATES) & set(CONTROLS):
        raise ValueError("Expected the ten registered movement residual candidates")
    code_commit, sources = source_version()
    raw = fine_data.load_finebadminton(split_names=("train", "validation"))
    inputs = zone.shared.input_records(raw)
    strokes = zone.normalized_events(raw)
    zone.check_group_splits(strokes, ("train", "validation"))
    train = strokes.loc[strokes["split"] == "train"]
    validation = strokes.loc[strokes["split"] == "validation"]
    if (train["group_id"].nunique(), validation["group_id"].nunique()) != (
        zone.TRAIN_DYADS, zone.VALIDATION_DYADS
    ):
        raise ValueError("The registered original Fine development groups changed")
    train_x = train.loc[:, list(PREDICTOR_COLUMNS)]
    val_x = validation.loc[:, list(PREDICTOR_COLUMNS)]
    train_rows, train_coverage = zone.cohort(train, zone_features.valid_feature_rows(train_x), "train")
    val_rows, val_coverage = zone.cohort(validation, zone_features.valid_feature_rows(val_x), "validation")
    outcomes = train_rows["event"].to_numpy()
    origin = zone_features.fit_features(train_x)
    origins = origin.transform(train_x, models=("C9", "G9"))
    anchor_matrix = common.blocked_features(origins, "C9", train_rows, train_x.index)
    fitted_anchor, oof_anchor, fold_audit = fit_anchor_crossfit(
        anchor_matrix, outcomes, train_rows["group_id"],
    )
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        fixed = {
            ANCHOR: fitted_anchor,
            "C9": zone.fit_c9(anchor_matrix, outcomes),
            "G9": common.fit_model(
                common.blocked_features(origins, "G9", train_rows, train_x.index), outcomes
            ),
        }
    residual = fit_feature_transform(train_x, train["group_id"])
    registered = ("O_time", *CANDIDATES)
    training = residual.transform(train_x, models=registered, crossfit=True)

    def fit(name, matrices):
        matrix = common.blocked_features(matrices, name, train_rows, train_x.index)
        return fit_registered_offset(name, matrix, outcomes, oof_anchor)

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as workers:
        fits = dict(zip(registered, workers.map(lambda name: fit(name, training), registered), strict=True))
    state = {
        "schema_version": MODEL_SCHEMA, "frozen_at_utc": common.utc_now(), "code_commit": code_commit,
        "source": sources, "development_inputs": inputs, "models": {**fixed, **fits},
        "development_groups": sorted(strokes["group_id"].astype(str).unique().tolist()),
        "candidate_order": list(CANDIDATES), "event_order": list(common.EVENTS),
        "zone_transform": origin.to_state(), "feature_transform": residual.to_state(),
        "anchor_fold_seed": FOLD_SEED, "anchor_num_folds": ANCHOR_FOLDS, "offset_penalty": OFFSET_PENALTY,
    }
    predictions = predict_frozen(state, val_x, val_rows)
    summary, _, _, _ = common.summarize("validation", val_rows, predictions)
    order = {name: index for index, name in enumerate(CANDIDATES)}
    ranked = sorted(
        (item for item in summary if item["model"] in order),
        key=lambda item: (item["nll"], item["brier"], order[item["model"]]),
    )
    rank = {item["model"]: i for i, item in enumerate(ranked, 1)}
    selected = ranked[0]["model"]
    ablation = ABLATIONS.get(selected)
    if ablation is not None and ablation not in state["models"]:
        match = residual.transform(train_x, models=(ablation,), crossfit=True)
        with threadpool_limits(limits=1):
            state["models"][ablation] = fit(ablation, match)
        predictions.update(predict_frozen(state, val_x, val_rows, only=(ablation,)))
    tables, losses, scored = zone.summarize("validation", val_rows, predictions)
    for item in tables["metrics"]:
        if item["model"] in rank:
            item["candidate_rank"] = rank[item["model"]]
    tables["metrics"].sort(key=lambda item: item.get("candidate_rank", 1 + len(CANDIDATES)))
    intervals, per_dyad = compare_models("validation", val_rows, losses, selected, ablation, CANDIDATES)
    gates = primary_gates(intervals, selected)
    retained = tuple(name for name in dict.fromkeys((*CONTROLS, selected, ablation)) if name is not None)
    state.update(
        selected=selected, ablation=ablation, selected_has_memory=(selected in MEMORY_MODELS),
        selected_has_accumulated_dose_proxy=(selected in DOSE_PROXY_MODELS),
        models={name: state["models"][name] for name in retained},
        development_gate={"comparisons": gates, "met": all(item["met"] for item in gates.values())},
    )
    tables.update(
        paired_intervals=intervals, paired_dyads=per_dyad, coverage=[*train_coverage, *val_coverage],
        split_manifest=zone.split_rows(strokes),
    )
    tables.update(verified_rally_sensitivity(
        "validation", val_rows, predictions, selected, ablation, CANDIDATES,
    ))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".offset-develop-", dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.mkdir()
        for name, records in tables.items():
            common.save_csv(staged / f"development_{name}.csv", records)
        common.save_csv(staged / "anchor_crossfit_groups.csv", fold_audit)
        scored.to_parquet(staged / "development_predictions.parquet", index=False)
        common.write_json(staged / "selection_frozen.json", state)
        if not state["development_gate"]["met"]:
            common.write_json(staged / "RUN.json", save_run_manifest(out, staged, state, inputs))
        staged.rename(out)
    print(json.dumps({
        "selected": selected, "development_gate": state["development_gate"],
        "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
    }))


def score_frozen(out, frozen):
    from offset_features import PREDICTOR_COLUMNS

    raw = fine_data.load_finebadminton(split_names=("test",))
    inputs = zone.shared.input_records(raw)
    expected = {item["path"]: item["sha256"] for item in frozen["development_inputs"]}
    if any(expected.get(item["path"]) not in (None, item["sha256"]) for item in inputs):
        raise ValueError("Fine inputs changed after development")
    strokes = zone.normalized_events(raw)
    zone.check_group_splits(strokes, ("test",))
    if set(strokes["group_id"].astype(str)) & set(frozen["development_groups"]):
        raise ValueError("A Fine confirmation dyad overlaps development")
    if strokes["group_id"].nunique() != zone.FRESH_DYADS:
        raise ValueError(f"Expected {zone.FRESH_DYADS} prespecified test dyads")
    predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)]
    rows, coverage = zone.cohort(strokes, zone_features.valid_feature_rows(predictors), "fine_fresh")
    names = tuple(model for model in frozen["models"] if model != "G9")
    probabilities = predict_frozen(frozen, predictors, rows, only=names)
    tables, losses, scored = zone.summarize("fine_fresh", rows, probabilities)
    selected, ablation = frozen["selected"], frozen["ablation"]
    intervals, per_dyad = compare_models(
        "fine_fresh", rows, losses, selected, ablation, upper_quantile=FRESH_UPPER_QUANTILE,
    )
    primary = primary_gates(intervals, selected)
    secondary = {
        item["reference"]: {**item, "met": common.clears_gate(item)}
        for item in intervals if item["metric"] == "nll" and item["model"] == selected
        and item["reference"] in {"G9", "O_time", ablation}
    }
    accepted = all(item["met"] for item in primary.values())
    additional_mechanism = (
        accepted and secondary.get("O_time", {}).get("met", False)
        and secondary.get(ablation, {}).get("met", False)
    )
    gate = {
        "selected": selected, "selection_sha256": common.file_digest(out / "selection_frozen.json"),
        "primary_comparisons": primary, "all_prespecified_comparisons_met": accepted,
        "minimum_nll_gain": common.MIN_IMPROVEMENT, "paired_upper_quantile": FRESH_UPPER_QUANTILE,
        "secondary_comparisons": secondary,
        "incremental_mechanism_supported": additional_mechanism,
        "incremental_memory_supported": additional_mechanism and frozen["selected_has_memory"],
        "incremental_accumulated_dose_proxy_supported": (
            additional_mechanism and frozen["selected_has_accumulated_dose_proxy"]
        ),
        "completed_at_utc": common.utc_now(),
    }
    tables.update(
        paired_intervals=intervals, paired_dyads=per_dyad,
        coverage=coverage, split_manifest=zone.split_rows(strokes),
    )
    tables.update(verified_rally_sensitivity(
        "fine_fresh", rows, probabilities, selected, ablation,
    ))
    return tables, scored, gate, inputs


def confirm(out, expected_sha):
    checkpoint = out / "selection_frozen.json"
    if common.file_digest(checkpoint) != expected_sha:
        raise ValueError("Confirmation requires the development freeze SHA256")
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    if not state["development_gate"]["met"]:
        raise ValueError("The development gate failed; Fine confirmation remains sealed")
    _, sources = source_version()
    if sources != state["source"]:
        raise ValueError("Residual code changed after selection")
    if (out / "RUN.json").exists() or (out / "confirmation").exists():
        raise FileExistsError(f"Confirmation already saved at {out}")
    with TemporaryDirectory(prefix=".offset-confirm-", dir=out.parent) as temporary:
        staged = Path(temporary) / "confirmation"
        staged.mkdir()
        lock = out / ".confirmation-lock"
        with lock.open("x", encoding="ascii") as stream:
            stream.write(common.utc_now())
        try:
            if (out / "RUN.json").exists() or (out / "confirmation").exists():
                raise FileExistsError(f"Confirmation already saved at {out}")
            tables, prediction, gate, inputs = score_frozen(out, state)
            for name, rows in tables.items():
                common.save_csv(staged / f"{name}.csv", rows)
            prediction.to_parquet(staged / "predictions.parquet", index=False)
            common.write_json(staged / "gate.json", gate)
            manifest = save_run_manifest(
                out, out, state, [*state["development_inputs"], *inputs], staged,
            )
            staged_manifest = Path(temporary) / "RUN.json"
            common.write_json(staged_manifest, manifest)
            staged.rename(out / "confirmation")
            staged_manifest.rename(out / "RUN.json")
        finally:
            lock.unlink()
    print(json.dumps(gate))


def predict_file(checkpoint, source, out, model):
    from offset_features import PREDICTOR_COLUMNS

    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    model = state["selected"] if model is None else model
    if model not in state["models"]:
        raise ValueError(f"Model is not in the frozen file: {model}")
    predictors = pd.read_parquet(source, columns=list(PREDICTOR_COLUMNS))
    if not predictors.index.is_unique or predictors.duplicated(common.KEYS).any():
        raise ValueError("Deployment contacts must be unique")
    eligible = zone_features.valid_feature_rows(predictors)
    if not eligible.any():
        raise ValueError("No eligible typed four-contact prefixes in prediction file")
    keys = predictors.loc[eligible, common.KEYS].copy()
    probabilities = predict_frozen(state, predictors, predictors.loc[eligible], only=(model,))[model]
    for suffix, probability in zip(common.PROBABILITY_SUFFIXES, probabilities.T, strict=True):
        keys[f"p_{suffix}"] = probability
    keys.attrs.clear()
    with out.open("xb") as stream:
        keys.to_parquet(stream, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="stage", required=True)
    development = subcommands.add_parser("develop")
    confirmation = subcommands.add_parser("confirm")
    confirmation.add_argument("--freeze-sha256", required=True)
    inference = subcommands.add_parser("predict")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--input", type=Path, required=True)
    inference.add_argument("--model")
    for stage in (development, confirmation):
        stage.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    inference.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    elif args.stage == "confirm":
        confirm(args.output.resolve(), args.freeze_sha256)
    else:
        predict_file(args.checkpoint, args.input, args.output, args.model)


if __name__ == "__main__":
    main()
