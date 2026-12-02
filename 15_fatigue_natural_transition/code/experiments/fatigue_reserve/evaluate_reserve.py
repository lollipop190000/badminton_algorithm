"""Compare persistent fatigue-history hypotheses against matched current-contact models."""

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
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent))
sys.path.insert(0, str(SOURCE.parent / "contact_offset"))
from contact_offset import evaluate_offset as offset  # noqa: E402

zone = offset.zone
shared = zone.shared
common = offset.common
ROOT, TOPIC = offset.ROOT, offset.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-fatigue-reserve-comparison"
CALIBRATION_BINS = np.linspace(0, 1, 11)
FRESH_MATCHES = 9
FRESH_UPPER_QUANTILE = .99921875


def fit_instant_anchor(base, outcomes, groups, *, fold_matrices=None):
    """Fit whole-training and strictly out-of-match no-history probabilities."""
    outcomes = np.asarray(outcomes)
    row_fold, audit = offset.assign_folds(groups)
    if len(base) != len(outcomes) or len(base) != len(row_fold):
        raise ValueError("Expected one event and group per instantaneous feature vector")
    oof = np.empty((len(base), len(common.EVENTS)))
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for fold in np.unique(row_fold):
            held = row_fold == fold
            fold_base = base if fold_matrices is None else fold_matrices[fold]
            if not fold_base.index.equals(base.index) or not fold_base.columns.equals(base.columns):
                raise ValueError("Fold anchor features are not aligned to the declared matrix")
            fitted = common.fit_model(fold_base.loc[~held], outcomes[~held])
            oof[held] = common.predict(fitted, fold_base.loc[held])
        deployed = common.fit_model(base, outcomes)
    return deployed, oof, audit


def calibration(name, model, outcomes, probabilities):
    """Observed and predicted risk within fixed probability bins for each event."""
    outcomes = np.asarray(outcomes)
    common.stroke_losses(outcomes, probabilities)
    totals, details = [], []
    p = np.asarray(probabilities, dtype=float)
    for index, event in enumerate(common.EVENTS):
        observed = outcomes == event
        score = p[:, index]
        members = np.searchsorted(CALIBRATION_BINS[1:-1], score, side="right")
        ece = 0.0
        for i, (lo, hi) in enumerate(zip(CALIBRATION_BINS[:-1], CALIBRATION_BINS[1:], strict=True)):
            in_bin = members == i
            count = int(in_bin.sum())
            if not count:
                continue
            average_p = float(score[in_bin].mean())
            average_y = float(observed[in_bin].mean())
            ece += (count / len(score)) * abs(average_p - average_y)
            details.append({
                "cohort": name, "model": model, "event": event, "bin_lower": round(float(lo), 10),
                "bin_upper": round(float(hi), 10), "strokes": count,
                "observed": int(observed[in_bin].sum()), "observed_frequency": average_y,
                "mean_probability": average_p,
            })
        totals.append({
            "cohort": name, "model": model, "event": event, "strokes": len(score),
            "observed": int(observed.sum()), "observed_frequency": float(observed.mean()),
            "mean_probability": float(score.mean()),
            "calibration_in_the_large": float(score.mean() - observed.mean()),
            "ece": float(ece),
        })
    return totals, details


def baseline_logit(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("The anchored head needs finite probabilities between zero and one")
    p = np.clip(probabilities, common.PROBABILITY_FLOOR, 1 - common.PROBABILITY_FLOOR)
    return np.log(p) - np.log1p(-p)


def fit_head(features, outcomes, anchor, *, nonnegative=(), scale_from=None):
    """Fit a fixed-anchor conditional hazard with a nonnegative dose coefficient."""
    x = features.to_numpy(dtype=float)
    y = np.asarray(outcomes, dtype=float)
    baseline = baseline_logit(anchor)
    scaler_input = x if scale_from is None else scale_from.to_numpy(dtype=float)
    if (
        not len(x) or not x.shape[1] or not features.columns.is_unique
        or not np.isfinite(x).all() or not np.isfinite(scaler_input).all()
        or y.shape != (len(x),) or baseline.shape != y.shape or not np.isin(y, (0, 1)).all()
        or not set(nonnegative).issubset(features.columns)
    ):
        raise ValueError("Expected aligned finite binary-head training data")
    scaler = StandardScaler().fit(scaler_input)
    x = scaler.transform(x)
    penalty = offset.OFFSET_PENALTY / len(x)

    def loss(coefficient):
        adjustment = baseline + x @ coefficient
        objective = np.mean(np.logaddexp(0, adjustment) - y * adjustment)
        residual = expit(adjustment) - y
        gradient = x.T @ residual / len(x) + penalty * coefficient
        return objective + .5 * penalty * np.dot(coefficient, coefficient), gradient

    bounds = [(0, None) if name in nonnegative else (None, None) for name in features]
    result = minimize(
        loss, np.zeros(x.shape[1]), jac=True, bounds=bounds, method="L-BFGS-B",
        options={"maxiter": 1200, "ftol": 1e-13, "gtol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Fatigue head fitting did not converge: {result.message}")
    return {
        "columns": features.columns.tolist(), "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(), "coefficient": result.x.tolist(),
        "nonnegative": list(nonnegative), "iterations": int(result.nit),
    }


def predict_head(state, features, anchor):
    x = features.loc[:, state["columns"]].to_numpy(dtype=float)
    baseline = baseline_logit(anchor)
    if not np.isfinite(x).all() or baseline.shape != (len(x),):
        raise ValueError("The frozen head needs finite aligned predictor rows")
    scaled = (x - state["center"]) / state["scale"]
    return expit(baseline + scaled @ np.asarray(state["coefficient"]))


def split_anchor(probabilities):
    p = np.asarray(probabilities, dtype=float)
    p = np.exp(offset.anchor_log_probability(p, len(p), len(common.EVENTS)))
    p /= p.sum(axis=1, keepdims=True)
    return p[:, 0], p[:, 1] / (p[:, 1] + p[:, 2])


def fit_history(features, outcomes, anchor, actor_columns, receiver_columns, *, nonnegative=()):
    """Factorize L and conditional W, using a separate labelled role in each head."""
    outcomes = np.asarray(outcomes)
    if not set(outcomes).issubset(common.EVENTS):
        raise ValueError("Observed fatigue outcomes must be L0, W1, or C2")
    no_loss = outcomes != "L0"
    anchor_l, anchor_f = split_anchor(anchor)
    actor = features.loc[:, list(actor_columns)]
    receiver = features.loc[:, list(receiver_columns)]
    return {
        "actor_loss": fit_head(
            actor, ~no_loss, anchor_l, nonnegative=tuple(c for c in actor if c in nonnegative),
        ),
        "receiver_nonreturn": fit_head(
            receiver.loc[no_loss], outcomes[no_loss] == "W1", anchor_f[no_loss],
            nonnegative=tuple(c for c in receiver if c in nonnegative), scale_from=receiver,
        ),
    }


def predict_history(state, features, anchor):
    anchor_l, anchor_f = split_anchor(anchor)
    loss = predict_head(state["actor_loss"], features, anchor_l)
    nonreturn = predict_head(state["receiver_nonreturn"], features, anchor_f)
    return np.column_stack((loss, (1 - loss) * nonreturn, (1 - loss) * (1 - nonreturn)))


def effect_gate(comparison, nll, *, relative_minimum=0.0):
    if not np.isfinite(nll) or nll <= 0:
        raise ValueError("Reference NLL must be strictly positive")
    relative = -comparison["delta"] / nll
    return {
        **comparison, "reference_nll": float(nll), "relative_gain": float(relative),
        "relative_minimum": relative_minimum, "absolute_minimum": common.MIN_IMPROVEMENT,
        "met": common.clears_gate(comparison) and relative >= relative_minimum,
    }


def compare(name, rows, losses, model, reference, *, quantile=.975):
    paired, match_rows = [], []
    for metric in ("nll", "brier"):
        labels = {"cohort": name, "model": model, "reference": reference, "metric": metric}
        difference = losses[model][metric] - losses[reference][metric]
        result, details = shared.match_comparison(
            difference, rows["match_id"], upper_quantile=quantile,
            exact=2 <= rows["match_id"].nunique() <= 16,
        )
        paired.append({**labels, **result})
        match_rows.extend({**labels, **row} for row in details)
    return paired, match_rows


def summarize(name, rows, probabilities):
    metrics, classes, losses, predictions, by_match = shared.probability_metrics(name, rows, probabilities)
    total_calibration, by_bin = [], []
    for model, probability in probabilities.items():
        totals, bins = calibration(name, model, rows["event"].to_numpy(), probability)
        total_calibration.extend(totals)
        by_bin.extend(bins)
    return {
        "metrics": metrics, "per_class": classes, "per_match_metrics": by_match,
        "calibration": total_calibration, "calibration_bins": by_bin,
    }, losses, predictions


def evaluate_pairs(name, rows, losses, references, *, quantile=.975):
    intervals, match_details = [], []
    for model, reference in dict.fromkeys(references):
        paired, matches = compare(name, rows, losses, model, reference, quantile=quantile)
        intervals.extend(paired)
        match_details.extend(matches)
    return intervals, match_details


def gate_rows(intervals, metrics, selected, anchor, ablation, legacy):
    eligible = {
        row["reference"]: row for row in intervals if row["model"] == selected and row["metric"] == "nll"
    }
    baselines = {row["model"]: row["nll"] for row in metrics}
    comparisons = {
        name: effect_gate(eligible[name], baselines[name], relative_minimum=relative)
        for name, relative in ((anchor, .02), (ablation, .02), (legacy, 0.0))
    }
    return {
        "comparisons": comparisons, "met": all(row["met"] for row in comparisons.values()),
        "smaller_history_effect": effect_gate(
            eligible[ablation], baselines[ablation], relative_minimum=.005
        ),
    }


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    own = common.text_path(SOURCE)
    imported = (
        "contact_offset/evaluate_offset.py", "contact_zone/evaluate_contact_zone.py",
        "contact_zone/fine_data.py", "contact_zone/zone_features.py",
        "contact_zone/build_fine_cohort.py", "contact_zone/fetch_finebadminton.py",
        "portable_end/evaluate_portable.py", "portable_end/portable_features.py",
        "portable_end/external_bdb.py", "movement_end/evaluate.py", "movement_end/data.py",
    )
    shared_paths = [common.text_path(SOURCE.parent / name) for name in imported]
    required = {f"{own}/{name}" for name in (
        "PROTOCOL.md", "evaluate_reserve.py", "reserve_data.py", "reserve_features.py"
    )} | set(shared_paths)
    tracked = git("ls-files", "--", own, *shared_paths).splitlines()
    if not required.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", own, *shared_paths
    ):
        raise ValueError("Commit the fatigue protocol, features, loaders and evaluator before scoring")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / path) for path in tracked]


def model_contract():
    from reserve_features import ABLATIONS, CANDIDATES, HISTORY_COLUMNS, INSTANT_CONTROL, LEGACY_CONTROL

    if len(CANDIDATES) != 10 or len(set(CANDIDATES)) != 10 or set(ABLATIONS) != set(CANDIDATES):
        raise ValueError("Expected ten registered fatigue histories and ten exact no-dose controls")
    return INSTANT_CONTROL, LEGACY_CONTROL, CANDIDATES, ABLATIONS, HISTORY_COLUMNS


def check_no_dose(full, no_dose, history_columns):
    """Each ablation receives every opportunity and current input of its parent."""
    stripped = full.drop(columns=list(history_columns))
    if not stripped.equals(no_dose.loc[:, stripped.columns]) or set(stripped) != set(no_dose):
        raise ValueError("A no-dose comparator differs from the full model outside its dose terms")


def fit_registered(features, outcomes, anchor, history_columns):
    actor = tuple(column for column in features if column.startswith("actor_"))
    receiver = tuple(column for column in features if column.startswith("receiver_"))
    if set(actor).union(receiver) != set(features.columns):
        raise ValueError("Every reserve residual term must have one event head")
    terms = tuple(column for column in history_columns if column in features)
    return fit_history(features, outcomes, anchor, actor, receiver, nonnegative=terms)


def dose_support(name, rows, features, model, history_columns):
    by_role = []
    for role, head in (("actor", "actor_loss"), ("receiver", "receiver_nonreturn")):
        fit = model[head]
        column = next(col for col in history_columns if col.startswith(role + "_"))
        coefficient = fit["coefficient"][fit["columns"].index(column)]
        opportunity = features[f"{role}_opportunity"]
        load = features[column]
        correlation = float(load.corr(opportunity)) if load.nunique() > 1 and opportunity.nunique() > 1 else None
        within_match = pd.DataFrame({
            "match_id": rows["match_id"].to_numpy(), "load": features[column].to_numpy(),
        }).groupby("match_id")["load"].agg(["min", "max"])
        varying = int((within_match["max"] - within_match["min"]).gt(1e-12).sum())
        active = coefficient > 1e-6
        meets = active and 3 * varying >= 2 * len(within_match)
        by_role.append({
            "cohort": name, "role": role, "term": column, "strokes": len(rows),
            "coefficient_per_standard_deviation": coefficient, "active": active,
            "matches": len(within_match), "matches_with_nonconstant_history": varying,
            "unit_pulse_load_correlation": correlation, "met": meets,
        })
    return {"met": any(role["met"] for role in by_role), "roles": by_role}


def dose_dashboard(name, rows, features, brackets, model, selected_p, null_p):
    by_role = []
    y = rows["event"].to_numpy()
    unconditioned = np.ones(len(rows), dtype=bool)
    full_l, full_w = split_anchor(selected_p)
    null_l, null_w = split_anchor(null_p)
    for role, head, category, included, target, full_probability, null_probability in (
        ("actor", "actor_loss", "L0", unconditioned, y == "L0", full_l, null_l),
        ("receiver", "receiver_nonreturn", "W1_conditional_nonloss", y != "L0", y == "W1", full_w, null_w),
    ):
        columns = [col for col in brackets if col.startswith(role + "_")]
        for column in columns:
            values = features[column].to_numpy()
            low, high = brackets[column]
            fit = model[head]
            position = fit["columns"].index(column)
            slope = fit["coefficient"][position] / fit["scale"][position]
            contrast = slope * (high - low)
            current_logit = baseline_logit(full_probability)
            lower = included & (values <= low)
            upper = included & (values >= high)
            row = {
                "cohort": name, "role": role, "event": category, "term": column,
                "training_h10": low, "training_h90": high, "separated_brackets": high > low,
                "eligible_strokes": int(included.sum()),
                "source_h10": float(np.quantile(values, .1)),
                "source_h90": float(np.quantile(values, .9)),
                "fixed_other_inputs_log_odds_ratio": contrast,
                "fixed_other_inputs_odds_ratio": float(np.exp(contrast)),
                "fixed_other_inputs_mean_probability_h10": float(
                    expit(current_logit[included] + slope * (low - values[included])).mean()
                ),
                "fixed_other_inputs_mean_probability_h90": float(
                    expit(current_logit[included] + slope * (high - values[included])).mean()
                ),
            }
            if high > low and lower.any() and upper.any():
                for label, take in (("low", lower), ("high", upper)):
                    row[f"{label}_strokes"] = int(take.sum())
                    row[f"{label}_matches"] = rows.loc[take, "match_id"].nunique()
                    row[f"{label}_observed"] = float(target[take].mean())
                    row[f"{label}_candidate_probability"] = float(full_probability[take].mean())
                    row[f"{label}_no_dose_probability"] = float(null_probability[take].mean())
                    row[f"{label}_no_dose_residual"] = row[f"{label}_observed"] - row[f"{label}_no_dose_probability"]
                row["high_minus_low_no_dose_residual"] = row["high_no_dose_residual"] - row["low_no_dose_residual"]
            by_role.append(row)
    return by_role


def cohort(strokes, predictor, name):
    from reserve_features import valid_feature_rows

    declared = strokes.assign(eligible=strokes["score_eligible"].astype(bool))
    return common.cohort(declared, valid_feature_rows(predictor), name)


def cohort_boundaries(name, strokes, rows):
    """Count outcome support and the causal bridges separately by match."""
    ordered = strokes.sort_values(["match_id", "set_id", "rally_ord", "stroke_no"])
    predecessor = ordered.groupby("match_id")[["set_id", "rally_ord", "time"]].shift()
    begins_rally = (
        ordered["set_id"].ne(predecessor["set_id"]) | ordered["rally_ord"].ne(predecessor["rally_ord"])
    )
    possible_link = begins_rally & predecessor["rally_ord"].notna()
    times = ordered["time"] - predecessor["time"]
    ledgers = []
    for match_id, group in ordered.groupby("match_id"):
        captured = group.index.intersection(rows.index)
        possible = possible_link.loc[group.index]
        confirmed = possible & group["rally_link"].astype(bool)
        gaps = times.loc[group.index]
        untyped = group["shot"].isna()
        score_support = group["history_valid"].astype(bool)
        terminal = group["event"].isin(["L0", "W1"])
        ledgers.append({
            "cohort": name, "match_id": match_id, "all_contacts": len(group),
            "score_contacts": len(captured), "history_valid_contacts": int(score_support.sum()),
            "unknown_shot_contacts": int(untyped.sum()),
            "unknown_shot_known_terminal": int((untyped & terminal).sum()),
            "typed_known_terminal": int((~untyped & terminal).sum()),
            "retained_terminal": int(group.loc[captured, "event"].isin(["L0", "W1"]).sum()),
            "linked_rally_edges": int(confirmed.sum()),
            "reset_or_unknown_rally_edges": int((possible & ~confirmed).sum()),
            "linked_gap_le_5_seconds": int((confirmed & gaps.le(5)).sum()),
            "linked_gap_5_to_15_seconds": int((confirmed & gaps.gt(5) & gaps.le(15)).sum()),
            "linked_gap_over_15_seconds": int((confirmed & gaps.gt(15)).sum()),
        })
    return ledgers


def run_manifest(out, frozen, inputs, scored, *, fresh):
    script = shlex.quote(common.text_path(Path(__file__)))
    path = shlex.quote(common.text_path(out))
    command = (
        f"python {script} develop --output {path}"
        f" && python {script} confirm --output {path}"
        f" --freeze-sha256 {common.file_digest(out / 'selection_frozen.json')}"
    )
    limits = [
        "Historical Shuttle test and archived BFMD metrics are retrospective context and do not override the "
        "locked development gate.",
        "Prior effort is inferred from time and a Shuttle-only role movement proxy; it is not a physiological measurement.",
        "Absolute calibration and performance are conditional on observed eligible shot types and chronology.",
        "Exact nine-match sign and sign-flip analyses are descriptive; their minimum attainable p-value is 1/512.",
        "BadmintonDB is one player pairing, so scope is conditional match replication within that rivalry.",
    ]
    if not fresh:
        limits.append("Fresh BadmintonDB outcomes were not loaded because the development history gate failed.")
    outputs = [
        common.file_record(file, out) for file in sorted(out.iterdir())
        if file.is_file() and not file.name.startswith(".")
    ]
    outputs.extend(
        {**common.file_record(file, scored), "path": f"confirmation/{file.name}"}
        for file in sorted(scored.iterdir()) if file.is_file()
    )
    return {
        "schema_version": 1, "run_id": out.name, "status": "completed",
        "code_commit": frozen["code_commit"], "command": command, "seed": common.SEED,
        "reproduction": "Use a new output path with the SHA256 printed by its own develop stage.",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl"
            )},
        },
        "inputs": list({(item["path"], item["sha256"]): item for item in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"),
        "metrics": "development_metrics.csv; development_paired_intervals.csv; "
                   "confirmation/metrics.csv; confirmation/paired_intervals.csv; confirmation/gate.json",
        "split": "Official Shuttle 62 train/14 validation/15 reused test, archived BFMD 12 as context. Conditional "
                 "BadmintonDB nine-match confirmation requires material validation-only history effect.",
        "outputs": outputs, "limitations": limits,
    }


def fit_feature_transform(train_x, groups):
    from reserve_features import fit_features

    _, audit = offset.assign_folds(groups)
    return fit_features(
        train_x, groups=groups,
        group_folds={row["group_id"]: row["anchor_fold"] for row in audit},
    )


def nested_anchor_matrices(train_x, groups, train_rows, predictor_columns, anchor):
    """Exclude observed locations from each outer holdout, including feature construction."""
    from reserve_features import fit_features

    folds, _ = offset.assign_folds(groups)
    matrices = {}
    for fold in np.unique(folds):
        inside = folds != fold
        fitted = fit_features(train_x.loc[inside], groups=groups.loc[inside])
        inner = fitted.transform(train_x.loc[inside], models=(anchor,), crossfit=True)[anchor]
        held = fitted.transform(train_x.loc[~inside, list(predictor_columns)], models=(anchor,))[anchor]
        matrices[int(fold)] = pd.concat([inner, held]).loc[train_rows.index]
    return matrices


def predict_frozen(frozen, predictors, rows):
    from reserve_features import FeatureTransformer

    models = frozen["models"]
    anchor, legacy = frozen["anchor"], frozen["legacy"]
    transformer = FeatureTransformer.from_state(frozen["feature_transform"])
    blocks = transformer.transform(predictors, models=tuple(models))
    base = common.blocked_features(blocks, anchor, rows, predictors.index)
    anchor_p = common.predict(models[anchor], base)
    probabilities = {anchor: anchor_p}
    for model, fitted in models.items():
        if model == anchor:
            continue
        features = common.blocked_features(blocks, model, rows, predictors.index)
        probabilities[model] = (
            common.predict(fitted, features) if model == legacy
            else predict_history(fitted, features, anchor_p)
        )
    return probabilities, blocks


def develop(out):
    from reserve_data import load_shuttle_reserve
    from reserve_features import PREDICTOR_COLUMNS, TRAINING_COLUMNS

    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    anchor, legacy, candidates, ablations, history_columns = model_contract()
    commit, sources = source_version()
    raw = load_shuttle_reserve(split_names=("train", "validation"))
    inputs = shared.input_records(raw)
    strokes = zone.normalized_events(raw)
    if set(strokes["split"]) != {"train", "validation"}:
        raise ValueError("Development may receive only Shuttle train and validation")
    train = strokes.loc[strokes["split"] == "train"]
    validation = strokes.loc[strokes["split"] == "validation"]
    if (train["match_id"].nunique(), validation["match_id"].nunique()) != (62, 14):
        raise ValueError("Expected the published 62/14 Shuttle development matches")
    if set(train["match_id"]) & set(validation["match_id"]):
        raise ValueError("A Shuttle match crosses development splits")
    train_x = train.loc[:, list(TRAINING_COLUMNS)]
    val_x = validation.loc[:, list(PREDICTOR_COLUMNS)]
    train_rows, train_coverage = cohort(train, train_x, "train")
    val_rows, val_coverage = cohort(validation, val_x, "validation")
    if set(train["match_id"]) != set(train_rows["match_id"]):
        raise ValueError("Every training match must contribute to the matched anchor folds")
    y = train_rows["event"].to_numpy()
    groups = train["match_id"]
    transformer = fit_feature_transform(train_x, groups)
    names = (anchor, legacy, *candidates, *ablations.values())
    train_blocks = transformer.transform(train_x, models=names, crossfit=True)
    val_blocks = transformer.transform(val_x, models=names)
    anchor_base = common.blocked_features(train_blocks, anchor, train_rows, train_x.index)
    folds = nested_anchor_matrices(train_x, groups, train_rows, PREDICTOR_COLUMNS, anchor)
    anchor_fit, anchor_oof, audit = fit_instant_anchor(
        anchor_base, y, train_rows["match_id"], fold_matrices=folds,
    )
    del folds
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        legacy_fit = common.fit_model(
            common.blocked_features(train_blocks, legacy, train_rows, train_x.index), y,
        )
    for candidate, ablation in ablations.items():
        check_no_dose(train_blocks[candidate], train_blocks[ablation], history_columns)
        check_no_dose(val_blocks[candidate], val_blocks[ablation], history_columns)

    def fit(name):
        features = common.blocked_features(train_blocks, name, train_rows, train_x.index)
        return fit_registered(features, y, anchor_oof, history_columns)

    registered = (*candidates, *ablations.values())
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as workers:
        fits = dict(zip(registered, workers.map(fit, registered), strict=True))
    model_objects = {anchor: anchor_fit, legacy: legacy_fit, **fits}
    anchor_p = common.predict(anchor_fit, common.blocked_features(val_blocks, anchor, val_rows, val_x.index))
    probabilities = {
        anchor: anchor_p,
        legacy: common.predict(legacy_fit, common.blocked_features(val_blocks, legacy, val_rows, val_x.index)),
    }
    probabilities.update({
        name: predict_history(
            model, common.blocked_features(val_blocks, name, val_rows, val_x.index), anchor_p,
        )
        for name, model in fits.items()
    })
    tables, losses, predictions = summarize("validation", val_rows, probabilities)
    order = {name: index for index, name in enumerate(candidates)}
    ranked = sorted(
        (row for row in tables["metrics"] if row["model"] in order),
        key=lambda row: (row["nll"], row["brier"], order[row["model"]]),
    )
    for rank, row in enumerate(ranked, 1):
        row["candidate_rank"] = rank
    tables["metrics"].sort(key=lambda row: row.get("candidate_rank", 1 + len(candidates)))
    selected = ranked[0]["model"]
    ablation = ablations[selected]
    references = [
        (model, control)
        for model in candidates for control in (anchor, legacy, ablations[model])
    ]
    intervals, match_details = evaluate_pairs("validation", val_rows, losses, references)
    gate = gate_rows(intervals, tables["metrics"], selected, anchor, ablation, legacy)
    selected_base = common.blocked_features(val_blocks, selected, val_rows, val_x.index)
    support = dose_support("validation", val_rows, selected_base, fits[selected], history_columns)
    gate.update(history_support=support, met=gate["met"] and support["met"])
    chosen_train = common.blocked_features(train_blocks, selected, train_rows, train_x.index)
    brackets = {column: np.quantile(chosen_train[column], [.1, .9]).tolist() for column in history_columns}
    all_support = []
    for model in candidates:
        features = common.blocked_features(val_blocks, model, val_rows, val_x.index)
        all_support.extend(
            {"model": model, **row}
            for row in dose_support("validation", val_rows, features, fits[model], history_columns)["roles"]
        )
    state = {
        "schema_version": 1, "frozen_at_utc": common.utc_now(), "code_commit": commit,
        "source": sources, "development_inputs": inputs,
        "development_matches": sorted(strokes["match_id"].astype(str).unique().tolist()),
        "anchor": anchor, "legacy": legacy, "candidate_order": list(candidates),
        "selected": selected, "ablation": ablation, "event_order": list(common.EVENTS),
        "feature_transform": transformer.to_state(), "history_columns": list(history_columns),
        "history_brackets": brackets, "development_gate": gate,
        "models": {model: model_objects[model] for model in (anchor, legacy, selected, ablation)},
    }
    tables.update(
        coverage=[*train_coverage, *val_coverage], paired_intervals=intervals, paired_matches=match_details,
        match_history_support=[
            *cohort_boundaries("train", train, train_rows), *cohort_boundaries("validation", validation, val_rows)
        ],
        dose_support=all_support,
        dose_dashboard=dose_dashboard(
            "validation", val_rows, selected_base, brackets, fits[selected],
            probabilities[selected], probabilities[ablation],
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reserve-develop-", dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.mkdir()
        for name, rows in tables.items():
            common.save_csv(staged / f"development_{name}.csv", rows)
        common.save_csv(staged / "anchor_crossfit_matches.csv", audit)
        predictions.to_parquet(staged / "development_predictions.parquet", index=False)
        common.write_json(staged / "selection_frozen.json", state)
        staged.rename(out)
    print(json.dumps({
        "selected": selected, "development_gate": gate,
        "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
    }))


def original_f0_context(name, rows, probabilities, selected, anchor):
    """Apply archived F0 only where its exact historical forecast exists."""
    columns = ["f0_L", "f0_W", "f0_C"]
    if not set(columns).issubset(rows):
        raise ValueError("Historical Shuttle evaluation requires archived F0 probability columns")
    archive = rows[columns].to_numpy(dtype=float)
    mask = np.isfinite(archive).all(axis=1)
    subset = rows.loc[mask]
    if subset.empty or subset["match_id"].nunique() < 2:
        raise ValueError("Historical Shuttle F0 matched cohort is too small")
    view = {model: probability[mask] for model, probability in probabilities.items()}
    view["F0"] = archive[mask]
    tables, losses, predictions = summarize(name, subset, view)
    pairs, details = evaluate_pairs(name, subset, losses, [(selected, "F0"), (anchor, "F0")])
    tables.update(paired_intervals=pairs, paired_matches=details)
    return tables, predictions


def score_frozen(out, state):
    from reserve_data import load_badmintondb_reserve, load_bfmd_reserve, load_shuttle_reserve
    from reserve_features import PREDICTOR_COLUMNS

    selected, ablation, anchor, legacy = (state[k] for k in ("selected", "ablation", "anchor", "legacy"))
    inputs, outputs, predictions = [], {}, []
    accounting = {"bdb_scored": False, "bdb_gate": None}

    def append(tables):
        for name, rows in tables.items():
            outputs.setdefault(name, []).extend(rows)

    def score(raw, name, *, fresh=False, archived_f0=False):
        strokes = zone.normalized_events(raw)
        inputs.extend(shared.input_records(raw))
        predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)]
        rows, coverage = cohort(strokes, predictors, name)
        if fresh and rows["match_id"].nunique() != FRESH_MATCHES:
            raise ValueError("Expected eligible contacts from all nine BadmintonDB matches")
        probabilities, blocks = predict_frozen(state, predictors, rows)
        check_no_dose(blocks[selected], blocks[ablation], state["history_columns"])
        tables, losses, scored = summarize(name, rows, probabilities)
        intervals, matches = evaluate_pairs(
            name, rows, losses, [(selected, reference) for reference in (anchor, ablation, legacy)],
            quantile=FRESH_UPPER_QUANTILE if fresh else .975,
        )
        full = common.blocked_features(blocks, selected, rows, predictors.index)
        support = dose_support(name, rows, full, state["models"][selected], state["history_columns"])
        details = dose_dashboard(
            name, rows, full, state["history_brackets"], state["models"][selected],
            probabilities[selected], probabilities[ablation],
        )
        tables.update(
            coverage=coverage, paired_intervals=intervals, paired_matches=matches,
            match_history_support=cohort_boundaries(name, strokes, rows),
            dose_support=[{"model": selected, **item} for item in support["roles"]],
            dose_dashboard=details,
        )
        append(tables)
        predictions.append(scored)
        if fresh:
            gate = gate_rows(intervals, tables["metrics"], selected, anchor, ablation, legacy)
            gate.update(history_support=support, met=gate["met"] and support["met"])
            accounting.update(bdb_scored=True, bdb_gate=gate)
        if archived_f0:
            context, cases = original_f0_context("shuttle_reused_test_f0_matched", rows, probabilities, selected, anchor)
            append(context)
            predictions.append(cases)

    shuttle = load_shuttle_reserve(split_names=("test",))
    if set(shuttle["split"]) != {"test"} or set(shuttle["match_id"].astype(str)) & set(state["development_matches"]):
        raise ValueError("Expected only the reused Shuttle test matches")
    if shuttle["match_id"].nunique() != 15:
        raise ValueError("Expected the 15 published Shuttle test matches")
    training_inputs = {record["path"]: record["sha256"] for record in state["development_inputs"]}
    for record in shared.input_records(shuttle):
        if training_inputs.get(record["path"]) not in (None, record["sha256"]):
            raise ValueError("Shuttle input changed after the development freeze")
    score(shuttle, "shuttle_reused_test", archived_f0=True)
    bfmd = load_bfmd_reserve()
    if bfmd["match_id"].nunique() != 12:
        raise ValueError("Expected the 12 archived BFMD contextual matches")
    score(bfmd, "bfmd_reused_context")
    if state["development_gate"]["met"]:
        bdb = load_badmintondb_reserve(with_outcomes=True)
        if bdb["match_id"].nunique() != FRESH_MATCHES:
            raise ValueError("The registered nine BadmintonDB matches are required")
        if set(bdb["match_id"].astype(str)) & set(state["development_matches"]):
            raise ValueError("A BadmintonDB match overlaps the Shuttle development set")
        score(bdb, "badmintondb_fresh", fresh=True)
    gate = {
        "selected": selected, "selection_sha256": common.file_digest(out / "selection_frozen.json"),
        "development_gate_met": state["development_gate"]["met"],
        **accounting, "bfmd_context_scored": True,
        "headline_history_passed": bool(accounting["bdb_gate"] and accounting["bdb_gate"]["met"]),
        "completed_at_utc": common.utc_now(),
    }
    return outputs, pd.concat(predictions, ignore_index=True), gate, inputs


def confirm(out, digest):
    freeze = out / "selection_frozen.json"
    if common.file_digest(freeze) != digest:
        raise ValueError("Evaluation requires the immutable development selection SHA256")
    state = json.loads(freeze.read_text(encoding="utf-8"))
    _, sources = source_version()
    if sources != state["source"]:
        raise ValueError("Evaluator source changed after development")
    report = out / "RUN.json"
    if report.exists() or (out / "confirmation").exists():
        raise FileExistsError(f"Post-freeze evaluation already saved at {out}")
    with TemporaryDirectory(prefix=".reserve-confirm-", dir=out.parent) as directory:
        staged = Path(directory) / "confirmation"
        staged.mkdir()
        lock = out / ".confirmation-lock"
        with lock.open("x", encoding="ascii") as stream:
            stream.write(common.utc_now())
        try:
            if report.exists() or (out / "confirmation").exists():
                raise FileExistsError(f"Post-freeze evaluation already saved at {out}")
            tables, predictions, gate, inputs = score_frozen(out, state)
            for name, rows in tables.items():
                common.save_csv(staged / f"{name}.csv", rows)
            predictions.to_parquet(staged / "predictions.parquet", index=False)
            common.write_json(staged / "gate.json", gate)
            manifest = run_manifest(out, state, [*state["development_inputs"], *inputs], staged,
                                    fresh=gate["bdb_scored"])
            stage_manifest = Path(directory) / "RUN.json"
            common.write_json(stage_manifest, manifest)
            staged.rename(out / "confirmation")
            stage_manifest.rename(report)
        finally:
            lock.unlink()
    print(json.dumps(gate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    development = stages.add_parser("develop")
    confirmation = stages.add_parser("confirm")
    confirmation.add_argument("--freeze-sha256", required=True)
    for command in (development, confirmation):
        command.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    else:
        confirm(args.output.resolve(), args.freeze_sha256)


if __name__ == "__main__":
    main()
