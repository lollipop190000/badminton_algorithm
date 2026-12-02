"""Develop and confirm actor-relative rally-ending movement models."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import subprocess
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy.special import expit, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[3]
TOPIC = ROOT / "15_fatigue_natural_transition"
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-movement-end-comparison"
DEFAULT_BFMD = TOPIC / "results/movement_end_inputs/bfmd_contacts.parquet"
KEYS = ["match_id", "set_id", "rally_id", "stroke_no"]
PREDICTORS = (*KEYS, "time", "actor_a", "shot", "a_x", "a_y", "b_x", "b_y")
EVENTS = ("L0", "W1", "C2")
PROBABILITY_SUFFIXES = ("L", "W", "C")
ARCHIVED = ("F0", "F2")
SEED = 20261202
DRAWS = 10_000
INVERSE_PENALTY = 0.05
MIN_IMPROVEMENT = 0.001
PROBABILITY_FLOOR = 1e-15


def design_matrix(features, columns, categories):
    parts = []
    for column in columns:
        values = features[column]
        if column in categories:
            strings = values.astype("string")
            parts.extend(strings.eq(level).fillna(False).to_numpy(dtype=float)
                         for level in categories[column])
        else:
            parts.append(values.to_numpy(dtype=float))
    matrix = np.column_stack(parts)
    if not np.isfinite(matrix).all():
        raise ValueError("Expected finite numeric features on the common cohort")
    return matrix


def train_classifier(features, outcomes):
    if not features.columns.is_unique:
        raise ValueError("Expected unique training feature names")
    columns = features.columns.tolist()
    categories = {
        column: sorted(features[column].dropna().astype(str).unique().tolist())
        for column in columns if not is_numeric_dtype(features[column].dtype)
    }
    matrix = design_matrix(features, columns, categories)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    model = LogisticRegression(C=INVERSE_PENALTY, solver="lbfgs", max_iter=1500, tol=1e-9)
    model.fit(scaled, outcomes)
    state = {
        "columns": columns,
        "category_levels": categories,
        "design_columns": [
            encoded for column in columns
            for encoded in (
                [f"{column}={level}" for level in categories[column]]
                if column in categories else [column]
            )
        ],
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficient": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "iterations": int(model.n_iter_[0]),
    }
    return state, model.classes_.tolist()


def fit_model(features, outcomes):
    """Fit a train-only ridge multinomial model."""
    if set(outcomes) != set(EVENTS):
        raise ValueError("Training must contain all three actor-relative events")
    state, classes = train_classifier(features, outcomes)
    order = [classes.index(event) for event in EVENTS]
    return {
        **state, "likelihood": "multinomial",
        "coefficient": [state["coefficient"][index] for index in order],
        "intercept": [state["intercept"][index] for index in order],
    }


def fit_bilateral(features, outcomes, reserve_prefixes):
    """Estimate actor loss and continuation conditional on a non-loss separately."""
    if set(outcomes) != set(EVENTS):
        raise ValueError("Training must contain all three actor-relative events")
    actor_prefix, receiver_prefix = reserve_prefixes
    actor_columns = [column for column in features if not column.startswith(receiver_prefix)]
    receiver_columns = [column for column in features if not column.startswith(actor_prefix)]
    non_loss = outcomes != "L0"
    actor, _ = train_classifier(features[actor_columns], ~non_loss)
    receiver, _ = train_classifier(
        features.loc[non_loss, receiver_columns], outcomes[non_loss] == "C2"
    )
    return {"likelihood": "bilateral", "loss": actor, "reception": receiver}


def frozen_logits(model, features):
    matrix = design_matrix(features, model["columns"], model["category_levels"])
    scaled = (matrix - model["center"]) / model["scale"]
    return scaled @ np.asarray(model["coefficient"]).T + model["intercept"]


def predict(model, features):
    """Apply a frozen JSON classifier to named columns in the frozen event order."""
    if model["likelihood"] == "bilateral":
        loss = expit(frozen_logits(model["loss"], features).ravel())
        reception = expit(frozen_logits(model["reception"], features).ravel())
        return np.column_stack((loss, (1 - loss) * (1 - reception), (1 - loss) * reception))
    return softmax(frozen_logits(model, features), axis=1)


def stroke_losses(outcomes, probabilities):
    """Return log loss and sum-over-classes Brier score for each stroke."""
    probabilities = np.asarray(probabilities, dtype=float)
    events = np.asarray(outcomes)[:, None] == np.asarray(EVENTS)
    if not (events.sum(axis=1) == 1).all():
        raise ValueError("Unexpected actor-relative outcome in score cohort")
    if (
        probabilities.shape != events.shape or not np.isfinite(probabilities).all()
        or (probabilities < 0).any() or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=2e-6)
    ):
        raise ValueError("Invalid probabilities on common score cohort")
    nll = -np.log(np.maximum(probabilities[events], PROBABILITY_FLOOR))
    brier = np.square(probabilities - events).sum(axis=1)
    return nll, brier


def match_totals(delta, groups):
    return (
        pd.DataFrame({"match_id": np.asarray(groups), "delta": delta})
        .groupby("match_id", sort=True)["delta"].agg(["sum", "size"])
    )


def paired_interval(delta, groups, *, seed=SEED, draws=DRAWS):
    """Resample matched clusters and divide by the stroke count in each draw."""
    totals = match_totals(delta, groups)
    if len(totals) < 2:
        raise ValueError("A paired match interval requires two or more matches")
    indices = np.random.default_rng(seed).integers(0, len(totals), size=(draws, len(totals)))
    loss = totals["sum"].to_numpy()
    count = totals["size"].to_numpy()
    means = loss[indices].sum(axis=1) / count[indices].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "delta": float(loss.sum() / count.sum()),
        "ci_low": float(low),
        "ci_high": float(high),
        "matches": len(totals),
        "strokes": int(count.sum()),
        "match_wins": int((loss < 0).sum()),
        "match_ties": int((loss == 0).sum()),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def clears_gate(result):
    return result["delta"] <= -MIN_IMPROVEMENT and result["ci_high"] < 0


def cohort(strokes, feature_mask, name):
    if strokes.empty or not strokes.index.is_unique or strokes.duplicated(KEYS).any():
        raise ValueError(f"{name} must include unique contacts")
    if not feature_mask.index.equals(strokes.index):
        raise ValueError(f"{name} common feature mask lost contact alignment")
    eligible = strokes["eligible"].astype(bool)
    mask = eligible & feature_mask
    if not mask.any():
        raise ValueError(f"Empty common score cohort: {name}")
    rows = []
    for stage, part in (
        ("all", strokes), ("data_eligible", strokes.loc[eligible]),
        ("common", strokes.loc[mask]),
        ("data_eligible_feature_exclusion", strokes.loc[eligible & ~feature_mask]),
    ):
        rows.append({
            "cohort": name, "stage": stage, "strokes": len(part),
            "matches": part["match_id"].nunique(),
            "rallies": len(part[KEYS[:3]].drop_duplicates()),
            **{event: int((part["event"] == event).sum()) for event in EVENTS},
        })
    return strokes.loc[mask], rows


def blocked_features(blocks, model, rows, predictor_index):
    if not blocks[model].index.equals(predictor_index):
        raise ValueError(f"{model} feature blocks lost contact alignment")
    return blocks[model].loc[rows.index]


def archived_probabilities(rows):
    return {
        model: rows[[f"{model.lower()}_{which}" for which in PROBABILITY_SUFFIXES]]
        .to_numpy(dtype=float)
        for model in ARCHIVED
    }


def summarize(name, rows, probabilities):
    outcomes = rows["event"].to_numpy()
    metrics, classes, losses = [], [], {}
    scored = rows[KEYS + ["event"]].reset_index(drop=True)
    scored.attrs.clear()
    for model, probability in probabilities.items():
        nll, brier = stroke_losses(outcomes, probability)
        losses[model] = {"nll": nll, "brier": brier}
        metrics.append({
            "cohort": name, "model": model, "nll": float(nll.mean()),
            "brier": float(brier.mean()), "strokes": len(rows),
            "matches": rows["match_id"].nunique(),
        })
        for index, event in enumerate(EVENTS):
            observed = outcomes == event
            p = probability[:, index]
            scored[f"{model}_{PROBABILITY_SUFFIXES[index]}"] = p
            classes.append({
                "cohort": name, "model": model, "event": event,
                "observed_strokes": int(observed.sum()),
                "observed_frequency": float(observed.mean()),
                "mean_probability": float(p.mean()),
                "binary_brier": float(np.square(p - observed).mean()),
                "event_conditional_nll": float(nll[observed].mean()) if observed.any() else None,
            })
    scored.insert(0, "cohort", name)
    return metrics, classes, losses, scored


def pairwise(name, rows, losses, model, reference):
    intervals, matches = [], []
    for metric in ("nll", "brier"):
        difference = losses[model][metric] - losses[reference][metric]
        labels = {"cohort": name, "model": model, "reference": reference, "metric": metric}
        intervals.append({**labels, **paired_interval(difference, rows["match_id"])})
        for match, total, count in match_totals(difference, rows["match_id"]).itertuples():
            matches.append({
                **labels, "match_id": match, "strokes": count,
                "sum_delta": total, "delta": total / count,
            })
    return intervals, matches


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_path(path, base=ROOT):
    path = Path(path).resolve()
    return path.relative_to(base).as_posix() if path.is_relative_to(base) else path.name


def file_record(path, base=ROOT):
    path = Path(path).resolve()
    return {"path": text_path(path, base), "bytes": path.stat().st_size, "sha256": file_digest(path)}


def source_version():
    """Verify code came from a commit within the independent research worktree."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    tracked = git("ls-files", "--", text_path(SOURCE)).splitlines()
    required = {text_path(SOURCE / name) for name in ("data.py", "evaluate.py", "features.py", "PROTOCOL.md")}
    if not required.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", text_path(SOURCE)
    ):
        raise ValueError("Commit the evaluation protocol and code before scoring")
    return git("rev-parse", "HEAD"), [file_record(ROOT / path) for path in tracked]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False, lineterminator="\n")


def produce_run_manifest(out, frozen, inputs, bfmd=None, confirmation=None, gate=None, staging=None):
    script = shlex.quote(text_path(Path(__file__)))
    output_arg = shlex.quote(text_path(out))
    command = f"python {script} develop --output {output_arg}"
    artifacts = out if staging is None else staging
    limitations = [
        "All movement measurements are contact-to-contact participant-position proxies.",
        "The official validation split is used for candidate selection.",
        "The former Shuttle test and BFMD were previously used in research; neither is a new blind test.",
        "Predictive associations do not identify physiological fatigue or movement causation.",
    ]
    metrics = (
        "development_metrics.csv; development_paired_intervals.csv; "
        "development_paired_matches.csv; development_predictions.parquet"
    )
    if bfmd is not None:
        command += (
            f" && python {script} confirm --output {output_arg}"
            f" --bfmd {shlex.quote(text_path(bfmd))}"
            f" --freeze-sha256 {file_digest(out / 'selection_frozen.json')}"
        )
        metrics += "; confirmation/metrics.csv; confirmation/paired_intervals.csv; confirmation/gate.json"
        if gate["bfmd_status"] == "sealed_after_historical_gate":
            limitations.append("The historical gate did not pass; BFMD outcomes were not opened.")
    else:
        limitations.append("The development gate did not pass; confirmation outcomes were not scored.")
    outputs = [
        file_record(path, artifacts) for path in sorted(artifacts.iterdir())
        if path.is_file() and not path.name.startswith(".")
    ]
    if confirmation is not None:
        outputs.extend(
            {**file_record(path, confirmation), "path": f"confirmation/{path.name}"}
            for path in sorted(confirmation.iterdir()) if path.is_file()
        )
    return {
        "schema_version": 1,
        "run_id": out.name,
        "status": "completed",
        "code_commit": frozen["code_commit"],
        "command": command,
        "reproduction": "Use a fresh output directory and supply the SHA256 printed by its develop stage.",
        "seed": SEED,
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl"
            )},
        },
        "inputs": list({(item["path"], item["sha256"]): item for item in inputs}.values()),
        "config": file_record(SOURCE / "PROTOCOL.md"),
        "split": "Official Shuttle train and validation grouped by match; untouched in this development "
                 "round: reused Shuttle test and independent-source BFMD.",
        "metrics": metrics,
        "outputs": outputs,
        "limitations": limitations,
    }


def develop(out):
    from data import load_shuttle
    from features import (
        ABLATIONS, BILATERAL_ACTOR_PREFIX, BILATERAL_MODELS, BILATERAL_RECEIVER_PREFIX,
        CANDIDATES, fit_features, valid_feature_rows,
    )

    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    if len(CANDIDATES) != 10 or len(set(CANDIDATES)) != 10 or "B" in CANDIDATES:
        raise ValueError("Expected ten registered movement families and one common control")
    code_commit, source_files = source_version()
    strokes = load_shuttle(("train", "validation"))
    inputs = [file_record(path) for path in strokes.attrs["inputs"]]
    if set(strokes["split"]) != {"train", "validation"}:
        raise ValueError("Development may receive only train and validation records")
    train = strokes.loc[strokes["split"] == "train"]
    validation = strokes.loc[strokes["split"] == "validation"]
    if set(train["match_id"]) & set(validation["match_id"]):
        raise ValueError("A Shuttle match crossed the development split")
    train_x, validation_x = (part.loc[:, list(PREDICTORS)] for part in (train, validation))
    train_rows, train_coverage = cohort(train, valid_feature_rows(train_x), "train")
    val_rows, val_coverage = cohort(validation, valid_feature_rows(validation_x), "validation")
    features = fit_features(train_x)
    model_names = ["B", *CANDIDATES]
    train_blocks = features.transform(train_x, models=model_names)
    val_blocks = features.transform(validation_x, models=model_names)

    def fit_registered(name, blocks):
        training = blocked_features(blocks, name, train_rows, train_x.index)
        outcomes = train_rows["event"].to_numpy()
        if name in BILATERAL_MODELS:
            return fit_bilateral(
                training, outcomes, (BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX)
            )
        return fit_model(training, outcomes)

    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        with ThreadPoolExecutor(max_workers=3) as pool:
            fits = pool.map(lambda name: fit_registered(name, train_blocks), model_names)
            all_models = dict(zip(model_names, fits, strict=True))
    probabilities = {
        name: predict(
            model, blocked_features(val_blocks, name, val_rows, validation_x.index)
        )
        for name, model in all_models.items()
    }
    probabilities.update(archived_probabilities(val_rows))
    metrics, classes, losses, predictions = summarize("validation", val_rows, probabilities)
    registered_order = {name: idx for idx, name in enumerate(CANDIDATES)}
    sorted_candidates = sorted(
        (row for row in metrics if row["model"] in registered_order),
        key=lambda row: (row["nll"], row["brier"], registered_order[row["model"]]),
    )
    for rank, row in enumerate(sorted_candidates, 1):
        row["candidate_rank"] = rank
    selected = sorted_candidates[0]["model"]
    primary = {}
    intervals, matches = [], []
    for name in CANDIDATES:
        pairs, per_match = pairwise("validation", val_rows, losses, name, "B")
        intervals.extend(pairs)
        matches.extend(per_match)
        primary[name] = pairs[0]
    gate = primary[selected]
    frozen_models = {name: all_models[name] for name in ("B", "geometry", selected)}
    ablation = ABLATIONS.get(selected)
    if ablation is not None and ablation not in all_models:
        ablation_train = features.transform(train_x, models=[ablation])
        ablation_val = features.transform(validation_x, models=[ablation])
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("error", ConvergenceWarning)
            frozen_models[ablation] = fit_registered(ablation, ablation_train)
        ablated_metrics, ablated_classes, ablated_losses, ablated_predictions = summarize(
            "validation", val_rows, {ablation: predict(
                frozen_models[ablation],
                blocked_features(ablation_val, ablation, val_rows, validation_x.index),
            )}
        )
        metrics.extend(ablated_metrics)
        classes.extend(ablated_classes)
        losses.update(ablated_losses)
        predictions = predictions.join(
            ablated_predictions[[f"{ablation}_{which}" for which in PROBABILITY_SUFFIXES]]
        )
    elif ablation is not None:
        frozen_models[ablation] = all_models[ablation]
    for reference in dict.fromkeys((ablation, "geometry")):
        if reference is None or reference in ("B", selected):
            continue
        pairs, per_match = pairwise("validation", val_rows, losses, selected, reference)
        intervals.extend(pairs)
        matches.extend(per_match)
    frozen = {
        "schema_version": 1, "frozen_at_utc": utc_now(), "code_commit": code_commit,
        "source": source_files, "development_inputs": inputs,
        "development_matches": sorted(strokes["match_id"].astype(str).unique().tolist()),
        "event_order": list(EVENTS), "candidate_order": list(CANDIDATES),
        "inverse_ridge_penalty": INVERSE_PENALTY, "selected": selected, "ablation": ablation,
        "development_gate": {**gate, "met": clears_gate(gate)},
        "feature_transform": features.to_state(), "models": frozen_models,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".movement-develop-", dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.mkdir()
        save_csv(staged / "development_metrics.csv", [*sorted_candidates, *(
            row for row in metrics if row["model"] not in registered_order
        )])
        save_csv(staged / "development_per_class.csv", classes)
        save_csv(staged / "development_paired_intervals.csv", intervals)
        save_csv(staged / "development_paired_matches.csv", matches)
        save_csv(staged / "development_coverage.csv", [*train_coverage, *val_coverage])
        predictions.to_parquet(staged / "development_predictions.parquet", index=False)
        write_json(staged / "selection_frozen.json", frozen)
        if not frozen["development_gate"]["met"]:
            write_json(staged / "RUN.json", produce_run_manifest(out, frozen, inputs, staging=staged))
        staged.rename(out)
    print(json.dumps({
        "selected": selected, "development_gate_met": clears_gate(gate),
        "development_delta_vs_B": gate["delta"], "development_ci_high": gate["ci_high"],
        "freeze_sha256": file_digest(out / "selection_frozen.json"),
    }))


def score_confirmation(frozen, out, bfmd):
    from data import load_bfmd, load_shuttle
    from features import FeatureTransformer, valid_feature_rows

    features = FeatureTransformer.from_state(frozen["feature_transform"])
    selected, ablation = frozen["selected"], frozen["ablation"]
    shuttle = load_shuttle(("test",))
    if set(shuttle["split"]) != {"test"}:
        raise ValueError("Shuttle confirmation may receive only reused test records")
    if set(shuttle["match_id"].astype(str)) & set(frozen["development_matches"]):
        raise ValueError("A Shuttle match crossed the confirmation split")
    inputs = [file_record(path) for path in shuttle.attrs["inputs"]]
    expected_shuttle = {item["path"]: item["sha256"] for item in frozen["development_inputs"]}
    for item in inputs:
        if expected_shuttle.get(item["path"]) not in (None, item["sha256"]):
            raise ValueError("Shuttle input changed after a development fit")
    metrics, classes, coverage, intervals, matches, predictions, gate_values = (
        [], [], [], [], [], [], []
    )
    def score_cohort(name, strokes, archived):
        predictors = strokes.loc[:, list(PREDICTORS)]
        rows, ledger = cohort(strokes, valid_feature_rows(predictors), name)
        coverage.extend(ledger)
        blocks = features.transform(predictors, models=list(frozen["models"]))
        probability = {
            model: predict(fit, blocked_features(blocks, model, rows, predictors.index))
            for model, fit in frozen["models"].items()
        }
        references = ["B", "geometry", ablation]
        if archived:
            probability.update(archived_probabilities(rows))
            references.extend(ARCHIVED)
        cohort_metrics, cohort_classes, losses, pred = summarize(name, rows, probability)
        metrics.extend(cohort_metrics)
        classes.extend(cohort_classes)
        predictions.append(pred)
        for reference in dict.fromkeys(references):
            if reference is None or reference == selected:
                continue
            pair_intervals, pair_matches = pairwise(name, rows, losses, selected, reference)
            intervals.extend(pair_intervals)
            matches.extend(pair_matches)
            if reference in ("B", "F0"):
                gate_values.append({**pair_intervals[0], "met": clears_gate(pair_intervals[0])})

    score_cohort("shuttle_reused_test", shuttle, archived=True)
    history_met = all(row["met"] for row in gate_values)
    bfmd_status = "sealed_after_historical_gate"
    if history_met:
        external = load_bfmd(bfmd)
        inputs.extend(file_record(path) for path in external.attrs["inputs"])
        score_cohort("bfmd_external", external, archived=False)
        bfmd_status = "scored"
    gate = {
        "selected": selected,
        "selection_sha256": file_digest(out / "selection_frozen.json"),
        "minimum_nll_improvement": MIN_IMPROVEMENT,
        "requires_ci_high_below_zero": True, "comparisons": gate_values,
        "historical_gate_met": history_met,
        "bfmd_status": bfmd_status,
        "all_prespecified_comparisons_met": (
            len(gate_values) == 3 and all(row["met"] for row in gate_values)
        ),
        "completed_at_utc": utc_now(),
    }
    tables = {
        "metrics": metrics, "per_class": classes, "coverage": coverage,
        "paired_intervals": intervals, "paired_matches": matches,
    }
    return tables, pd.concat(predictions, ignore_index=True), gate, inputs


def confirm(out, bfmd, expected_freeze_sha):
    freeze_path = out / "selection_frozen.json"
    if file_digest(freeze_path) != expected_freeze_sha:
        raise ValueError("Confirmation requires the development freeze SHA256")
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not frozen["development_gate"]["met"]:
        raise ValueError("Development gate failed; confirmation outcomes are sealed")
    if (out / "RUN.json").exists() or (out / "confirmation").exists():
        raise FileExistsError(f"Confirmation already saved at {out}")
    _, current_sources = source_version()
    if current_sources != frozen["source"]:
        raise ValueError("Evaluation source changed after model selection")
    if not bfmd.is_file():
        raise FileNotFoundError(bfmd)
    with TemporaryDirectory(prefix=".movement-confirm-", dir=out.parent) as temporary:
        staged = Path(temporary) / "confirmation"
        staged.mkdir()
        lock = out / ".confirmation-lock"
        with lock.open("x", encoding="ascii") as stream:
            stream.write(utc_now())
        try:
            if (out / "RUN.json").exists() or (out / "confirmation").exists():
                raise FileExistsError(f"Confirmation already saved at {out}")
            tables, predictions, gate, inputs = score_confirmation(frozen, out, bfmd)
            for name, rows in tables.items():
                save_csv(staged / f"{name}.csv", rows)
            predictions.to_parquet(staged / "predictions.parquet", index=False)
            write_json(staged / "gate.json", gate)
            manifest = produce_run_manifest(
                out, frozen, [*frozen["development_inputs"], *inputs], bfmd, staged, gate
            )
            manifest_path = Path(temporary) / "RUN.json"
            write_json(manifest_path, manifest)
            staged.rename(out / "confirmation")
            manifest_path.rename(out / "RUN.json")
        finally:
            lock.unlink()
    print(json.dumps(gate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    development = stages.add_parser("develop")
    confirmation = stages.add_parser("confirm")
    for stage in (development, confirmation):
        stage.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    confirmation.add_argument("--freeze-sha256", required=True)
    confirmation.add_argument("--bfmd", type=Path, default=DEFAULT_BFMD)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    else:
        confirm(args.output.resolve(), args.bfmd.resolve(), args.freeze_sha256)


if __name__ == "__main__":
    main()
