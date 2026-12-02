"""Compare frozen, source-portable timing and action models for rally termination."""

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
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent))
from movement_end import evaluate as common  # noqa: E402

ROOT = common.ROOT
TOPIC = common.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-portable-end-comparison"
CONTROL, ACTION_CONTROL = "Bp", "A0"
EXTERNAL_MATCHES = 9
FRESH_UPPER_QUANTILE = 0.9875
MINIMUM_STROKE = 4


def match_comparison(delta, groups, *, upper_quantile=0.975, exact=False):
    """Pool stroke losses while resampling matched clusters and track match leverage."""
    totals = common.match_totals(delta, groups)
    if len(totals) < 2:
        raise ValueError("A paired match interval requires two or more matches")
    losses = totals["sum"].to_numpy()
    sizes = totals["size"].to_numpy()
    n = len(totals)
    draws = np.random.default_rng(common.SEED).integers(0, n, size=(common.DRAWS, n))
    bootstrap = losses[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    bounds = np.quantile(bootstrap, [1 - upper_quantile, upper_quantile])
    pooled, strokes = losses.sum(), sizes.sum()
    wins = int((losses < 0).sum())
    ties = int((losses == 0).sum())
    result = {
        "delta": float(pooled / strokes), "ci_low": float(bounds[0]), "ci_high": float(bounds[1]),
        "upper_quantile": upper_quantile, "strokes": int(strokes), "matches": n,
        "match_wins": wins, "match_ties": ties, "match_mean_delta": float(np.mean(losses / sizes)),
        "bootstrap_draws": common.DRAWS, "bootstrap_seed": common.SEED,
    }
    if exact:
        if n > 16:
            raise ValueError("Exact sign-flip enumeration is limited to 16 matches")
        masks = np.arange(2 ** n, dtype="uint64")[:, None] >> np.arange(n, dtype="uint64")
        assignments = 1.0 - 2.0 * (masks & 1)
        flipped = assignments @ losses
        rounding = 1e-12 * np.max(np.abs(flipped))
        result.update({
            "sign_p_one_sided": float(binomtest(wins, n - ties, alternative="greater").pvalue)
            if n > ties else 1.0,
            "sign_flip_p_one_sided": float(np.mean(flipped <= pooled + rounding)),
            "sign_flip_assignments": int(len(assignments)),
        })
    details = [{
        "match_id": match, "strokes": int(size), "sum_delta": float(loss),
        "delta": float(loss / size),
        "leave_one_out_delta": float((pooled - loss) / (strokes - size)),
    } for match, loss, size in totals.itertuples()]
    return result, details


def compare(name, rows, losses, model, reference, *, fresh=False):
    summaries, details = [], []
    for metric in ("nll", "brier"):
        labels = {"cohort": name, "model": model, "reference": reference, "metric": metric}
        result, per_match = match_comparison(
            losses[model][metric] - losses[reference][metric], rows["match_id"],
            upper_quantile=FRESH_UPPER_QUANTILE if fresh else 0.975, exact=fresh,
        )
        summaries.append({**labels, **result})
        details.extend({**labels, **match} for match in per_match)
    return summaries, details


def source_version():
    """Record the portable protocol, implementation and imported common primitives."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    own_path = common.text_path(SOURCE)
    shared = [common.text_path(SOURCE.parent / "movement_end" / name)
              for name in ("evaluate.py", "data.py")]
    required = {f"{own_path}/{name}" for name in (
        "PROTOCOL.md", "evaluate_portable.py", "portable_features.py", "external_bdb.py"
    )} | set(shared)
    tracked = git("ls-files", "--", own_path, *shared).splitlines()
    if not required.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", own_path, *shared
    ):
        raise ValueError("Commit the portable evaluation protocol and source before scoring")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / path) for path in tracked]


def input_records(strokes):
    return [common.file_record(path) for path in strokes.attrs["inputs"]]


def shuttle_rows(strokes, allowed):
    if set(strokes["split"]) != set(allowed):
        raise ValueError(f"Expected only Shuttle splits {allowed}")
    # Match the portable source schema without conditioning on prior target-zone labels.
    return strokes.assign(eligible=strokes["source_class_known"].astype(bool))


def timing_mask(predictors):
    from portable_features import valid_feature_rows

    return predictors["stroke_no"].ge(MINIMUM_STROKE) & valid_feature_rows(predictors)


def partial_bounds(typed_deltas, untyped_deltas_by_action):
    """Pool lower/upper paired losses over per-contact joint action possibilities."""
    lower = untyped_deltas_by_action.min(axis=0)
    upper = untyped_deltas_by_action.max(axis=0)
    n = len(typed_deltas) + len(lower)
    typed_total = typed_deltas.sum()
    return {
        "strokes": n, "typed_strokes": len(typed_deltas), "untyped_strokes": len(lower),
        "lower_delta_nll": float((typed_total + lower.sum()) / n),
        "upper_delta_nll": float((typed_total + upper.sum()) / n),
    }, lower, upper


def untyped_sensitivity(strokes, typed_loss_delta, transformer, frozen):
    from portable_features import PREDICTOR_COLUMNS, SHOT_FAMILIES

    predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)].copy()
    hypotheses = tuple(shot for shot in SHOT_FAMILIES if shot != "serve")
    if len(hypotheses) != 8:
        raise ValueError("Expected eight registered court-play action hypotheses")
    untyped = predictors["shot"].isna()
    group_last = strokes.groupby(common.KEYS[:-1])["stroke_no"].transform("max")
    if not (strokes.loc[untyped, "stroke_no"] == group_last.loc[untyped]).all():
        raise ValueError("An untyped contact precedes another recorded contact")
    if not strokes.loc[untyped, "event"].isin(["L0", "W1"]).all():
        raise ValueError("Expected untyped external contacts to be terminal")
    names = (frozen["selected"], CONTROL)
    differences = {}
    details = pd.DataFrame()
    if untyped.any():
        common_mask = None
        for action in hypotheses:
            predictors.loc[untyped, "shot"] = action
            score_mask = untyped & timing_mask(predictors)
            if common_mask is None:
                common_mask = score_mask
            elif not common_mask.equals(score_mask):
                raise ValueError("Action sensitivity cohorts must be identical")
            if not score_mask.any():
                break
            rows = strokes.loc[score_mask]
            blocks = transformer.transform(predictors, models=names)
            losses = {
                model: common.stroke_losses(
                    rows["event"].to_numpy(),
                    common.predict(frozen["models"][model], blocks[model].loc[rows.index]),
                )[0]
                for model in names
            }
            differences[action] = losses[names[0]] - losses[CONTROL]
        details = strokes.loc[common_mask, [*common.KEYS, "event"]].reset_index(drop=True)
    for action in hypotheses:
        details[f"delta_if_{action}"] = differences.get(action, [])
    summary, lower, upper = partial_bounds(
        typed_loss_delta, details[[f"delta_if_{action}" for action in hypotheses]].to_numpy().T
    )
    details["lower_delta_nll"] = lower
    details["upper_delta_nll"] = upper
    summary.update({
        "cohort": "badmintondb_fresh", "model": names[0], "reference": CONTROL,
        "untyped_raw_contacts": int(untyped.sum()), "action_hypotheses": len(hypotheses),
    })
    return [summary], details.to_dict(orient="records")


def fresh_match_inventory(strokes):
    inventory = json.loads((SOURCE / "badmintondb_inventory.json").read_text(encoding="utf-8"))
    rows = []
    for item in inventory:
        name = Path(item["path"]).stem
        match, event = name.split("-MS-", 1)
        year, week, match_stage = match.split("-", 2)
        tournament = event.split("(JPN)-", 1)[1].split("-1080p", 1)[0]
        rows.append({
            "match_id": match, "edition_year": int(year), "iso_week": int(week),
            "source_stage": match_stage, "tournament": tournament,
        })
    if {row["match_id"] for row in rows} != set(strokes["match_id"]):
        raise ValueError("BadmintonDB scored matches do not match the frozen inventory")
    return rows


def probability_metrics(name, rows, probabilities):
    metrics, classes, losses, predictions = common.summarize(name, rows, probabilities)
    match_metrics = []
    for item in metrics:
        result = losses[item["model"]]
        by_match = pd.DataFrame({
            "match_id": rows["match_id"].to_numpy(), "nll": result["nll"], "brier": result["brier"],
        }).groupby("match_id", sort=True).agg(
            strokes=("nll", "size"), nll=("nll", "mean"), brier=("brier", "mean")
        )
        item["match_mean_nll"] = float(by_match["nll"].mean())
        item["match_mean_brier"] = float(by_match["brier"].mean())
        match_metrics.extend(
            {"cohort": name, "model": item["model"], **row}
            for row in by_match.reset_index().to_dict(orient="records")
        )
    return metrics, classes, losses, predictions, match_metrics


def save_manifest(out, artifacts, frozen, inputs, *, confirmation=None, external=None):
    script = shlex.quote(common.text_path(Path(__file__)))
    target = shlex.quote(common.text_path(out))
    command = f"python {script} develop --output {target}"
    summaries = (
        "development_metrics.csv; development_paired_intervals.csv; development_paired_matches.csv; "
        "development_predictions.parquet; training_crossfit_matches.csv"
    )
    limitations = [
        "Portable predictors measure contact timing and action labels. Movement demand imputed "
        "from Shuttle training contact locations is not measured external motion or physiology.",
        "Observation and terminal-label conventions differ by source.",
        "The fresh fixed BadmintonDB cohort consists of nine matches from one player pairing.",
        "Shuttle reused test and BFMD are contextual after the fresh comparison.",
    ]
    if confirmation is None:
        limitations.append("The development gate did not meet both requirements; fresh predictions were not scored.")
    else:
        command += (
            f" && python {script} confirm --output {target}"
            f" --freeze-sha256 {common.file_digest(out / 'selection_frozen.json')}"
        )
        if external is not None:
            command += " --external " + shlex.quote(common.text_path(external))
        summaries += "; confirmation/metrics.csv; confirmation/paired_intervals.csv; confirmation/gate.json"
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
        "code_commit": frozen["code_commit"], "seed": common.SEED, "command": command,
        "reproduction": "Use a unique run directory and pass its newly printed freeze SHA256 to confirm.",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl"
            )},
        },
        "inputs": list({(item["path"], item["sha256"]): item for item in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"), "metrics": summaries,
        "split": "Official Shuttle match train and validation only in development. "
                 "BadmintonDB fresh, Shuttle reused test and BFMD contextual in confirmation.",
        "outputs": outputs, "limitations": limitations,
    }


def develop(out):
    from movement_end.data import load_shuttle
    from portable_features import (
        ABLATIONS, BILATERAL_ACTOR_PREFIX, BILATERAL_MODELS, BILATERAL_RECEIVER_PREFIX,
        CANDIDATES, MEMORY_MODELS, PREDICTOR_COLUMNS, TRAINING_COLUMNS, fit_features,
    )

    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    if len(CANDIDATES) != 10 or len(set(CANDIDATES)) != 10:
        raise ValueError("Expected ten registered portable mechanisms")
    code_commit, sources = source_version()
    loaded = load_shuttle(("train", "validation"))
    inputs = input_records(loaded)
    strokes = shuttle_rows(loaded, ("train", "validation"))
    train = strokes.loc[strokes["split"] == "train"]
    validation = strokes.loc[strokes["split"] == "validation"]
    if set(train["match_id"]) & set(validation["match_id"]):
        raise ValueError("A match crossed the development split")
    training_x = train.loc[:, list(TRAINING_COLUMNS)]
    validation_x = validation.loc[:, list(PREDICTOR_COLUMNS)]
    train_rows, train_coverage = common.cohort(train, timing_mask(training_x), "train")
    val_rows, val_coverage = common.cohort(validation, timing_mask(validation_x), "validation")
    transformer = fit_features(training_x)
    model_names = (CONTROL, ACTION_CONTROL, *CANDIDATES)
    outcomes = train_rows["event"].to_numpy()

    def fit_one(name, blocks):
        matrix = common.blocked_features(blocks, name, train_rows, training_x.index)
        if name in BILATERAL_MODELS:
            return common.fit_bilateral(
                matrix, outcomes, (BILATERAL_ACTOR_PREFIX, BILATERAL_RECEIVER_PREFIX)
            )
        return common.fit_model(matrix, outcomes)

    train_blocks = transformer.transform(training_x, models=model_names, crossfit=True)
    val_blocks = transformer.transform(validation_x, models=model_names)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        with ThreadPoolExecutor(max_workers=3) as workers:
            models = dict(zip(model_names, workers.map(lambda name: fit_one(name, train_blocks),
                                                       model_names), strict=True))
    probabilities = {
        name: common.predict(model, common.blocked_features(val_blocks, name, val_rows, validation_x.index))
        for name, model in models.items()
    }
    del train_blocks, val_blocks
    metrics, classes, losses, predictions, match_metrics = probability_metrics(
        "validation", val_rows, probabilities
    )
    order = {name: index for index, name in enumerate(CANDIDATES)}
    ranked = sorted(
        (row for row in metrics if row["model"] in order),
        key=lambda row: (row["nll"], row["brier"], order[row["model"]]),
    )
    for rank, row in enumerate(ranked, 1):
        row["candidate_rank"] = rank
    selected = ranked[0]["model"]
    ablation = ABLATIONS.get(selected)
    if ablation is not None and ablation not in models:
        train_ref = transformer.transform(training_x, models=[ablation], crossfit=True)
        val_ref = transformer.transform(validation_x, models=[ablation])
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("error", ConvergenceWarning)
            models[ablation] = fit_one(ablation, train_ref)
        new_rows = probability_metrics("validation", val_rows, {
            ablation: common.predict(
                models[ablation], common.blocked_features(val_ref, ablation, val_rows, validation_x.index)
            ),
        })
        new_metrics, new_classes, new_losses, new_predictions, new_matches = new_rows
        metrics.extend(new_metrics)
        classes.extend(new_classes)
        losses.update(new_losses)
        predictions = predictions.join(
            new_predictions[[f"{ablation}_{which}" for which in common.PROBABILITY_SUFFIXES]]
        )
        match_metrics.extend(new_matches)
    comparisons = [(name, CONTROL) for name in CANDIDATES]
    comparisons.append((selected, ACTION_CONTROL))
    if ablation is not None and ablation not in (CONTROL, ACTION_CONTROL, selected):
        comparisons.extend(((selected, ablation), (ablation, CONTROL)))
    intervals, paired_matches = [], []
    for model, reference in comparisons:
        pairs, matches = compare("validation", val_rows, losses, model, reference)
        intervals.extend(pairs)
        paired_matches.extend(matches)
    gate = next(row for row in intervals if row["model"] == selected and row["reference"] == CONTROL
                and row["metric"] == "nll")
    frozen_names = tuple(name for name in dict.fromkeys((CONTROL, ACTION_CONTROL, selected, ablation))
                         if name is not None)
    frozen = {
        "schema_version": 1, "frozen_at_utc": common.utc_now(), "code_commit": code_commit,
        "source": sources, "development_inputs": inputs,
        "development_matches": sorted(strokes["match_id"].astype(str).unique().tolist()),
        "selected": selected, "ablation": ablation, "event_order": list(common.EVENTS),
        "selected_adds_memory": selected in MEMORY_MODELS,
        "candidate_order": list(CANDIDATES), "feature_transform": transformer.to_state(),
        "classifier_inverse_penalty": common.INVERSE_PENALTY,
        "development_gate": {**gate, "met": common.clears_gate(gate)},
        "models": {name: models[name] for name in frozen_names},
    }
    audit = transformer.training_audit()
    if sorted(row["match_id"] for row in audit) != sorted(train["match_id"].astype(str).unique()):
        raise ValueError("Portable cross-fit audit must account for every training match once")
    tables = {
        "development_metrics": [*ranked, *(row for row in metrics if row["model"] not in order)],
        "development_per_class": classes, "development_coverage": [*train_coverage, *val_coverage],
        "development_paired_intervals": intervals, "development_paired_matches": paired_matches,
        "development_match_metrics": match_metrics, "training_crossfit_matches": audit,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".portable-develop-", dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        staged.mkdir()
        for name, rows in tables.items():
            common.save_csv(staged / f"{name}.csv", rows)
        predictions.to_parquet(staged / "development_predictions.parquet", index=False)
        common.write_json(staged / "selection_frozen.json", frozen)
        if not frozen["development_gate"]["met"]:
            common.write_json(staged / "RUN.json", save_manifest(out, staged, frozen, inputs))
        staged.rename(out)
    print(json.dumps({
        "selected": selected, "development_gate_met": frozen["development_gate"]["met"],
        "development_delta_vs_Bp": gate["delta"], "development_ci_high": gate["ci_high"],
        "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
    }))


def score_frozen(out, frozen, external_path):
    from external_bdb import load_badmintondb
    from movement_end.data import load_bfmd, load_shuttle
    from portable_features import FeatureTransformer, PREDICTOR_COLUMNS

    transformer = FeatureTransformer.from_state(frozen["feature_transform"])
    selected, ablation = frozen["selected"], frozen["ablation"]
    comparisons = [(selected, CONTROL), (selected, ACTION_CONTROL)]
    if ablation is not None and ablation not in (CONTROL, ACTION_CONTROL, selected):
        comparisons.extend(((selected, ablation), (ablation, CONTROL)))
    inputs, predictions, primary, memory = [], [], [], []
    tables = {name: [] for name in (
        "metrics", "per_class", "coverage", "paired_intervals", "paired_matches", "match_metrics"
    )}

    def score(name, strokes, fresh=False):
        predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)]
        rows, coverage = common.cohort(strokes, timing_mask(predictors), name)
        if fresh and rows["match_id"].nunique() != EXTERNAL_MATCHES:
            raise ValueError("All nine fixed BadmintonDB matches require common eligible contacts")
        blocks = transformer.transform(predictors, models=list(frozen["models"]))
        model_probabilities = {
            model: common.predict(fit, common.blocked_features(blocks, model, rows, predictors.index))
            for model, fit in frozen["models"].items()
        }
        metrics, classes, losses, scored, by_match = probability_metrics(name, rows, model_probabilities)
        tables["coverage"].extend(coverage)
        tables["metrics"].extend(metrics)
        tables["per_class"].extend(classes)
        tables["match_metrics"].extend(by_match)
        predictions.append(scored)
        for model, reference in comparisons:
            pair, grouped = compare(name, rows, losses, model, reference, fresh=fresh)
            tables["paired_intervals"].extend(pair)
            tables["paired_matches"].extend(grouped)
            if fresh and model == selected and reference in (CONTROL, ACTION_CONTROL):
                primary.append({**pair[0], "met": common.clears_gate(pair[0])})
            if fresh and model == selected and reference == ablation and frozen["selected_adds_memory"]:
                memory.append({**pair[0], "met": common.clears_gate(pair[0])})
        return losses

    external = load_badmintondb(external_path)
    if external["match_id"].nunique() != EXTERNAL_MATCHES:
        raise ValueError("Unexpected number of fixed BadmintonDB matches")
    if set(external["match_id"].astype(str)) & set(frozen["development_matches"]):
        raise ValueError("A fresh BadmintonDB match overlaps Shuttle development")
    inputs.extend(input_records(external))
    tables["badmintondb_match_inventory"] = fresh_match_inventory(external)
    fresh_losses = score("badmintondb_fresh", external, fresh=True)
    bounds, details = untyped_sensitivity(
        external, fresh_losses[selected]["nll"] - fresh_losses[CONTROL]["nll"],
        transformer, frozen,
    )
    tables["partial_identification_bounds"] = bounds
    if details:
        tables["partial_identification_per_fault"] = details
    shuttle = load_shuttle(("test",))
    if set(shuttle["match_id"].astype(str)) & set(frozen["development_matches"]):
        raise ValueError("A historical test match overlaps Shuttle development")
    historical_input = input_records(shuttle)
    expected = {item["path"]: item["sha256"] for item in frozen["development_inputs"]}
    if any(expected.get(item["path"]) not in (None, item["sha256"]) for item in historical_input):
        raise ValueError("Shuttle inputs changed after the frozen fit")
    inputs.extend(historical_input)
    score("shuttle_reused_test_context", shuttle_rows(shuttle, ("test",)))
    bfmd = load_bfmd()
    inputs.extend(input_records(bfmd))
    score("bfmd_external_context", bfmd)
    all_primary = len(primary) == 2 and all(row["met"] for row in primary)
    gate = {
        "selected": selected, "selection_sha256": common.file_digest(out / "selection_frozen.json"),
        "primary_prespecified_compared": primary, "all_prespecified_comparisons_met": all_primary,
        "paired_lower_nll_required": common.MIN_IMPROVEMENT,
        "paired_upper_quantile": FRESH_UPPER_QUANTILE, "paired_ci_high_must_be_negative": True,
        "additional_memory_comparison": memory,
        "incremental_memory_supported": all_primary and bool(memory) and all(row["met"] for row in memory),
        "completed_at_utc": common.utc_now(),
    }
    return tables, pd.concat(predictions, ignore_index=True), gate, inputs


def confirm(out, expected_freeze_sha, external_path):
    freeze_path = out / "selection_frozen.json"
    if common.file_digest(freeze_path) != expected_freeze_sha:
        raise ValueError("Confirmation requires the portable development freeze SHA256")
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not frozen["development_gate"]["met"]:
        raise ValueError("Development gate failed; fresh confirmation outcomes are sealed")
    if (out / "RUN.json").exists() or (out / "confirmation").exists():
        raise FileExistsError(f"Confirmation already saved at {out}")
    _, sources = source_version()
    if sources != frozen["source"]:
        raise ValueError("Portable source changed after selection")
    with TemporaryDirectory(prefix=".portable-confirm-", dir=out.parent) as temporary:
        staged = Path(temporary) / "confirmation"
        staged.mkdir()
        lock = out / ".confirmation-lock"
        with lock.open("x", encoding="ascii") as stream:
            stream.write(common.utc_now())
        try:
            if (out / "RUN.json").exists() or (out / "confirmation").exists():
                raise FileExistsError(f"Confirmation already saved at {out}")
            tables, predictions, gate, inputs = score_frozen(out, frozen, external_path)
            for name, rows in tables.items():
                common.save_csv(staged / f"{name}.csv", rows)
            predictions.to_parquet(staged / "predictions.parquet", index=False)
            common.write_json(staged / "gate.json", gate)
            manifest = save_manifest(
                out, out, frozen, [*frozen["development_inputs"], *inputs],
                confirmation=staged, external=external_path,
            )
            manifest_path = Path(temporary) / "RUN.json"
            common.write_json(manifest_path, manifest)
            staged.rename(out / "confirmation")
            manifest_path.rename(out / "RUN.json")
        finally:
            lock.unlink()
    print(json.dumps(gate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    develop_stage = stages.add_parser("develop")
    confirm_stage = stages.add_parser("confirm")
    for stage in (develop_stage, confirm_stage):
        stage.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    confirm_stage.add_argument("--freeze-sha256", required=True)
    confirm_stage.add_argument("--external", type=Path, help="Override the pinned source data directory")
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    else:
        confirm(args.output.resolve(), args.freeze_sha256, args.external)


if __name__ == "__main__":
    main()
