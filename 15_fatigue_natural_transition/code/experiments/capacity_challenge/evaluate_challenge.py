"""Evaluate the prespecified fatigue-by-incoming-task mechanism on observed contacts."""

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

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "fatigue_reserve"))
sys.path.insert(0, str(SOURCE.parent / "observed_reserve"))
import evaluate_reserve as reserve  # noqa: E402
from evaluate_observed import encode, encode_fit, fit_composite  # noqa: E402
from reserve_data import load_shuttle_reserve  # noqa: E402

from challenge_features import (
    ABLATIONS, CANDIDATES, CONTROL, HISTORY_COLUMNS, LEGACY, PREDICTOR_COLUMNS, PRIMARY,
    ChallengeTransformer, fit_features, portable_prior_matrix, valid_feature_rows,
)

common = reserve.common
ROOT, TOPIC = reserve.ROOT, reserve.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-capacity-challenge-comparison"
ARM_NAMES = (CONTROL, *CANDIDATES, *ABLATIONS.values())
PRIMARY_ARMS = (LEGACY, CONTROL, PRIMARY, ABLATIONS[PRIMARY])
DEV_UPPER = .975
RELATIVE_MINIMUM = .02


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    folder = common.text_path(SOURCE)
    dependencies = (
        "fatigue_reserve/evaluate_reserve.py", "fatigue_reserve/reserve_data.py", "fatigue_reserve/reserve_features.py",
        "observed_reserve/evaluate_observed.py", "observed_reserve/observed_data.py",
        "observed_reserve/observed_features.py", "contact_offset/evaluate_offset.py",
        "contact_offset/historical_anchor.py", "movement_end/evaluate.py", "movement_end/data.py",
        "portable_end/evaluate_portable.py", "portable_end/portable_features.py", "portable_end/external_bdb.py",
        "contact_zone/evaluate_contact_zone.py", "contact_zone/zone_features.py", "contact_zone/fine_data.py",
        "contact_zone/build_fine_cohort.py", "contact_zone/fetch_finebadminton.py",
    )
    paths = [common.text_path(SOURCE.parent / name) for name in dependencies]
    paths.append(common.text_path(TOPIC / "code/src/natural_transition.py"))
    required = {f"{folder}/{name}" for name in (
        "PROTOCOL.md", "evaluate_challenge.py", "challenge_features.py",
    )} | set(paths)
    tracked = git("ls-files", "--", folder, *paths).splitlines()
    if not required.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", folder, *paths
    ):
        raise ValueError("Commit the capacity-challenge protocol and code before scoring")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / file) for file in tracked]


def score_cohort(strokes, name):
    x = strokes.loc[:, list(PREDICTOR_COLUMNS)]
    declared = strokes.assign(eligible=strokes["score_eligible"].astype(bool))
    rows, audit = common.cohort(declared, valid_feature_rows(x), name)
    return x, rows, audit


def gate_rows(intervals, metrics, support):
    refs = (CONTROL, ABLATIONS[PRIMARY])
    contrast = {item["reference"]: item for item in intervals
                if item["model"] == PRIMARY and item["metric"] == "nll"}
    nll = {row["model"]: row["nll"] for row in metrics}
    arms = [reserve.effect_gate(contrast[name], nll[name], relative_minimum=RELATIVE_MINIMUM)
            for name in refs]
    return {"met": support["met"] and all(item["met"] for item in arms),
            "absolute_and_relative": arms, "nonconstant_active_history": support}


def fit_arms(train_rows, trained, oof_prior):
    """Jointly refit all common free terms in every fatigue and matched arm."""
    scope = train_rows.index
    y = train_rows["event"].to_numpy()
    layout = encode_fit(trained[CONTROL].loc[scope])
    base = encode(trained[CONTROL].loc[scope], layout)
    for name in CANDIDATES:
        reserve.check_no_dose(trained[name], trained[ABLATIONS[name]], HISTORY_COLUMNS)

    def fit(name):
        extras = None if name == CONTROL else trained[name].loc[scope]
        return fit_composite(base, extras, y, oof_prior)

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as workers:
        models = dict(zip(ARM_NAMES, workers.map(fit, ARM_NAMES), strict=True))
    return models, layout


def predict_blocks(state, blocks, predictors, scope):
    prior = common.predict(state["portable_prior"], portable_prior_matrix(predictors).loc[scope])
    base = encode(blocks[CONTROL].loc[scope], state["design"])
    probabilities = {LEGACY: prior}
    for name, fit in state["arms"].items():
        features = base if name == CONTROL else base.join(blocks[name].loc[scope])
        probabilities[name] = reserve.predict_history(fit, features, prior)
    return probabilities


def predict_frozen(state, predictors):
    """Predict all portable primary arms without any target or original ledgers."""
    common_rows = valid_feature_rows(predictors)
    transform = ChallengeTransformer.from_state(state["feature_transform"])
    blocks, audit = transform.materials(predictors, PRIMARY_ARMS)
    scope = predictors.index[common_rows]
    view = {**state, "arms": {name: state["arms"][name] for name in PRIMARY_ARMS if name != LEGACY}}
    return scope, predict_blocks(view, blocks, predictors, scope), audit


def movement_support(name, rows, audit):
    view = audit.loc[rows.index]
    report = []
    for match, keys in rows.groupby("match_id", sort=True).groups.items():
        values = view.loc[keys]
        report.append({
            "cohort": name, "match_id": match, "n": len(values),
            "mean_actor_kappa": float(values["actor_kappa"].mean()),
            "share_actor_kappa_positive": float(values["actor_kappa"].gt(0.).mean()),
            "mean_receiver_weighted_kappa": float(values["receiver_weighted_kappa"].mean()),
            "share_receiver_kappa_positive": float(values["receiver_weighted_kappa"].gt(0.).mean()),
            "mean_near_limit_scenario_mass": float(values["scenario_near_limit_mass"].mean()),
            "mean_actor_prior_work_fraction": float(values["actor_prior_work_fraction"].mean()),
            "mean_receiver_prior_work_fraction": float(values["receiver_prior_work_fraction"].mean()),
        })
    return report


def challenge_strata(name, rows, audit, probabilities, quartiles):
    values = audit.loc[rows.index, "scenario_near_limit_mass"].to_numpy()
    membership = np.searchsorted(quartiles, values, side="right")
    result = []
    for index in range(4):
        take = membership == index
        if not take.any():
            continue
        for model in PRIMARY_ARMS:
            p = probabilities[model][take]
            subset = rows.loc[take]
            tables, _, _ = reserve.summarize(name, subset, {model: p})
            result.extend({"near_limit_training_quartile": index + 1, **row} for row in tables["metrics"])
    return result


def transport_record():
    return {
        "fresh_confirmation_scored": False,
        "portable_predictor_contract": list(PREDICTOR_COLUMNS),
        "BDB_BST_support_verified": False,
        "as_of_clock": "Verified racket strike, current shot family and two current ground positions.",
        "not_available_in_verified_common_BDB_support": [
            "Exact racket-impact times distinguished from StrokeEnd",
            "Calibrated and name-verified two-player trajectories across all target matches",
            "Verified prior trajectory boundaries for cumulative history",
        ],
        "scenario_target": "Next measured hitter body endpoint among completed training returns.",
        "uses_original_F0_in_portable_prediction": False,
    }


def manifest(out, frozen, inputs, retrospective_folder=None):
    command = (
        f"python {shlex.quote(common.text_path(Path(__file__)))} develop"
        f" --output {shlex.quote(common.text_path(out))}"
    )
    outputs = [common.file_record(path, out) for path in sorted(out.iterdir())
               if path.is_file() and path.name != "RUN.json"]
    if retrospective_folder is not None:
        command += (
            f" && python {shlex.quote(common.text_path(Path(__file__)))} retrospective"
            f" --output {shlex.quote(common.text_path(out))}"
            f" --freeze-sha256 {common.file_digest(out / 'selection_frozen.json')}"
        )
        outputs.extend(
            {**common.file_record(path, retrospective_folder), "path": f"retrospective/{path.name}"}
            for path in sorted(retrospective_folder.iterdir()) if path.is_file()
        )
    return {
        "schema_version": 1, "run_id": out.name, "status": "completed", "code_commit": frozen["code_commit"],
        "command": command,
        "seed": common.SEED,
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl",
            )},
        },
        "inputs": list({(row["path"], row["sha256"]): row for row in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"),
        "metrics": "development_metrics.csv; development_paired_intervals.csv; development_history_support.csv",
        "split": "62 official Shuttle train matches and 14 reused development matches; "
                 "15 reused Shuttle matches in retrospective when present. Fresh outcomes sealed.",
        "outputs": outputs,
        "limitations": [
            "Ground endpoint speeds and accelerations are effective task measurements.",
            "The reference bank represents observed continued contacts.",
            "One historical-work hypothesis is primary across ten registered mechanism variants.",
        ],
    }


def develop(out):
    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    head, source = source_version()
    strokes = reserve.zone.normalized_events(load_shuttle_reserve(split_names=("train", "validation")))
    inputs = reserve.shared.input_records(strokes)
    train, val = (strokes.loc[strokes["split"].eq(fold)] for fold in ("train", "validation"))
    if (train.match_id.nunique(), val.match_id.nunique()) != (62, 14) or set(train.match_id) & set(val.match_id):
        raise ValueError("The official 62/14 disjoint training and validation match split changed")
    train_x, train_rows, train_coverage = score_cohort(train, "train")
    val_x, val_rows, val_coverage = score_cohort(val, "validation")
    _, fold_audit = reserve.offset.assign_folds(train["match_id"])
    fold_map = {row["group_id"]: row["anchor_fold"] for row in fold_audit}
    y = train_rows["event"].to_numpy()
    prior, oof, _ = reserve.fit_instant_anchor(
        portable_prior_matrix(train_x).loc[train_rows.index], y, train_rows["match_id"],
    )
    features = fit_features(train_x, group_folds=fold_map)
    trained, train_audit = features.materials(train_x, crossfit=True)
    observed, val_audit = features.materials(val_x)
    for name in CANDIDATES:
        reserve.check_no_dose(observed[name], observed[ABLATIONS[name]], HISTORY_COLUMNS)
    models, layout = fit_arms(train_rows, trained, oof)
    near_limit = train_audit.loc[train_rows.index, "scenario_near_limit_mass"].quantile([.25, .5, .75]).tolist()
    state = {
        "schema_version": 1, "frozen_at_utc": common.utc_now(), "code_commit": head,
        "sources": source, "development_inputs": inputs, "selected": PRIMARY, "ablation": ABLATIONS[PRIMARY],
        "primary_preregistered": True, "candidates": list(CANDIDATES), "near_limit_training_quartiles": near_limit,
        "event_order": list(common.EVENTS), "portable_prior": prior, "design": layout, "arms": models,
        "feature_transform": features.to_state(), "fresh_confirmation_scored": False,
    }
    probabilities = predict_blocks(state, observed, val_x, val_rows.index)
    tables, losses, predictions = reserve.summarize("validation", val_rows, probabilities)
    pairs = [(name, other) for name in CANDIDATES for other in (CONTROL, ABLATIONS[name], LEGACY)]
    intervals, matched = reserve.evaluate_pairs(
        "validation", val_rows, losses, [*pairs, (CONTROL, LEGACY)], quantile=DEV_UPPER,
    )
    supports = {name: reserve.dose_support(
        "validation", val_rows, observed[name].loc[val_rows.index], models[name], HISTORY_COLUMNS,
    ) for name in CANDIDATES}
    state["development_gate"] = gate_rows(intervals, tables["metrics"], supports[PRIMARY])
    tables.update(
        paired_intervals=intervals, paired_matches=matched, coverage=[*train_coverage, *val_coverage],
        history_support=[{"model": name, **item} for name, support in supports.items() for item in support["roles"]],
        movement_support=[*movement_support("train", train_rows, train_audit),
                          *movement_support("validation", val_rows, val_audit)],
        near_limit_quartile_metrics=challenge_strata("validation", val_rows, val_audit, probabilities, near_limit),
        episode_boundaries=[*reserve.cohort_boundaries("train", train, train_rows),
                            *reserve.cohort_boundaries("validation", val, val_rows)],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".capacity-develop-", dir=out.parent) as temporary:
        stage = Path(temporary) / out.name
        stage.mkdir()
        for name, report in tables.items():
            common.save_csv(stage / f"development_{name}.csv", report)
        common.save_csv(stage / "reference_crossfit_matches.csv", features.training_audit())
        common.save_csv(stage / "anchor_crossfit_matches.csv", fold_audit)
        predictions.to_parquet(stage / "development_predictions.parquet", index=False)
        val_audit.loc[val_rows.index].join(val_rows[common.KEYS]).to_parquet(
            stage / "development_movement_support.parquet", index=False,
        )
        common.write_json(stage / "selection_frozen.json", state)
        common.write_json(stage / "transport_computability.json", transport_record())
        stage.rename(out)
    common.write_json(out / "RUN.json", manifest(out, state, inputs))
    print(json.dumps({
        "selected": PRIMARY, "development_gate": state["development_gate"],
        "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
        "fresh_confirmation_scored": False,
    }))


def retrospective(out, digest):
    frozen_file = out / "selection_frozen.json"
    if common.file_digest(frozen_file) != digest:
        raise ValueError("Retrospective scoring requires the immutable development SHA256")
    state = json.loads(frozen_file.read_text(encoding="utf-8"))
    _, sources = source_version()
    if sources != state["sources"] or state["selected"] != PRIMARY or state["ablation"] != ABLATIONS[PRIMARY]:
        raise ValueError("Frozen source or selected arm changed")
    target = out / "retrospective"
    if target.exists():
        raise FileExistsError(f"Retrospective results already exist at {target}")
    name = "shuttle_reused_test"
    raw = load_shuttle_reserve(split_names=("test",))
    strokes = reserve.zone.normalized_events(raw)
    if set(strokes["split"]) != {"test"} or strokes.match_id.nunique() != 15:
        raise ValueError("Only the 15 original Shuttle test matches are allowed")
    predictors, rows, coverage = score_cohort(strokes, name)
    transform = ChallengeTransformer.from_state(state["feature_transform"])
    blocks, audit = transform.materials(predictors, PRIMARY_ARMS)
    frozen = {**state, "arms": {model: state["arms"][model] for model in PRIMARY_ARMS if model != LEGACY}}
    probabilities = predict_blocks(frozen, blocks, predictors, rows.index)
    tables, losses, predictions = reserve.summarize(name, rows, probabilities)
    intervals, matches = reserve.evaluate_pairs(
        name, rows, losses, [(PRIMARY, reference) for reference in (CONTROL, ABLATIONS[PRIMARY], LEGACY)]
        + [(CONTROL, LEGACY)], quantile=DEV_UPPER,
    )
    support = reserve.dose_support(
        name, rows, blocks[PRIMARY].loc[rows.index], frozen["arms"][PRIMARY], HISTORY_COLUMNS,
    )
    tables.update(
        paired_intervals=intervals, paired_matches=matches, coverage=coverage, history_support=support["roles"],
        movement_support=movement_support(name, rows, audit),
        near_limit_quartile_metrics=challenge_strata(name, rows, audit, probabilities,
                                                      state["near_limit_training_quartiles"]),
        episode_boundaries=reserve.cohort_boundaries(name, strokes, rows),
    )
    f0_tables, f0_predictions = reserve.original_f0_context(
        "shuttle_reused_test_exact_F0", rows, probabilities, PRIMARY, CONTROL,
    )
    inputs = [*state["development_inputs"], *reserve.shared.input_records(raw)]
    with TemporaryDirectory(prefix=".capacity-retrospective-", dir=out.parent) as temporary:
        folder = Path(temporary) / "retrospective"
        folder.mkdir()
        for key, report in tables.items():
            common.save_csv(folder / f"{key}.csv", report)
        for key, report in f0_tables.items():
            common.save_csv(folder / f"original_f0_{key}.csv", report)
        predictions.to_parquet(folder / "predictions.parquet", index=False)
        f0_predictions.to_parquet(folder / "original_f0_matched_predictions.parquet", index=False)
        audit.loc[rows.index].join(rows[common.KEYS]).to_parquet(folder / "movement_support.parquet", index=False)
        common.write_json(folder / "status.json", {
            "context_only": True, "selection_sha256": digest, "selected": PRIMARY,
            "development_gate_met": state["development_gate"]["met"], "fresh_confirmation_scored": False,
        })
        run_manifest = Path(temporary) / "RUN.json"
        common.write_json(run_manifest, manifest(out, state, inputs, folder))
        folder.rename(target)
        run_manifest.replace(out / "RUN.json")
    print(json.dumps({"selected": PRIMARY, "retrospective_scored": True, "fresh_confirmation_scored": False,
                      "strokes": len(rows), "original_f0_matched_strokes": len(f0_predictions)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    dev = commands.add_parser("develop", help="Score only the official reused development split.")
    historic = commands.add_parser("retrospective", help="Score only the 15 already used historical matches.")
    historic.add_argument("--freeze-sha256", required=True)
    for stage in (dev, historic):
        stage.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    else:
        retrospective(args.output.resolve(), args.freeze_sha256)


if __name__ == "__main__":
    main()
