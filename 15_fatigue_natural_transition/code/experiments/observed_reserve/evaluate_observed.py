"""Evaluate observed prior movement degradation and archival workload models."""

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
from pandas.api.types import is_numeric_dtype
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "fatigue_reserve"))
sys.path.insert(0, str(SOURCE.parent / "contact_offset"))
from historical_anchor import crossfit_original_f0  # noqa: E402
import evaluate_reserve as reserve  # noqa: E402

from observed_data import KEYS, PREDICTOR_COLUMNS, load_observed_shuttle
from observed_features import (
    ABLATIONS, ANCHOR, BUDGETS, CANDIDATES, FeatureTransformer, fit_features, valid_feature_rows,
)

common = reserve.common
zone = reserve.zone
ROOT, TOPIC = reserve.ROOT, reserve.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-observed-reserve-comparison"
F0 = "F0"
F0_COLUMNS = ["f0_L", "f0_W", "f0_C"]
REFERENCE = "published_boundary"
MODE_TERMS = {"M0_boundary_only": "_m0", "M3_boundary_only": "_m3"}
BUDGET_FILE = (
    ROOT / "14_stamina_policy_integration/results/runs/20261125-opening-cost-ledger-codex/ledger_budget_table.csv"
)


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the independent research repository")
    own = common.text_path(SOURCE)
    dependencies = (
        "fatigue_reserve/evaluate_reserve.py", "fatigue_reserve/reserve_data.py", "fatigue_reserve/reserve_features.py",
        "contact_offset/evaluate_offset.py", "contact_offset/historical_anchor.py",
        "movement_end/evaluate.py", "movement_end/data.py", "portable_end/evaluate_portable.py",
        "portable_end/portable_features.py", "portable_end/external_bdb.py", "contact_zone/evaluate_contact_zone.py",
        "contact_zone/zone_features.py", "contact_zone/fine_data.py", "contact_zone/build_fine_cohort.py",
        "contact_zone/fetch_finebadminton.py",
    )
    paths = [common.text_path(SOURCE.parent / name) for name in dependencies]
    paths.append(common.text_path(TOPIC / "code/src/natural_transition.py"))
    required = {f"{own}/{name}" for name in (
        "PROTOCOL.md", "evaluate_observed.py", "observed_data.py", "observed_features.py",
    )} | set(paths)
    tracked = git("ls-files", "--", own, *paths).splitlines()
    if not required.issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", own, *paths
    ):
        raise ValueError("Commit the observed-reserve protocol and code before scoring")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / file) for file in tracked]


def budget_proof():
    table = pd.read_csv(BUDGET_FILE)
    chosen = table.loc[table.definition.eq("hybrid") & table.percentile.eq(50)].set_index("model_id")
    found = chosen.loc[["M0_v2", "M3_v2"], "budget_J_per_kg"].to_numpy()
    np.testing.assert_array_equal(found, BUDGETS)
    return common.file_record(BUDGET_FILE)


def cohort(strokes, predictors, name):
    physical_support = valid_feature_rows(predictors)
    matched_input = physical_support & np.isfinite(strokes[F0_COLUMNS]).all(axis=1)
    rows, flow = common.cohort(strokes.assign(eligible=strokes["score_eligible"].astype(bool)), matched_input, name)
    return rows, flow, physical_support


def encode_fit(frame):
    columns = frame.columns.tolist()
    categories = {
        name: sorted(frame[name].dropna().astype(str).unique().tolist())
        for name in columns if not is_numeric_dtype(frame[name].dtype)
    }
    design = [
        term for name in columns
        for term in ([f"{name}={value}" for value in categories[name]] if name in categories else [name])
    ]
    if len(design) != len(set(design)):
        raise ValueError("B_obs feature encoding produced duplicate names")
    return {"columns": columns, "categories": categories, "design_columns": design}


def encode(frame, spec):
    return pd.DataFrame(
        common.design_matrix(frame, spec["columns"], spec["categories"]),
        index=frame.index, columns=spec["design_columns"],
    )


def registered_blocks(blocks):
    result = blocks.copy()
    for name, suffix in MODE_TERMS.items():
        for no_dose in (False, True):
            parent = ABLATIONS[REFERENCE] if no_dose else REFERENCE
            form = name + "_no_load" if no_dose else name
            result[form] = blocks[parent].loc[:, [col for col in blocks[parent] if col.endswith(suffix)]]
    return result


def check_ablation(complete, absent):
    terms = [column for column in complete if "_history" in column]
    retained = complete.drop(columns=terms)
    if not terms or not retained.equals(absent):
        raise ValueError("Ablation changes features other than history or lacks a history term")
    return terms


def fit_composite(base, extras, y, anchor):
    model = base.join(extras) if extras is not None else base
    base_terms = base.columns.tolist()
    terms = [] if extras is None else extras.columns.tolist()
    actor = [*base_terms, *(name for name in terms if name.startswith("actor_"))]
    receiver = [*base_terms, *(name for name in terms if name.startswith("receiver_"))]
    positive = [name for name in terms if "_history" in name]
    return reserve.fit_history(model, y, anchor, actor, receiver, nonnegative=positive)


def predict_blocks(blocks, rows, models, spec, probabilities):
    scope = rows.index
    base = encode(blocks[ANCHOR].loc[scope], spec)
    result = {F0: probabilities}
    for model, state in models.items():
        view = base if model == ANCHOR else base.join(blocks[model].loc[scope])
        result[model] = reserve.predict_history(state, view, probabilities)
    return result


def support_check(name, rows, blocks, fitted):
    ledger = []
    for role, head in (("actor", "actor_loss"), ("receiver", "receiver_nonreturn")):
        state = fitted[head]
        for term in state["nonnegative"]:
            coefficient = state["coefficient"][state["columns"].index(term)]
            value = blocks[term]
            opportunity = blocks[term.replace("_history", "_opportunity")]
            ranges = pd.DataFrame(
                {"match_id": rows["match_id"], "value": value}
            ).groupby("match_id")["value"].agg(["min", "max"])
            active = coefficient > 1e-6
            varying = int((ranges["max"] - ranges["min"]).gt(1e-12).sum())
            ledger.append({
                "cohort": name, "role": role, "history_term": term, "strokes": len(rows),
                "matches": len(ranges), "nonconstant_matches": varying,
                "coefficient_per_sd": coefficient, "active": active,
                "met": active and 3 * varying >= 2 * len(ranges),
                "opportunity_correlation": (
                    float(value.corr(opportunity)) if value.nunique() > 1 and opportunity.nunique() > 1
                    else None
                ),
                "h10": float(value.quantile(.1)), "h90": float(value.quantile(.9)),
            })
    return {"met": any(item["met"] for item in ledger), "terms": ledger}


def p50_first_entry(strokes, support, audit):
    """Select the first qualifying contact by input availability, before outcome filtering."""
    eligible = strokes.loc[support, KEYS + ["time"]].join(audit[["p50_m3_ratio"]])
    eligible = eligible.sort_values(KEYS)
    at_start = eligible.groupby(KEYS[:-1], sort=False)["stroke_no"].transform("min")
    candidates = eligible.loc[eligible["p50_m3_ratio"].ge(.75)].copy()
    first = candidates.groupby(KEYS[:-1], sort=False).head(1).copy()
    first["entry_already_at_risk"] = first["stroke_no"].eq(at_start.reindex(first.index))
    return first


def conditional_head_metrics(name, rows, probabilities):
    outcome = rows["event"].to_numpy()
    no_loss = outcome != "L0"
    details = []
    for model, probability in probabilities.items():
        e, f = reserve.split_anchor(probability)
        for label, observed, estimated, groups in (
            ("actor_loss", ~no_loss, e, rows["match_id"]),
            ("receiver_nonreturn_given_no_actor_loss", outcome[no_loss] == "W1", f[no_loss],
             rows.loc[no_loss, "match_id"]),
        ):
            if not len(observed):
                continue
            correct_probability = np.where(observed, estimated, 1 - estimated)
            details.append({
                "cohort": name, "model": model, "head": label, "strokes": len(observed),
                "matches": groups.nunique(), "observed_frequency": float(observed.mean()),
                "mean_probability": float(estimated.mean()),
                "nll": float(-np.log(np.maximum(correct_probability, common.PROBABILITY_FLOOR)).mean()),
                "brier": float(np.square(estimated - observed).mean()),
            })
    return details


def risk_reports(name, strokes, rows, support, audit, probabilities):
    inputs = audit.loc[rows.index, "p50_m3_ratio"]
    entries = p50_first_entry(strokes, support, audit)
    masks = {
        "below_0.75_p50": inputs.lt(.75), "0.75_to_1.0_p50": inputs.ge(.75) & inputs.lt(1.),
        "at_or_above_p50": inputs.ge(1.),
        "first_at_risk": inputs.index.isin(entries.index),
    }
    metrics, coverage, heads = [], [], []
    for group, mask in masks.items():
        take = np.asarray(mask)
        subset = rows.loc[take]
        coverage.append({
            "cohort": name, "p50_stratum": group, "scored_strokes": len(subset),
            "matches": subset["match_id"].nunique(),
            "rallies": len(subset[KEYS[:-1]].drop_duplicates()),
            **{event: int(subset["event"].eq(event).sum()) for event in common.EVENTS},
        })
        if len(subset):
            selected = {m: p[take] for m, p in probabilities.items()}
            result, _, _, _ = common.summarize(name, subset, selected)
            metrics.extend({**row, "p50_stratum": group} for row in result)
            heads.extend(
                {**row, "p50_stratum": group}
                for row in conditional_head_metrics(name, subset, selected)
            )
    entries["scored"] = entries.index.isin(rows.index)
    entries["cohort"] = name
    return metrics, coverage, heads, entries.to_dict(orient="records")


def gate_rows(intervals, metrics, selected, ablation, support):
    nll = {item["model"]: item["nll"] for item in metrics}
    primary = {row["reference"]: reserve.effect_gate(row, nll[row["reference"]], relative_minimum=.02)
               for row in intervals if row["model"] == selected and row["metric"] == "nll"
               and row["reference"] in (ANCHOR, ablation)}
    if len(primary) != 2:
        raise ValueError("Both observed-context and exact no-dose comparisons are required")
    return {"comparisons": primary, "support": support,
            "met": support["met"] and all(item["met"] for item in primary.values())}


def types_of_support(name, strokes, rows, audit):
    return {
        "cohort": name, "all_contacts": len(strokes), "matches": strokes["match_id"].nunique(),
        "known_ledger_contacts": int(strokes["ledger_supported"].sum()),
        "both_observed_at_current_contact": int(audit[["actor_real_current_interval", "receiver_real_current_interval"]].all(axis=1).sum()),
        "both_have_strictly_prior_motor_observation": int(audit[["actor_prior_motor_count", "receiver_prior_motor_count"]].gt(0).all(axis=1).sum()),
        "shared_openings_after_unobserved_prefix": int(audit["shared_opening_after_unobserved_prefix"].sum()),
        "retained_common_contacts": len(rows),
    }


def supplement_tables(name, strokes, rows, predictor_support, audit, probabilities):
    risk, risk_coverage, heads, first = risk_reports(name, strokes, rows, predictor_support, audit, probabilities)
    return {
        "p50_stratum_metrics": risk, "p50_stratum_coverage": risk_coverage,
        "p50_stratum_conditional_head_metrics": heads,
        "conditional_head_metrics": conditional_head_metrics(name, rows, probabilities),
        "first_at_risk_contacts": first,
        "movement_ledger_support": [types_of_support(name, strokes, rows, audit)],
    }


def transport_record():
    return {
        "fresh_confirmation_scored": False, "badmintondb_outcomes_read": False,
        "archived_shuttle_f0": "Available only on its exact matched support, no foreign substitution.",
        "archived_m0_m3": "Available only for historical Shuttle, reoriented by physical athlete name.",
        "badmintondb": (
            "No verified both-athlete endpoint trajectories or reconstructed M0/M3 ledger or exact F0 state. "
            "A prospectively registered endpoint trial requires video clock alignment, calibrated own-side "
            "coordinates, both identities at repeated contacts, and separate label-blind error/coverage review."
        ),
    }


def manifest(out, frozen, inputs, evidence_folder=None):
    script = shlex.quote(common.text_path(Path(__file__)))
    target = shlex.quote(common.text_path(out))
    command = f"python {script} develop --output {target}"
    results = [common.file_record(path, out) for path in sorted(out.iterdir())
               if path.is_file() and not path.name.startswith(".") and path.name != "RUN.json"]
    if evidence_folder is not None:
        command += (
            f" && python {script} retrospective --output {target}"
            f" --freeze-sha256 {common.file_digest(out / 'selection_frozen.json')}"
        )
        results.extend({**common.file_record(path, evidence_folder), "path": f"retrospective/{path.name}"}
                       for path in sorted(evidence_folder.iterdir()) if path.is_file())
    return {
        "schema_version": 1, "run_id": out.name, "status": "completed",
        "code_commit": frozen["code_commit"], "command": command, "seed": common.SEED,
        "reproduction": "Use a new output directory and the SHA printed by its own develop stage.",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl",
            )},
        },
        "inputs": list({(row["path"], row["sha256"]): row for row in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"),
        "metrics": "development_metrics.csv; development_paired_intervals.csv; "
                   "development_p50_stratum_metrics.csv; transport_computability.json",
        "split": "Official 62 train and 14 reused validation Shuttle matches. Optional 15 reused Shuttle "
                 "test matches are retrospective; no fresh source outcomes were accessed.",
        "outputs": results,
        "limitations": [
            "Movement is measured endpoint displacement, direction and elapsed time, not a maximal motor test.",
            "Archived M0/M3 are modeled work, not observed metabolic expenditure or physiological fatigue.",
            "Comparators and candidates share the same exact archived F0, observed current work and prior movement signals.",
            "No global external substitute for observed coordinates, original cost or archived F0 was imputed.",
        ],
    }


def save_tables(path, prefix, records):
    for name, items in records.items():
        common.save_csv(path / f"{prefix}{name}.csv", items)


def develop(out):
    if out.exists():
        raise FileExistsError(f"Choose an unused run directory: {out}")
    head, source = source_version()
    budgets = budget_proof()
    strokes = zone.normalized_events(load_observed_shuttle(("train", "validation")))
    inputs = [*reserve.shared.input_records(strokes), budgets]
    if set(strokes["split"]) != {"train", "validation"}:
        raise ValueError("Only official training and validation may enter development")
    train, val = (strokes.loc[strokes["split"] == split] for split in ("train", "validation"))
    if (train.match_id.nunique(), val.match_id.nunique()) != (62, 14) or set(train.match_id) & set(val.match_id):
        raise ValueError("The 62/14 official match split changed")
    train_x, val_x = (frame.loc[:, list(PREDICTOR_COLUMNS)] for frame in (train, val))
    train_rows, train_coverage, train_mask = cohort(train, train_x, "train")
    val_rows, val_coverage, val_mask = cohort(val, val_x, "validation")
    _, fold_audit = reserve.offset.assign_folds(train["match_id"])
    fold_map = {row["group_id"]: row["anchor_fold"] for row in fold_audit}
    oof, reconstruction = crossfit_original_f0(train_rows, fold_map)
    transformer = fit_features(train_x, fold_map)
    trained, audit_train = transformer.transform(train_x, crossfit=True)
    observed, audit_val = transformer.transform(val_x)
    trained, observed = (registered_blocks(blocks) for blocks in (trained, observed))
    baseline_encoding = encode_fit(trained[ANCHOR].loc[train_rows.index])
    baseline = encode(trained[ANCHOR].loc[train_rows.index], baseline_encoding)
    y = train_rows["event"].to_numpy()

    def fit(name):
        extras = None if name == ANCHOR else trained[name].loc[train_rows.index]
        return fit_composite(baseline, extras, y, oof)

    modes = tuple(name for term in MODE_TERMS for name in (term, f"{term}_no_load"))
    names = (ANCHOR, *CANDIDATES, *ABLATIONS.values(), *modes)
    for name in (*CANDIDATES, *MODE_TERMS):
        check_ablation(trained[name], trained[f"{name}_no_load"])
        check_ablation(observed[name], observed[f"{name}_no_load"])
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as workers:
        models = dict(zip(names, workers.map(fit, names), strict=True))
    probabilities = predict_blocks(observed, val_rows, models, baseline_encoding,
                                   val_rows[F0_COLUMNS].to_numpy(dtype=float))
    tables, losses, predictions = reserve.summarize("validation", val_rows, probabilities)
    order = {name: i for i, name in enumerate(CANDIDATES)}
    ranking = sorted(
        (item for item in tables["metrics"] if item["model"] in order),
        key=lambda item: (item["nll"], order[item["model"]]),
    )
    for rank, item in enumerate(ranking, 1):
        item["candidate_rank"] = rank
    tables["metrics"].sort(key=lambda item: item.get("candidate_rank", 11))
    selected = ranking[0]["model"]
    ablation = ABLATIONS[selected]
    references = [(name, control) for name in (*CANDIDATES, *MODE_TERMS)
                  for control in (F0, ANCHOR, f"{name}_no_load")]
    references.append((ANCHOR, F0))
    intervals, by_match = reserve.evaluate_pairs("validation", val_rows, losses, references)
    support = [
        {"model": name, **item}
        for name in CANDIDATES for item in support_check(
            "validation", val_rows, observed[name].loc[val_rows.index], models[name],
        )["terms"]
    ]
    gate = gate_rows(intervals, tables["metrics"], selected, ablation,
                     support_check("validation", val_rows, observed[selected].loc[val_rows.index], models[selected]))
    diagnostics = supplement_tables("validation", val, val_rows, val_mask, audit_val, probabilities)
    diagnostics["movement_ledger_support"].append(types_of_support("train", train, train_rows, audit_train))
    frozen = {
        "schema_version": 1, "frozen_at_utc": common.utc_now(), "code_commit": head, "sources": source,
        "development_inputs": inputs, "candidate_order": list(CANDIDATES),
        "selected": selected, "ablation": ablation, "development_gate": gate,
        "event_order": list(common.EVENTS),
        "feature_transform": transformer.to_state(), "baseline_encoding": baseline_encoding,
        "models": {name: models[name] for name in (ANCHOR, selected, ablation, *modes)},
        "budget_units": "J/kg modeled work", "budgets_m0_m3_p50": BUDGETS.tolist(),
        "f0_train_reconstruction_max_error": reconstruction,
    }
    tables.update(coverage=[*train_coverage, *val_coverage], paired_intervals=intervals,
                  paired_matches=by_match, history_support=support, **diagnostics)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".observed-develop-", dir=out.parent) as temporary:
        stage = Path(temporary) / out.name
        stage.mkdir()
        save_tables(stage, "development_", tables)
        common.save_csv(stage / "anchor_crossfit_matches.csv", fold_audit)
        predictions.to_parquet(stage / "development_predictions.parquet", index=False)
        common.write_json(stage / "selection_frozen.json", frozen)
        common.write_json(stage / "transport_computability.json", transport_record())
        stage.rename(out)
    if not (out / "RUN.json").exists():
        common.write_json(out / "RUN.json", manifest(out, frozen, inputs))
    print(json.dumps({
        "selected": selected, "development_gate": gate,
        "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
        "fresh_confirmation_scored": False,
    }))


def retrospective(out, expected_digest):
    freeze = out / "selection_frozen.json"
    if common.file_digest(freeze) != expected_digest:
        raise ValueError("Retrospective context requires the immutable selection SHA256")
    state = json.loads(freeze.read_text(encoding="utf-8"))
    _, sources = source_version()
    if state["sources"] != sources:
        raise ValueError("Observed-reserve source changed after development")
    target = out / "retrospective"
    if target.exists():
        raise FileExistsError(f"Retrospective context already saved at {target}")
    raw = load_observed_shuttle(("test",))
    strokes = zone.normalized_events(raw)
    if set(strokes["split"]) != {"test"} or strokes.match_id.nunique() != 15:
        raise ValueError("Only the 15 archived Shuttle test matches are allowed")
    predictors = strokes.loc[:, list(PREDICTOR_COLUMNS)]
    rows, coverage, predictor_mask = cohort(strokes, predictors, "shuttle_reused_test")
    transformer = FeatureTransformer.from_state(state["feature_transform"])
    blocks, audit = transformer.transform(predictors)
    blocks = registered_blocks(blocks)
    probabilities = predict_blocks(blocks, rows, state["models"], state["baseline_encoding"],
                                   rows[F0_COLUMNS].to_numpy(dtype=float))
    tables, losses, predictions = reserve.summarize("shuttle_reused_test", rows, probabilities)
    selected, ablation = state["selected"], state["ablation"]
    references = [(name, control) for name in (selected, *MODE_TERMS)
                  for control in (F0, ANCHOR, f"{name}_no_load")]
    references.append((ANCHOR, F0))
    intervals, matches = reserve.evaluate_pairs("shuttle_reused_test", rows, losses, references)
    support = support_check("shuttle_reused_test", rows, blocks[selected].loc[rows.index], state["models"][selected])
    tables.update(coverage=coverage, paired_intervals=intervals, paired_matches=matches,
                  history_support=support["terms"])
    tables.update(supplement_tables("shuttle_reused_test", strokes, rows, predictor_mask, audit, probabilities))
    with TemporaryDirectory(prefix=".observed-retrospective-", dir=out.parent) as temporary:
        stage = Path(temporary) / "retrospective"
        stage.mkdir()
        save_tables(stage, "", tables)
        predictions.to_parquet(stage / "predictions.parquet", index=False)
        common.write_json(stage / "status.json", {
            "development_gate_met": state["development_gate"]["met"], "context_only": True,
            "selected": selected, "selection_sha256": expected_digest, **transport_record(),
        })
        inputs = [*state["development_inputs"], *reserve.shared.input_records(raw)]
        updated = manifest(out, state, inputs, stage)
        temp_manifest = Path(temporary) / "RUN.json"
        common.write_json(temp_manifest, updated)
        stage.rename(target)
        temp_manifest.replace(out / "RUN.json")
    print(json.dumps({"selected": selected, "retrospective_context_saved": True,
                      "fresh_confirmation_scored": False, "strokes": len(rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    develop_cli = stages.add_parser("develop")
    context_cli = stages.add_parser("retrospective")
    context_cli.add_argument("--freeze-sha256", required=True)
    for stage in (develop_cli, context_cli):
        stage.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output.resolve())
    else:
        retrospective(args.output.resolve(), args.freeze_sha256)


if __name__ == "__main__":
    main()
