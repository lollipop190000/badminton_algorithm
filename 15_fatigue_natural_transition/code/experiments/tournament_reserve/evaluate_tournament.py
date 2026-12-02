"""Evaluate between-day tournament work on the next match's stroke outcomes."""

import argparse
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

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "fatigue_reserve"))
sys.path.insert(0, str(SOURCE.parent / "observed_reserve"))
import evaluate_reserve as reserve  # noqa: E402

common = reserve.common
ROOT, TOPIC = reserve.ROOT, reserve.TOPIC
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-tournament-reserve-comparison"
RELATIVE_MINIMUM = .02
DEV_UPPER = .975


def primary_gate(intervals, metrics, primary, references, support):
    comparisons = {row["reference"]: row for row in intervals
                   if row["model"] == primary and row["metric"] == "nll"}
    scores = {row["model"]: row["nll"] for row in metrics}
    effects = [reserve.effect_gate(comparisons[arm], scores[arm], relative_minimum=RELATIVE_MINIMUM)
               for arm in references]
    return {"met": support["met"] and all(arm["met"] for arm in effects),
            "absolute_and_relative": effects, "observed_history_support": support}

def selective_calendar(strokes, calendar, label):
    """A common denominator for all arms and a separate label/metadata attrition audit."""
    from tournament_features import ACTIONS, action_context

    if {"player_a", "player_b"}.issubset(strokes.columns) and {"player_a", "player_b"}.issubset(calendar.columns):
        registered = calendar.set_index("match_id")[["player_a", "player_b"]]
        verified = strokes.loc[strokes.match_id.isin(registered.index), ["match_id", "player_a", "player_b"]]
        verified = verified.drop_duplicates().set_index("match_id")
        normalize_name = lambda x: x.astype("string").str.strip().str.casefold()
        if not verified.index.is_unique or not verified.apply(normalize_name).equals(
            registered.loc[verified.index].apply(normalize_name)
        ):
            raise ValueError("Recorded prior roles do not map to the original named A/B contact roster")
    actions = strokes.loc[:, list(ACTIONS)]
    context = action_context(actions)
    observed = context.family.ne("unknown") & actions.actor_a.notna() & actions.stroke_no.ge(1)
    linked = strokes.match_id.isin(calendar.match_id)
    usable = strokes.assign(eligible=strokes["score_eligible"].astype(bool))
    rows, audit = common.cohort(usable, observed & linked, label)
    return rows, audit


def fit_pressure_reference(train, fit_groups):
    from tournament_features import pressure_tables

    row_fold = train.match_id.astype(str).map(fit_groups)
    if row_fold.isna().any():
        raise ValueError("Every training trace must be assigned to a whole-match fold")
    held_tables = {int(fold): pressure_tables(train.loc[row_fold.ne(fold)])
                   for fold in sorted(row_fold.unique())}
    return pressure_tables(train), held_tables


def forecast_pressure(strokes, context, reference, *, folds=None):
    from tournament_features import portable_pressure

    if folds is None:
        return portable_pressure(context, reference)
    belongs = strokes.match_id.astype(str).map(folds)
    if belongs.isna().any():
        raise ValueError("Cannot reuse the grouped feature training transform at inference")
    return pd.concat([portable_pressure(context.loc[idx], reference[fold])
                      for fold, idx in belongs.groupby(belongs).groups.items()]).reindex(context.index)


def compare_clusters(cohort, rows, calendar, losses, pairs, *, fresh=False):
    """Use tournament edition for the interval and save analogous match-wise details."""
    if fresh:
        from math import comb
        from fresh_tournament import FRESH_UPPER, exact_cluster_bounds

    names = calendar.set_index("match_id")["tournament_id"].loc[rows.match_id]
    tournament = names.to_numpy()
    tournaments = names.nunique()
    intervals, per_event, per_match = [], [], []
    for arm, control in pairs:
        for metric in ("nll", "brier"):
            difference = losses[arm][metric] - losses[control][metric]
            labels = {"cohort": cohort, "model": arm, "reference": control, "metric": metric}
            if tournaments >= 2:
                result, details = reserve.shared.match_comparison(
                    difference, tournament, upper_quantile=DEV_UPPER, exact=2 <= tournaments <= 16,
                )
                if fresh:
                    totals = common.match_totals(difference, tournament)
                    lower, upper = exact_cluster_bounds(totals["sum"], totals["size"], FRESH_UPPER)
                    result.update(ci_low=lower, ci_high=upper, upper_quantile=FRESH_UPPER,
                                  bootstrap_draws=0, exact_compositions=comb(2 * tournaments - 1, tournaments - 1))
                    result.pop("bootstrap_seed")
                result["tournaments"] = result.pop("matches")
                result["tournament_wins"] = result.pop("match_wins")
                result["tournament_ties"] = result.pop("match_ties")
                result["tournament_mean_delta"] = result.pop("match_mean_delta")
                renamed = result
                intervals.append({**labels, **renamed, "matches": rows.match_id.nunique(), "cluster": "tournament_edition"})
                per_event.extend({**labels, "tournament_id": row.pop("match_id"), **row} for row in details)
            match_totals = common.match_totals(difference, rows.match_id)
            total, n = match_totals["sum"].sum(), match_totals["size"].sum()
            for match, sum_delta, size in match_totals.itertuples():
                per_match.append({
                    **labels, "match_id": match, "strokes": int(size), "delta": float(sum_delta / size),
                    "leave_one_out_delta": float((total - sum_delta) / (n - size)) if size < n else None,
                })
    return intervals, per_event, per_match


def history_support(calendar, rows, model=None):
    by_match = calendar.set_index("match_id").loc[rows.match_id.unique()]
    if by_match.empty:
        return {"met": False, "n_matches": 0, "n_distinct_tournaments": 0,
                "n_matches_measured_prior_minutes": 0, "n_matches_with_abs_role_excess_above_0_01": 0,
                "tournaments_with_measured_asymmetry": 0, "support_without_coefficient_met": False,
                "estimated_coefficients_per_training_sd": {}}
    base_day = 45.
    signed = []
    for side in ("a", "b"):
        signed.append(np.log((base_day + by_match[f"{side}_work"]) / (base_day + by_match[f"{side}_typical"])))
    delta = (signed[0] - signed[1]).abs()
    measured = by_match.a_n_measured_duration.add(by_match.b_n_measured_duration)
    varying = measured.gt(0) & delta.gt(.01)
    groups = by_match.loc[varying, "tournament_id"].nunique()
    history_terms = {}
    if model is not None:
        for head, term in (("actor_loss", "actor_history"), ("receiver_nonreturn", "receiver_history")):
            column = model[head]["columns"].index(term)
            history_terms[term] = model[head]["coefficient"][column]
    active = any(value > 1e-6 for value in history_terms.values())
    enough = groups >= 3 and 3 * varying.sum() >= 2 * len(by_match)
    return {
        "met": bool(active and enough), "n_matches": len(by_match), "n_distinct_tournaments": by_match.tournament_id.nunique(),
        "n_matches_measured_prior_minutes": int(measured.gt(0).sum()),
        "n_matches_with_abs_role_excess_above_0_01": int(varying.sum()),
        "tournaments_with_measured_asymmetry": int(groups), "support_without_coefficient_met": bool(enough),
        "estimated_coefficients_per_training_sd": history_terms,
    }


def fit_tournament_arms(train_rows, blocks, anchor):
    from evaluate_observed import encode, encode_fit, fit_composite
    from tournament_features import ARMS, BASE, HISTORY, TWIN
    from threadpoolctl import threadpool_limits

    designs = {name: encode_fit(blocks[name]) for name in (BASE, TWIN)}
    bases = {name: encode(blocks[name], specification) for name, specification in designs.items()}
    for arm in ARMS[2:]:
        reserve.check_no_dose(blocks[arm], blocks[TWIN], HISTORY)

    def fit(name):
        if name in bases:
            return fit_composite(bases[name], None, train_rows.event.to_numpy(), anchor)
        return fit_composite(bases[TWIN], blocks[name][list(HISTORY)], train_rows.event.to_numpy(), anchor)

    with threadpool_limits(limits=1):
        return {name: fit(name) for name in ARMS}, designs


def predict_tournament_arms(state, blocks, *, primary_only=False):
    from evaluate_observed import encode
    from tournament_features import BASE, HISTORY, PRIOR, PRIMARY, SWAPPED, TWIN

    anchor = common.predict(state["prior"], blocks[PRIOR])
    base = {name: encode(blocks[name], state["design"][name]) for name in (BASE, TWIN)}
    prediction = {PRIOR: anchor}
    for name, fitted in state["arms"].items():
        if primary_only and name not in (BASE, TWIN, PRIMARY):
            continue
        inputs = base[name] if name in base else base[TWIN].join(blocks[name][list(HISTORY)])
        prediction[name] = reserve.predict_history(fitted, inputs, anchor)
    if not primary_only:
        controls = base[TWIN].join(blocks[SWAPPED][list(HISTORY)])
        prediction[SWAPPED] = reserve.predict_history(state["arms"][PRIMARY], controls, anchor)
    return prediction


def predictor_cohort(strokes, calendar, state):
    """Production transformation uses no positions, exact hit times, or outcome columns."""
    from tournament_features import ACTIONS, action_context, model_blocks

    source = strokes.loc[strokes.match_id.isin(calendar.match_id), list(ACTIONS)]
    context = action_context(source)
    source = source.loc[context.family.ne("unknown") & source.actor_a.notna() & source.stroke_no.ge(1)]
    context = context.loc[source.index]
    pressure = forecast_pressure(source, context, state["full_pressure"])
    blocks, diagnostics = model_blocks(source, calendar, context, pressure)
    return source.index, predict_tournament_arms(state, blocks, primary_only=True), diagnostics

DEFAULT_INPUTS = TOPIC / "results/tournament_reserve_inputs"


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the isolated research repository")
    own = common.text_path(SOURCE)
    dependencies = (
        "capacity_challenge/challenge_features.py", "fatigue_reserve/evaluate_reserve.py",
        "fatigue_reserve/reserve_data.py", "fatigue_reserve/reserve_features.py",
        "observed_reserve/evaluate_observed.py", "observed_reserve/observed_data.py",
        "observed_reserve/observed_features.py", "contact_offset/evaluate_offset.py",
        "contact_offset/historical_anchor.py", "movement_end/evaluate.py", "movement_end/data.py",
        "portable_end/evaluate_portable.py", "portable_end/portable_features.py", "portable_end/external_bdb.py",
        "contact_zone/evaluate_contact_zone.py", "contact_zone/zone_features.py", "contact_zone/fine_data.py",
        "contact_zone/build_fine_cohort.py", "contact_zone/fetch_finebadminton.py",
    )
    paths = [common.text_path(SOURCE.parent / path) for path in dependencies]
    paths.append(common.text_path(TOPIC / "code/src/natural_transition.py"))
    required = {f"{own}/{name}" for name in ("PROTOCOL.md", "evaluate_tournament.py", "tournament_features.py", "tournament_data.py", "fresh_tournament.py")}
    files = git("ls-files", "--", own, *paths).splitlines()
    if not (required | set(paths)).issubset(files) or git(
        "status", "--porcelain", "--untracked-files=all", "--", own, *paths
    ):
        raise ValueError("Commit the tournament-reserve protocol and code before computing scores")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / path) for path in files]


def load_calendar(directory, *, sources=None):
    from tournament_data import load_tournament_inputs
    from tournament_features import attach_exposures

    focus, earlier = load_tournament_inputs(directory, sources=sources)
    files = [common.file_record(path) for path in focus.attrs["inputs"]]
    return focus, attach_exposures(focus, earlier), files


def audit_metadata(directory):
    focus, linked, inputs = load_calendar(directory)
    split_support = []
    for (source, split), matches in focus.groupby(["source", "split"], dropna=False):
        retained = linked.loc[linked.match_id.isin(matches.match_id)]
        split_support.append({
            "source": source, "split": split, "total_focal_matches": len(matches),
            **history_support(retained, retained),
        })
    return {"sources": inputs, "split_support": split_support,
            "contact_outcomes_read": False, "empirical_metrics_computed": False}


def score_calendar_structure(label, field, linked, scored):
    expected = field.match_id.drop_duplicates()
    retained = scored.match_id.drop_duplicates()
    report = expected.to_frame()
    report["cohort"] = label
    report["calendar_verified"] = report.match_id.isin(linked.match_id)
    report["has_eligible_events"] = report.match_id.isin(retained)
    if linked.empty:
        return report.to_dict(orient="records")
    records = linked[["match_id", "tournament_id", "a_n_measured_duration", "b_n_measured_duration"]]
    return report.merge(records, on="match_id", how="left", validate="one_to_one").to_dict(orient="records")


def partition_records(state, strokes, calendar, label, blocks=None, *, fresh=False):
    from tournament_features import BASE, PRIMARY, PRIOR, SWAPPED, TWIN, UNGATED, INDIVIDUAL, action_context, model_blocks

    rows, coverage = selective_calendar(strokes, calendar, label)
    actions = action_context(strokes).loc[rows.index]
    if blocks is None:
        pressure = forecast_pressure(rows, actions, state["full_pressure"])
        blocks, diagnosis = model_blocks(rows, calendar, actions, pressure)
    else:
        blocks, diagnosis = blocks
    probabilities = predict_tournament_arms(state, blocks, primary_only=(label != "validation"))
    if fresh:
        probabilities = {name: probabilities[name] for name in (BASE, TWIN, PRIMARY)}
    tables, losses, predictions = reserve.summarize(label, rows, probabilities)
    pairs = [(PRIMARY, TWIN), (PRIMARY, BASE), (PRIMARY, PRIOR), (BASE, PRIOR), (TWIN, BASE)]
    if label == "validation":
        pairs += [(arm, TWIN) for arm in (UNGATED, INDIVIDUAL, SWAPPED)]
    if fresh:
        pairs = [(PRIMARY, TWIN), (PRIMARY, BASE)]
    intervals, events, matches = compare_clusters(label, rows, calendar, losses, pairs, fresh=fresh)
    phase_summary = []
    for phase, subset in actions.groupby("phase", sort=True).groups.items():
        mask = rows.index.isin(subset)
        phase_probabilities = {key: probabilities[key][mask] for key in (BASE, TWIN, PRIMARY)}
        summary = common.summarize(label, rows.loc[mask], phase_probabilities)[0]
        phase_summary.extend({"phase": phase, **item} for item in summary)
    tables.update(coverage=coverage, paired_intervals=intervals, paired_tournaments=events, paired_matches=matches,
                  phase_metrics=phase_summary,
                  calendar_match_coverage=score_calendar_structure(label, strokes, calendar, rows))
    return rows, probabilities, tables, predictions, diagnosis


def fit_development(train, calendar):
    from tournament_features import PRIOR_COLUMNS, PRIMARY, action_context, model_blocks

    _, audit = reserve.offset.assign_folds(train.match_id)
    mapping = {row["group_id"]: row["anchor_fold"] for row in audit}
    full_reference, ref_folds = fit_pressure_reference(train, mapping)
    context = action_context(train)
    default_eligible = context.family.ne("unknown") & train.actor_a.notna() & train.stroke_no.ge(1)
    known = train.score_eligible.astype(bool) & train.event.isin(common.EVENTS) & default_eligible
    bare = context.loc[known, list(PRIOR_COLUMNS)]
    prior, oof, _ = reserve.fit_instant_anchor(bare, train.loc[known, "event"], train.loc[known, "match_id"])
    scored, coverage = selective_calendar(train, calendar, "train")
    x = context.loc[scored.index]
    pressure = forecast_pressure(scored, x, ref_folds, folds=mapping)
    blocks, _ = model_blocks(scored, calendar, x, pressure)
    reference_y = pd.DataFrame(oof, index=bare.index).loc[scored.index].to_numpy()
    models, layout = fit_tournament_arms(scored, blocks, reference_y)
    support = history_support(calendar, scored, models[PRIMARY])
    return {
        "arms": models, "design": layout, "prior": prior, "full_pressure": full_reference,
        "training_support": support, "training_matches_and_folds": audit,
    }, coverage, scored


def book_base(out, state, inputs, directory, folder=None):
    script = shlex.quote(common.text_path(Path(__file__)))
    target = shlex.quote(common.text_path(out))
    paths = f" --inputs {shlex.quote(common.text_path(directory))}"
    command = f"python {script} develop --output {target}{paths}"
    outputs = [common.file_record(p, out) for p in sorted(out.iterdir()) if p.is_file() and p.name != "RUN.json"]
    if folder is not None:
        digest = common.file_digest(out / "selection_frozen.json")
        command += f" && python {script} retrospective --output {target}{paths} --freeze-sha256 {digest}"
        outputs += [{**common.file_record(p, folder), "path": f"retrospective/{p.name}"}
                    for p in sorted(folder.iterdir()) if p.is_file()]
    confirmed = out / "confirmation"
    metrics = "development_metrics.csv; development_paired_intervals.csv; development_gate.json"
    if confirmed.exists():
        metrics += "; confirmation/metrics.csv; confirmation/paired_intervals.csv; confirmation/gate.json"
        details = json.loads((confirmed / "status.json").read_text(encoding="utf-8"))
        command += f" && {details['command']}"
        outputs.extend({**common.file_record(p, confirmed), "path": f"confirmation/{p.name}"}
                       for p in sorted(confirmed.iterdir()) if p.is_file())
        inputs = [*inputs, *details["inputs"]]
    return {
        "schema_version": 1, "run_id": out.name, "status": "completed", "code_commit": state["code_commit"],
        "command": command, "seed": common.SEED,
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {module: version(module) for module in (
                "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl",
            )},
        },
        "inputs": list({(row["path"], row["sha256"]): row for row in inputs}.values()),
        "config": common.file_record(SOURCE / "PROTOCOL.md"),
        "metrics": metrics,
        "split": "Original Shuttle 62 train, 14 reused validation, and optional 15 reused test matches; "
                 "score denominator restricted to focal matches with verified calendars and typed contacts.",
        "outputs": outputs,
        "limitations": [
            "Previous completed match minutes measure match exposure.",
            "Schedule archive documents true previous dates and can leave actual played durations missing.",
            "Only observed current shot families can supply the input.",
            "Intervals use tournament editions; the fresh scope is eight matches from one pair.",
        ],
    }


def save_stage(folder, tables, probabilities, predictor_audit, rows, prefix=""):
    for key, table in tables.items():
        common.save_csv(folder / f"{prefix}{key}.csv", table)
    probabilities.to_parquet(folder / f"{prefix}predictions.parquet", index=False)
    predictor_audit.join(rows[common.KEYS]).to_parquet(folder / f"{prefix}predictor_audit.parquet", index=False)


def develop(out, directory):
    from reserve_data import load_shuttle_reserve
    from tournament_features import BASE, PRIMARY, TWIN

    if out.exists():
        raise FileExistsError(f"Choose a new tournament-reserve output directory: {out}")
    head, code = source_version()
    _, calendar, source = load_calendar(directory, sources=("shuttle",))
    eligibility = calendar.loc[calendar.split.eq("validation")]
    feasibility = history_support(eligibility, eligibility)
    prepared_train = calendar.loc[calendar.split.eq("train")]
    if not feasibility["support_without_coefficient_met"] or prepared_train.match_id.nunique() < 2:
        print(json.dumps({"structural_support": feasibility, "training_matches": len(prepared_train),
                          "contact_outcomes_read": False, "empirical_metrics_computed": False}))
        return
    raw = load_shuttle_reserve(("train", "validation"))
    inputs = [*reserve.shared.input_records(raw), *source]
    strokes = reserve.zone.normalized_events(raw)
    train, val = (strokes.loc[strokes.split.eq(split)] for split in ("train", "validation"))
    if (train.match_id.nunique(), val.match_id.nunique()) != (62, 14) or set(train.match_id) & set(val.match_id):
        raise ValueError("Only the official 62/14 development split is permitted")
    dev, _ = selective_calendar(val, calendar, "validation")
    feasibility = history_support(calendar, dev)
    if not feasibility["support_without_coefficient_met"]:
        print(json.dumps({"structural_support": feasibility, "empirical_metrics_computed": False,
                          "fresh_confirmation_scored": False}))
        return
    state, coverage, train_rows = fit_development(train, calendar)
    rows, _, tables, prediction, diagnosis = partition_records(state, val, calendar, "validation")
    support = history_support(calendar, rows, state["arms"][PRIMARY])
    gate = primary_gate(tables["paired_intervals"], tables["metrics"], PRIMARY, (TWIN, BASE), support)
    state.update({
        "schema_version": 1, "code_commit": head, "sources": code, "selected": PRIMARY, "ablation": TWIN,
        "calendar_inputs": source, "development_inputs": inputs, "frozen_at_utc": common.utc_now(),
        "development_gate": gate, "fresh_confirmation_scored": False,
    })
    tables["coverage"] = [*coverage, *tables["coverage"]]
    tables["calendar_match_coverage"] = [
        *score_calendar_structure("train", train, calendar, train_rows), *tables["calendar_match_coverage"]
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tournament-dev-", dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        staged.mkdir()
        save_stage(staged, tables, prediction, diagnosis, rows, "development_")
        common.write_json(staged / "selection_frozen.json", state)
        common.write_json(staged / "development_gate.json", gate)
        staged.rename(out)
    common.write_json(out / "RUN.json", book_base(out, state, inputs, directory))
    print(json.dumps({
        "primary": PRIMARY, "gate": gate, "freeze_sha256": common.file_digest(out / "selection_frozen.json"),
        "fresh_confirmation_scored": False,
    }))


def retrospective(out, directory, digest):
    from reserve_data import load_shuttle_reserve
    from tournament_features import BASE, PRIMARY

    frozen = out / "selection_frozen.json"
    if common.file_digest(frozen) != digest:
        raise ValueError("Retrospective context requires the immutable selection SHA256")
    state = json.loads(frozen.read_text(encoding="utf-8"))
    _, code = source_version()
    _, calendar, source = load_calendar(directory, sources=("shuttle",))
    if code != state["sources"] or source != state["calendar_inputs"] or state["selected"] != PRIMARY:
        raise ValueError("Scoring scope or source changed since locking the development model")
    target = out / "retrospective"
    if target.exists():
        raise FileExistsError(f"Retrospective context already saved at {target}")
    raw = load_shuttle_reserve(("test",))
    test = reserve.zone.normalized_events(raw)
    if set(test.split) != {"test"} or test.match_id.nunique() != 15:
        raise ValueError("Only the 15 reused original test matches are permitted")
    label = "shuttle_reused_test"
    rows, probabilities, tables, prediction, diagnosis = partition_records(state, test, calendar, label)
    inputs = [*state["development_inputs"], *reserve.shared.input_records(raw)]
    known_f0 = test[["f0_L", "f0_W", "f0_C"]].notna().all(axis=1)
    exact = rows.loc[known_f0.loc[rows.index]]
    with TemporaryDirectory(prefix=".tournament-retrospective-", dir=out.parent) as tmp:
        staged = Path(tmp) / "retrospective"
        staged.mkdir()
        save_stage(staged, tables, prediction, diagnosis, rows)
        if not exact.empty:
            overlap = rows.index.isin(exact.index)
            f0_label = f"{label}_exact_F0"
            on_overlap = {arm: values[overlap] for arm, values in probabilities.items()}
            on_overlap["F0"] = exact[["f0_L", "f0_W", "f0_C"]].to_numpy(dtype=float)
            stats, losses, f0_pred = reserve.summarize(f0_label, exact, on_overlap)
            scores = [(name, "F0") for name in (PRIMARY, BASE)]
            intervals, events, per_match = compare_clusters(f0_label, exact, calendar, losses, scores)
            stats.update(paired_intervals=intervals, paired_tournaments=events, paired_matches=per_match)
            for name, table in stats.items():
                common.save_csv(staged / f"original_f0_{name}.csv", table)
            f0_pred.to_parquet(staged / "original_f0_predictions.parquet", index=False)
        common.write_json(staged / "status.json", {
            "context_only": True, "fresh_confirmation_scored": False,
            "selection_sha256": digest, "exact_F0_overlap_contacts": len(exact),
        })
        updated = Path(tmp) / "RUN.json"
        common.write_json(updated, book_base(out, state, inputs, directory, staged))
        staged.rename(target)
        updated.replace(out / "RUN.json")
    print(json.dumps({"exact_F0_overlap": len(exact), "retrospective_contacts": len(rows),
                      "fresh_confirmation_scored": False}))


def audit_external_sources(labels, predictor):
    from fresh_tournament import verify_tables

    report = verify_tables(labels, predictor)
    return {
        **report,
        "labels_file": common.file_record(labels),
        "predictor_file": common.file_record(predictor),
    }


def confirm_external(out, directory, digest, lock):
    from fresh_tournament import FRESH_IDS, ORIGINAL_LABEL_SHA256, ORIGINAL_PREDICTOR_SHA256, join_confirmed_labels
    from tournament_features import BASE, PRIMARY, TWIN

    frozen = out / "selection_frozen.json"
    if common.file_digest(frozen) != digest:
        raise ValueError("External confirmation requires the immutable development SHA256")
    state = json.loads(frozen.read_text(encoding="utf-8"))
    if not state["development_gate"]["met"] or state["selected"] != PRIMARY:
        raise ValueError("The frozen development gate has not qualified independent outcome access")
    _, current = source_version()
    if current != state["sources"]:
        raise ValueError("External estimator code changed after development")
    target = out / "confirmation"
    if target.exists():
        raise FileExistsError(f"External holdout already scored at {target}")
    _, calendar, external_calendar = load_calendar(directory, sources=("badmintondb",))
    if external_calendar != state["calendar_inputs"]:
        raise ValueError("Calendar bundle changed since locking the development model")
    calendar = calendar.loc[calendar.match_id.isin(FRESH_IDS)]
    if set(calendar.match_id) != set(FRESH_IDS) or calendar.tournament_id.nunique() < 3:
        raise ValueError("All eight held-out fixtures require named, verified tournament calendars")
    preflight = json.loads(lock.read_text(encoding="utf-8"))
    labels = ROOT / preflight["labels_file"]["path"]
    predictors = ROOT / preflight["predictor_file"]["path"]
    if (preflight["labels_file"]["sha256"], preflight["predictor_file"]["sha256"]) != (
        ORIGINAL_LABEL_SHA256, ORIGINAL_PREDICTOR_SHA256,
    ) or audit_external_sources(labels, predictors) != preflight:
        raise ValueError("The external source files or registered keys differ from the pinned original preflight")
    external = join_confirmed_labels(labels, predictors)
    label = "badmintondb_fresh"
    rows, _, tables, prediction, diagnosis = partition_records(state, external, calendar, label, fresh=True)
    if set(rows.match_id) != set(FRESH_IDS):
        raise ValueError("The fixed fresh source did not retain scoreable typed strokes in every fixture")
    support = history_support(calendar, rows, state["arms"][PRIMARY])
    gate = primary_gate(tables["paired_intervals"], tables["metrics"], PRIMARY, (TWIN, BASE), support)
    inputs = [preflight["labels_file"], preflight["predictor_file"], common.file_record(lock)]
    for path in (labels.parent / "rally_audit.csv", labels.parent / "source_hashes.csv",
                 predictors.parent / "history_coverage.csv", predictors.parent / "source_hashes.csv"):
        if path.is_file():
            inputs.append(common.file_record(path))
    quote = lambda path: shlex.quote(common.text_path(path))
    command = (
        f"python {quote(Path(__file__))} confirm --output {quote(out)} --inputs {quote(directory)}"
        f" --freeze-sha256 {digest} --source-lock {quote(lock)}"
    )
    with TemporaryDirectory(prefix=".tournament-confirmation-", dir=out.parent) as tmp:
        staged = Path(tmp) / "confirmation"
        staged.mkdir()
        save_stage(staged, tables, prediction, diagnosis, rows)
        common.write_json(staged / "gate.json", gate)
        common.write_json(staged / "status.json", {
            "command": command, "inputs": inputs, "fresh_confirmation_scored": True,
            "selection_sha256": digest, "tournament_editions": calendar.tournament_id.nunique(),
            "confirmed_matches": list(FRESH_IDS),
        })
        staged.rename(target)
        updated = Path(tmp) / "RUN.json"
        old = out / "retrospective"
        combined = book_base(out, state, state["development_inputs"], directory, old if old.exists() else None)
        if old.exists():
            previous = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
            combined["inputs"] = list({
                (x["path"], x["sha256"]): x for x in [*previous["inputs"], *combined["inputs"]]
            }.values())
        common.write_json(updated, combined)
        updated.replace(out / "RUN.json")
    print(json.dumps({"fresh_confirmation_scored": True, "gate": gate, "matches": len(FRESH_IDS)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    audit = sub.add_parser("audit", help="Read linked schedule metadata only, without any contact outcomes.")
    audit.add_argument("--snapshot", type=Path)
    preflight = sub.add_parser("audit-external", help="Verify eight fixed matches via key columns only.")
    from reserve_data import DEFAULT as HISTORY_INPUTS, BDB_FILE
    from external_bdb import DEFAULT_INPUT as EXTERNAL_LABELS

    preflight.add_argument("--labels", type=Path, default=EXTERNAL_LABELS)
    preflight.add_argument("--predictors", type=Path, default=HISTORY_INPUTS / BDB_FILE)
    preflight.add_argument("--snapshot", type=Path)
    dev = sub.add_parser("develop")
    old = sub.add_parser("retrospective")
    held = sub.add_parser("confirm")
    held.add_argument("--source-lock", type=Path, required=True)
    for stage in (old, held):
        stage.add_argument("--freeze-sha256", required=True)
    for stage in (dev, old, held):
        stage.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    for stage in (audit, dev, old, held):
        stage.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    args = parser.parse_args()
    if args.stage in ("audit", "audit-external"):
        if args.stage == "audit":
            report = audit_metadata(args.inputs.resolve())
        else:
            report = audit_external_sources(args.labels.resolve(), args.predictors.resolve())
        if args.snapshot is not None:
            common.write_json(args.snapshot.resolve(), report)
        print(json.dumps(report))
    elif args.stage == "develop":
        develop(args.output.resolve(), args.inputs.resolve())
    elif args.stage == "retrospective":
        retrospective(args.output.resolve(), args.inputs.resolve(), args.freeze_sha256)
    else:
        confirm_external(args.output.resolve(), args.inputs.resolve(), args.freeze_sha256, args.source_lock.resolve())


if __name__ == "__main__":
    main()
