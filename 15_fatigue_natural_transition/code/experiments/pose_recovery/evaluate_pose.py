"""Held-edition evaluation of observed past pose recovery and measured workload."""

import argparse
from importlib.metadata import version
import json
from math import comb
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
for dependency in ("fatigue_reserve", "observed_reserve", "tournament_reserve"):
    sys.path.insert(0, str(SOURCE.parent / dependency))
import evaluate_reserve as reserve  # noqa: E402
from evaluate_observed import encode, encode_fit, fit_composite  # noqa: E402
from fresh_tournament import exact_cluster_bounds  # noqa: E402

from pose_state import (
    ANCHOR, BASE, HISTORY, KEYS, OPPORTUNITY, PRIMARY, TWIN, blocks_for_event, fit_references,
)

common = reserve.common
ROOT, TOPIC = reserve.ROOT, reserve.TOPIC
DEFAULT_INPUT = TOPIC / "results/pose_recovery_inputs/responses.parquet"
DEFAULT_LABELS = TOPIC / "results/movement_end_inputs/bfmd_contacts.parquet"
DEFAULT_OUTPUT = TOPIC / "results/runs/20261202-observed-pose-recovery"
EDITION = "source_edition"
UPPER_QUANTILE = .975
RELATIVE_MINIMUM = .02
ARMS = (BASE, TWIN, PRIMARY)
REGISTERED_EDITIONS = (
    "KAPAL-API-Indonesia-Open", "PETRONAS-Malaysia-Open", "VICTOR-China-Open", "YONEX-All-England-Open",
)


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Git root must be the isolated research repository")
    folder = common.text_path(SOURCE)
    dependencies = (
        "fatigue_reserve/evaluate_reserve.py", "fatigue_reserve/reserve_data.py", "fatigue_reserve/reserve_features.py",
        "observed_reserve/evaluate_observed.py", "observed_reserve/observed_data.py", "observed_reserve/observed_features.py",
        "tournament_reserve/fresh_tournament.py", "tournament_reserve/tournament_features.py",
        "capacity_challenge/challenge_features.py", "contact_offset/evaluate_offset.py",
        "contact_offset/historical_anchor.py", "movement_end/evaluate.py", "movement_end/data.py",
        "portable_end/evaluate_portable.py", "portable_end/portable_features.py", "portable_end/external_bdb.py",
        "contact_zone/evaluate_contact_zone.py", "contact_zone/zone_features.py", "contact_zone/fine_data.py",
        "contact_zone/build_fine_cohort.py", "contact_zone/fetch_finebadminton.py",
    )
    paths = [common.text_path(SOURCE.parent / name) for name in dependencies]
    paths.append(common.text_path(TOPIC / "code/src/natural_transition.py"))
    required = {f"{folder}/{name}" for name in (
        "PROTOCOL.md", "evaluate_pose.py", "pose_state.py", "pose_measure.py", "pose_ground.py", "prepare_pose.py",
    )} | set(paths)
    tracked = git("ls-files", "--", folder, *paths).splitlines()
    if not required.issubset(tracked) or git("status", "--porcelain", "--untracked-files=all", "--", folder, *paths):
        raise ValueError("Commit the pose assessment protocol and code before scoring the reused cohort")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / name) for name in tracked]


def attached_editions(raw):
    names = raw.match_id.str.split("-2025-", n=1).str[0]
    if set(names) != set(REGISTERED_EDITIONS):
        raise ValueError("The native inputs do not match the four registered BFMD event editions")
    groups = raw.assign(**{EDITION: names}).groupby(EDITION).match_id.nunique()
    if not groups.eq(3).all():
        raise ValueError("The four held-out editions must each contain three native matches")
    return raw.assign(**{EDITION: names})


def stack(frames, order):
    return {name: pd.concat([item[name] for item in frames]).loc[order] for name in frames[0]}


def build_predictors(raw):
    """Outer and inner held-edition references on full input streams before reading outcomes."""
    folds = {}
    full = raw[EDITION]
    for held in sorted(full.unique()):
        train = raw.loc[full.ne(held)]
        test = raw.loc[full.eq(held)]
        reference = fit_references(train)
        held_blocks, audit = blocks_for_event(test, reference)
        inner_parts, counts = [], []
        for inner in sorted(train[EDITION].unique()):
            refit = fit_references(train.loc[train[EDITION].ne(inner)])
            known = train.loc[train[EDITION].eq(inner)]
            inner_parts.append(blocks_for_event(known, refit)[0])
            counts.append({
                "outer_held": held, "inner_held": inner,
                "reference_editions": sorted(set(train[EDITION]) - {inner}),
                "reference_completed_windows": refit["responses"]["pooled_n"],
                "reference_observed_effort": refit["effort"]["pooled_n"],
            })
        folds[held] = {
            "train": stack(inner_parts, train.index), "test": held_blocks, "feature_audit": audit,
            "deployment_reference": reference, "reference_summary": counts,
        }
    return folds


def join_archived_outcomes(raw, label_path):
    # These columns are intentionally opened only after all causal features have been constructed.
    designated = pd.read_parquet(label_path, columns=[*KEYS, "time", "event", "actor_a"])
    if designated.duplicated(KEYS).any() or not designated.event.isin((0, 1, 2)).all():
        raise ValueError("Expected only exact archived native BFMD outcome labels")
    master = raw[[*KEYS, "frame", "player", EDITION]].copy()
    master["source_row"] = master.index
    rows = master.merge(designated, on=KEYS, how="inner", validate="one_to_one")
    if len(rows) != len(designated) or not np.allclose(30 * rows.time, rows.frame, rtol=0, atol=1e-5):
        raise ValueError("Archived BFMD labels did not align to exact native contact and frame IDs")
    roster = rows[["match_id", "player", "actor_a"]].drop_duplicates()
    if roster.duplicated(["match_id", "player"]).any() or roster.duplicated(["match_id", "actor_a"]).any():
        raise ValueError("Archived current actor and native named physical athlete disagree")
    known = rows.event.to_numpy(dtype=int)
    rows["event"] = np.asarray(common.EVENTS)[known]
    return rows.set_index("source_row").sort_index()


def fit_fold(rows, matrices, held):
    train, test = (rows.loc[selector] for selector in (rows[EDITION].ne(held), rows[EDITION].eq(held)))
    train_index, test_index = train.index, test.index
    train_block, test_block = matrices["train"], matrices["test"]
    for blocks in (train_block, test_block):
        reserve.check_no_dose(blocks[PRIMARY], blocks[TWIN], HISTORY)
    prior, oof_prior, _ = reserve.fit_instant_anchor(
        train_block[ANCHOR].loc[train_index], train.event.to_numpy(), train[EDITION],
    )
    anchor = common.predict(prior, test_block[ANCHOR].loc[test_index])
    design = encode_fit(train_block[BASE].loc[train_index])
    x_train = encode(train_block[BASE].loc[train_index], design)
    x_test = encode(test_block[BASE].loc[test_index], design)
    fit, probabilities = {}, {ANCHOR: anchor}
    for arm in ARMS:
        if arm == BASE:
            train_extra = test_extra = None
        else:
            terms = list(OPPORTUNITY) if arm == TWIN else [*OPPORTUNITY, *HISTORY]
            train_extra, test_extra = train_block[arm].loc[train_index, terms], test_block[arm].loc[test_index, terms]
        fit[arm] = fit_composite(x_train, train_extra, train.event.to_numpy(), oof_prior)
        inputs = x_test if test_extra is None else x_test.join(test_extra)
        probabilities[arm] = reserve.predict_history(fit[arm], inputs, anchor)
    return probabilities, {
        "models": fit, "prior": prior, "common_encoding": design, "held_edition": held,
        "training_matches": sorted(train.match_id.unique()), "scored_matches": sorted(test.match_id.unique()),
    }


def support_terms(rows, audit, models):
    info = rows[["match_id", EDITION]].join(audit)
    result = []
    for role, fit_head in (("actor", "actor_loss"), ("receiver", "receiver_nonreturn")):
        history = f"{role}_history"
        coefficient = []
        for name, state in models.items():
            head = state["models"][PRIMARY][fit_head]
            coefficient.append({"held_edition": name, "coefficient": head["coefficient"][head["columns"].index(history)]})
        typical = float(np.median([entry["coefficient"] for entry in coefficient]))
        field = f"as_of_{role}_contrast"
        exposure = info.groupby(["match_id", EDITION])[field].agg(["min", "max"])
        growing = exposure["max"].sub(exposure["min"]).gt(1e-6)
        matches = int(growing.sum())
        editions = exposure.index.get_level_values(EDITION)[growing].nunique()
        result.append({
            "role": role, "held_coefficients": coefficient, "median_coefficient": typical,
            "matches_with_support": matches, "editions_with_support": int(editions),
            "contacts_with_mature_past_sample": int(info[f"as_of_{role}_mature_observations"].gt(0.).sum()),
            "met": typical > 1e-6 and matches >= 8 and editions >= 3,
        })
    return {"met": any(term["met"] for term in result), "roles": result}


def interval_tables(rows, losses):
    paired, by_event, by_match = [], [], []
    edition = rows[EDITION]
    cohort = "bfmd_held_edition_exploratory"
    tests = [(PRIMARY, TWIN), (PRIMARY, BASE), (TWIN, BASE), (BASE, ANCHOR)]
    for arm, reference in tests:
        for metric in ("nll", "brier"):
            delta = losses[arm][metric] - losses[reference][metric]
            tags = {"cohort": cohort, "model": arm, "reference": reference, "metric": metric}
            info, detail = reserve.shared.match_comparison(delta, edition, exact=True)
            totals = common.match_totals(delta, edition)
            lower, upper = exact_cluster_bounds(totals["sum"], totals["size"], UPPER_QUANTILE)
            n = len(totals)
            info.update(ci_low=lower, ci_high=upper, upper_quantile=UPPER_QUANTILE,
                        cluster="tournament_edition", exact_compositions=comb(2 * n - 1, n - 1), editions=n,
                        edition_wins=info.pop("match_wins"), edition_ties=info.pop("match_ties"),
                        equal_edition_delta=info.pop("match_mean_delta"))
            info.pop("bootstrap_seed")
            info.pop("bootstrap_draws")
            info["matches"] = rows.match_id.nunique()
            paired.append({**tags, **info})
            by_event.extend({**tags, "source_edition": row.pop("match_id"), **row} for row in detail)
            grouped = common.match_totals(delta, rows.match_id)
            by_match.extend({
                **tags, "match_id": match, "strokes": int(size), "sum_delta": float(total),
                "delta": float(total / size),
            } for match, total, size in grouped.itertuples())
    return paired, by_event, by_match


def gate(pairs, metrics, support):
    nll = {row["model"]: row["nll"] for row in metrics}
    comparisons = [
        reserve.effect_gate(pair, nll[pair["reference"]], relative_minimum=RELATIVE_MINIMUM)
        for pair in pairs if pair["model"] == PRIMARY and pair["metric"] == "nll"
    ]
    if {pair["reference"] for pair in comparisons} != {BASE, TWIN}:
        raise ValueError("The prespecified model requires both paired comparisons")
    return {"met": support["met"] and all(row["met"] for row in comparisons),
            "absolute_and_relative": comparisons, "pose_history_support": support, "fresh_confirmatory_evidence": False}


def conduct(raw, folds, scored):
    all_predictions = {name: pd.DataFrame(index=scored.index, columns=list(common.EVENTS), dtype=float)
                       for name in (ANCHOR, *ARMS)}
    fit, audits, references = {}, [], []
    with threadpool_limits(limits=1):
        for held, matrices in folds.items():
            probabilities, state = fit_fold(scored, matrices, held)
            used = scored.index[scored[EDITION].eq(held)]
            for model, prob in probabilities.items():
                all_predictions[model].loc[used] = prob
            fit[held] = {**state, "pose_movement_reference": matrices["deployment_reference"]}
            audits.append(matrices["feature_audit"])
            references.extend(matrices["reference_summary"])
    audit = pd.concat(audits).loc[raw.index]
    predictions = {key: prob.to_numpy() for key, prob in all_predictions.items()}
    label = "bfmd_held_edition_exploratory"
    tables, loss, probabilities = reserve.summarize(label, scored, predictions)
    pairs, event, matches = interval_tables(scored, loss)
    evidence = support_terms(scored, audit.loc[scored.index], fit)
    primary_gate = gate(pairs, tables["metrics"], evidence)
    valid = raw.loc[raw.response_valid].sort_values("frame", kind="stable")
    same_player = ["match_id", "set_id", "rally_id", "player"]
    frame_gap = valid.groupby(same_player, sort=False).frame.diff()
    observed_overlap = frame_gap.between(1, 28)
    qc = raw.assign(
        shares_previous_window=raw.index.isin(valid.index[observed_overlap]),
        is_censored=raw.censored.eq(True),
    )
    count = qc.groupby([EDITION, "match_id", "player", "side", "shot_type", "reason"], dropna=False).agg(
        all_native_contacts=("frame", "size"), observed_windows=("response_valid", "sum"),
        censored=("is_censored", "sum"), overlapping_previous_window=("shares_previous_window", "sum"),
    )
    thickness = count.reset_index().to_dict(orient="records")
    match_by_presence = raw[[*KEYS, "frame", EDITION, "side"]].join(audit)
    match_by_presence["exact_scored"] = match_by_presence.index.isin(scored.index)
    by_side = []
    for side, group in scored.groupby(raw["side"].reindex(scored.index)):
        included = scored.index.isin(group.index)
        view = {key: p[included] for key, p in predictions.items()}
        measurements = common.summarize(label, scored.loc[included], view)[0]
        by_side.extend({"camera_side": side, **item} for item in measurements)
    tables.update(
        paired_intervals=pairs, paired_editions=event, paired_matches=matches,
        per_side_metrics=by_side, raw_window_support=thickness, reference_folds=references,
    )
    return fit, tables, primary_gate, probabilities, match_by_presence


def run_pipeline(input_file, labels, out):
    if out.exists():
        raise FileExistsError(f"Choose an unused pose-recovery output directory: {out}")
    revision, code = source_version()
    provenance = json.loads((input_file.parent / "source_hashes.json").read_text(encoding="utf-8"))
    known = {row["path"]: row for row in provenance["results"]}
    for declared in (input_file, input_file.parent / "coverage.csv"):
        raw_record = common.file_record(declared, declared.parent)
        if known.get(declared.name) != raw_record:
            raise ValueError("Derived response inputs changed after source measurement")
    raw = attached_editions(pd.read_parquet(input_file))
    if len(raw) != 11301 or raw.match_id.nunique() != 12:
        raise ValueError("Expected full native BFMD streams in the predeclared scope")
    folds = build_predictors(raw)
    scored = join_archived_outcomes(raw, labels)
    fit, records, primary_gate, probabilities, support = conduct(raw, folds, scored)
    inputs = [
        common.file_record(file) for file in (
            input_file, input_file.parent / "source_hashes.json", input_file.parent / "coverage.csv",
            labels, labels.parent / "source_hashes.csv", labels.parent / "rally_audit.csv",
        )
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pose-recovery-", dir=out.parent) as temporary:
        stage = Path(temporary) / out.name
        stage.mkdir()
        for table, values in records.items():
            common.save_csv(stage / f"{table}.csv", values)
        probabilities.to_parquet(stage / "predictions.parquet", index=False)
        support.to_parquet(stage / "as_of_feature_support.parquet", index=False)
        common.write_json(stage / "gate.json", primary_gate)
        common.write_json(stage / "held_edition_models.json", {
            "schema_version": 1, "code_commit": revision, "sources": code, "held_edition_fits": fit,
            "event_order": list(common.EVENTS), "selected": PRIMARY,
            "reference_control": BASE, "twin": TWIN, "fresh_confirmation_scored": False,
        })
        q = lambda p: shlex.quote(common.text_path(p))
        command = f"python {q(Path(__file__))} --input {q(input_file)} --labels {q(labels)} --output {q(out)}"
        common.write_json(stage / "RUN.json", {
            "schema_version": 1, "run_id": out.name, "code_commit": revision, "status": "completed", "command": command,
            "seed": common.SEED, "split": "Leave each of the four complete pre-used BFMD tournament editions out once.",
            "config": common.file_record(SOURCE / "PROTOCOL.md"), "inputs": inputs,
            "outputs": [common.file_record(candidate, stage) for candidate in sorted(stage.iterdir())],
            "metrics": "metrics.csv; paired_intervals.csv; paired_editions.csv; gate.json",
            "environment": {
                "python": platform.python_version(), "platform": platform.platform(),
                "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")},
            },
            "limitations": [
                "Broadcast projected leg-extension timing measures pose recovery under one viewing geometry.",
                "Whole-edition sampling has four units; exhaustive sign flips are descriptive.",
                "All BFMD editions were used elsewhere and are contextual rather than fresh.",
            ],
        })
        stage.rename(out)
    print(json.dumps({
        "primary": PRIMARY, "gate": primary_gate, "retained": len(scored),
        "native_contacts": len(raw), "editions": scored[EDITION].nunique(),
        "fresh_confirmation_scored": False,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_pipeline(args.input.resolve(), args.labels.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
