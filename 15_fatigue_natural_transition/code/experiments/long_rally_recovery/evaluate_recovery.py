"""Held-tournament next-rally end probabilities from completed work and recovery."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PAPER = "https://doi.org/10.1371/journal.pone.0229604"
FILES = {
    "men": ("pone.0229604.s001.sav", "9f653944306d4484936fae5132ecd9490e7e233aa22b66ce9beba8b989afaef9"),
    "women": ("pone.0229604.s002.sav", "d3fbe90570baedd2f20e6534208ce11d02f179765c04dc56854b85d43e6c31ab"),
}
PREVIOUS = {
    "Tournament": "tournament_raw", "Round": "round_raw", "MatchDuration": "match_duration_audit_only",
    "Set": "set_number", "Rally": "previous_rally_number", "Interval": "recorded_interval",
    "Strokes": "work_count", "RallyTime": "work_seconds", "RestTime": "rest_seconds",
    "Player1Score": "preceding_score_a", "Player2Score": "preceding_score_b",
}
ALIASES = {
    "australia open": "australian open",
    "bwf world champions": "world championships",
    "dubai super series": "dubai superseries",
    "thaihot china open": "china open",
}
REGISTRY = ("B_context", "B_add", "B_add_U", "B_add_U_H")
SEED = 20261202
DRAWS = 10000
PROBABILITY_FLOOR = 1e-12
PRIOR_MULTIPLIER = 25.
PENALTY = 4.


def canonical_tournament(value):
    normalized = re.sub(r"\s+2015$", "", " ".join(value.casefold().strip().split()))
    return ALIASES.get(normalized, normalized)


def file_record(path, base):
    return {"path": path.relative_to(base).as_posix(), "bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest()}


def load_pairs(folder, *, with_target=False):
    """Only the registered next total is read after the source lock."""
    import pyreadstat

    subsets, records = [], []
    for i, (sex, (filename, checksum)) in enumerate(FILES.items(), 1):
        path = folder / filename
        source = file_record(path, folder)
        if source["sha256"] != checksum:
            raise ValueError(f"Unexpected source file SHA: {filename}")
        columns = [*PREVIOUS, "STROKES2"] if with_target else list(PREVIOUS)
        frame, _ = pyreadstat.read_sav(path, usecols=columns)
        frame = frame.rename(columns=PREVIOUS | {"STROKES2": "next_count"}).copy()
        frame["sex"] = sex
        frame["source_row"] = np.arange(1, len(frame) + 1)
        frame["tournament"] = frame["tournament_raw"].map(canonical_tournament)
        known = frame.drop(columns=["preceding_score_a", "preceding_score_b", "next_count"], errors="ignore")
        if known.isna().any(axis=None) or frame["tournament"].eq("").any():
            raise ValueError("Missing registered fields in the authoritative release")
        if not frame["set_number"].isin((1, 2, 3)).all():
            raise ValueError("Unknown prior rally set")
        if not (frame[["work_count", "work_seconds", "rest_seconds"]] > 0).all(axis=None):
            raise ValueError("Previous work counts, durations and following rest must be positive")
        subsets.append(frame)
        records.append({**source, "doi": f"{PAPER}.s{i:03d}", "path_base": "--input-dir"})
    frame = pd.concat(subsets, ignore_index=True)
    if tuple(len(part) for part in subsets) != (867, 822) or frame["tournament"].nunique() != 14:
        raise ValueError("Canonical tournament or source row count changed")
    return frame, records


def structural_audit(frame):
    rows = []
    for sex, part in frame.groupby("sex", sort=True):
        raw_event = ["tournament_raw", "round_raw", "match_duration_audit_only"]
        chronology = [*raw_event, "set_number", "previous_rally_number"]
        score = part["preceding_score_a"] + part["preceding_score_b"]
        rows.append({
            "source_sex": sex, "pairs": len(part), "canonical_tournaments": part["tournament"].nunique(),
            "raw_event_keys": len(part[raw_event].drop_duplicates()), "duplicate_candidate_keys": part.duplicated(chronology).sum(),
            "min_prior_seconds": part["work_seconds"].min(), "max_prior_seconds": part["work_seconds"].max(),
            "min_rest_seconds": part["rest_seconds"].min(), "max_rest_seconds": part["rest_seconds"].max(),
            "score_sum_one_before_recorded_ordinal": int(score.eq(part["previous_rally_number"] - 1).sum()),
        })
    return pd.DataFrame(rows)


def landmark_rows(frame, landmarks):
    """At stroke j, the next rally contributes iff it reached j; only equality labels the ending."""
    count = frame["next_count"]
    if not np.isfinite(count).all() or (count < 1).any() or not np.equal(count, np.floor(count)).all():
        raise ValueError("Known next-rally counts must be positive integers")
    output = []
    for stroke in landmarks:
        reached = count >= stroke
        part = frame.loc[reached].drop(columns="next_count")
        output.append(part.assign(stroke=stroke, end=count[reached].eq(stroke)))
    return pd.concat(output, ignore_index=True)


def prior_inputs(pairs):
    return pd.DataFrame({
        "log_prior_seconds": np.log1p(pairs["work_seconds"] / 20.),
        "log_prior_contacts": np.log1p(pairs["work_count"] / 20.),
        "log_rest_seconds": np.log1p(pairs["rest_seconds"] / 30.),
    }, index=pairs.index)


def _round(value):
    name = " ".join(value.casefold().split())
    return name if name not in {"group", "grupo b"} else "group stage"


def _work(pairs):
    return .5 * (pairs["work_seconds"] / 20. + pairs["work_count"] / 20.)


def _shrink(group, parent):
    return (len(group) * group.median() + PRIOR_MULTIPLIER * parent) / (len(group) + PRIOR_MULTIPLIER)


def fit_design(pairs):
    source = pairs.assign(work=_work(pairs))
    typical = source["work"].median()
    by_sex, by_set = {}, {}
    for sex, group in source.groupby("sex", sort=True):
        by_sex[sex] = _shrink(group["work"], typical)
        by_set[sex] = {str(int(k)): _shrink(g["work"], by_sex[sex]) for k, g in group.groupby("set_number")}
    knots = {
        column: part.quantile([1/3, 2/3]).tolist() for column, part in prior_inputs(source).items()
    }
    return {
        "rounds": sorted(set(source["round_raw"].map(_round))), "knots": knots,
        "work_global": typical, "work_by_sex": by_sex, "work_by_sex_set": by_set,
    }


def design(risks, state):
    stroke = risks["stroke"].to_numpy()
    female = risks["sex"].eq("women").to_numpy(dtype=float)
    rounds = risks["round_raw"].map(_round)
    score = risks[["preceding_score_a", "preceding_score_b"]].to_numpy(dtype=float)
    score_known = (np.isfinite(score) & (score >= 0.) & (score == np.floor(score))).all(axis=1)
    safe_score = np.where(score_known[:, None], score, 0.)
    values = {
        "women": female,
        **{f"set_{number}": risks["set_number"].eq(number) for number in (2, 3)},
        **{f"round_{name}": rounds.eq(name) for name in state["rounds"][1:]},
        "log_prior_rally_number": np.log1p(risks["previous_rally_number"]),
        "score_sum": safe_score.sum(axis=1),
        "absolute_score_difference": abs(safe_score[:, 0] - safe_score[:, 1]),
        "score_missing": ~score_known,
        "even_stroke": stroke % 2 == 0,
    }
    ranges = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 14), (15, np.inf))
    for lo, hi in ranges[1:]:
        flag = (stroke >= lo) & (stroke <= hi)
        values[f"stroke_from_{lo}"] = flag
        values[f"women_x_stroke_from_{lo}"] = flag * female
    context = pd.DataFrame(values, index=risks.index, dtype=float)
    raw = prior_inputs(risks)
    dose_main = {
        f"{column}_hinge_{j}": np.maximum(0., raw[column] - knot)
        for column, knots in state["knots"].items() for j, knot in enumerate(knots, 1)
    }
    additive = pd.concat([context, raw, pd.DataFrame(dose_main, index=risks.index)], axis=1)
    typical = np.array([
        state["work_by_sex_set"].get(sex, {}).get(str(int(number)),
                                                  state["work_by_sex"].get(sex, state["work_global"]))
        for sex, number in zip(risks["sex"], risks["set_number"], strict=True)
    ])
    recovery = np.exp(-risks["rest_seconds"] / 30.)
    opportunities = additive.assign(expected_work_remaining=typical * recovery)
    observed_dose = opportunities.assign(work_remaining=_work(risks) * recovery)
    return dict(zip(REGISTRY, (context, additive, opportunities, observed_dose), strict=True))


def fit_logistic(frame, outcome, *, sign_constrained=False):
    outcome = np.asarray(outcome, dtype=float)
    x = frame.to_numpy(dtype=float)
    if len(x) != len(outcome) or not np.isfinite(x).all() or not np.isin(outcome, (0, 1)).all():
        raise ValueError("Expected aligned finite discrete end-hazard training rows")
    numeric = np.array([
        name.startswith(("log_", "absolute_", "expected_", "work_")) or name == "score_sum"
        for name in frame
    ])
    mean, sd = np.zeros(x.shape[1]), np.ones(x.shape[1])
    mean[numeric] = x[:, numeric].mean(axis=0)
    sd[numeric] = x[:, numeric].std(axis=0)
    sd[sd == 0.] = 1.
    scaled = (x - mean) / sd
    size = len(x)

    def objective(coefficients):
        nuisance = coefficients[1:]
        eta = coefficients[0] + scaled @ nuisance
        error = expit(eta) - outcome
        loss = np.logaddexp(0., eta).sum() - np.dot(eta, outcome)
        gradient = np.r_[error.sum(), scaled.T @ error + PENALTY * nuisance]
        return (loss + PENALTY / 2. * np.dot(nuisance, nuisance)) / size, gradient / size

    bounds = [(None, None)] + [
        (0., None) if sign_constrained and name == "work_remaining" else (None, None) for name in frame
    ]
    result = minimize(objective, np.zeros(1 + x.shape[1]), bounds=bounds, method="L-BFGS-B",
                      jac=True, options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Held-tournament fit failed to converge: {result.message}")
    return {
        "columns": frame.columns.tolist(), "mean": mean.tolist(), "scale": sd.tolist(),
        "intercept": float(result.x[0]), "coefficient": result.x[1:].tolist(),
    }


def predict_logistic(fit, frame):
    x = (frame.loc[:, fit["columns"]].to_numpy(dtype=float) - fit["mean"]) / fit["scale"]
    return np.clip(expit(fit["intercept"] + x @ np.asarray(fit["coefficient"])),
                   PROBABILITY_FLOOR, 1. - PROBABILITY_FLOOR)


def crossfit(pairs, risks):
    forecasts = {name: np.full(len(risks), np.nan) for name in REGISTRY}
    all_parameters, folds = {}, []
    with threadpool_limits(limits=1):
        for tournament in sorted(set(risks["tournament"])):
            train_pairs = pairs.loc[pairs["tournament"].ne(tournament)]
            train, target = risks["tournament"].ne(tournament), risks["tournament"].eq(tournament)
            state = fit_design(train_pairs)
            train_blocks, test_blocks = design(risks.loc[train], state), design(risks.loc[target], state)
            fits = {}
            for name in REGISTRY:
                fits[name] = fit_logistic(train_blocks[name], risks.loc[train, "end"],
                                          sign_constrained=name == REGISTRY[-1])
                forecasts[name][target.to_numpy()] = predict_logistic(fits[name], test_blocks[name])
            state_record = {"preprocessing": state, "models": fits}
            all_parameters[tournament] = state_record
            selected = fits[REGISTRY[-1]]
            coefficient = selected["coefficient"][selected["columns"].index("work_remaining")]
            held_pairs = pairs.loc[pairs["tournament"].eq(tournament)]
            actual_h = _work(held_pairs) * np.exp(-held_pairs["rest_seconds"] / 30.)
            folds.append({
                "held_out_tournament": tournament, "training_pairs": len(train_pairs),
                "training_risk_strokes": int(train.sum()), "held_out_risk_strokes": int(target.sum()),
                "held_out_men_pairs": int((target & risks.sex.eq("men") & risks.stroke.eq(1)).sum()),
                "held_out_women_pairs": int((target & risks.sex.eq("women") & risks.stroke.eq(1)).sum()),
                "standardized_work_coefficient": coefficient,
                "held_out_work_remaining_min": actual_h.min(), "held_out_work_remaining_max": actual_h.max(),
            })
    if not all(np.isfinite(p).all() for p in forecasts.values()):
        raise ValueError("Forecasts did not cover every eligible risk row")
    return forecasts, all_parameters, pd.DataFrame(folds)


def _risk_losses(outcome, probability):
    return -np.log(np.where(outcome, probability, 1. - probability))


def summarize(risks, forecasts):
    rows, paired, tournament_details = [], [], []
    comparisons = (("B_add", "B_context"), ("B_add_U", "B_add"),
                   ("B_add_U_H", "B_context"), ("B_add_U_H", "B_add"), ("B_add_U_H", "B_add_U"))
    masks = {
        "pooled": np.ones(len(risks), dtype=bool),
        "men": risks["sex"].eq("men").to_numpy(), "women": risks["sex"].eq("women").to_numpy(),
        "strokes_1_to_4": risks["stroke"].le(4).to_numpy(),
        "strokes_5_and_later": risks["stroke"].gt(4).to_numpy(),
    }
    for cohort, mask in masks.items():
        keep = risks.loc[mask]
        outcome = keep["end"].to_numpy()
        losses = {name: _risk_losses(outcome, p[mask]) for name, p in forecasts.items()}
        begins = ~keep.duplicated(["sex", "source_row"])
        rally_count = int(begins.sum())
        full_rallies = cohort in ("pooled", "men", "women")
        for name, loss in losses.items():
            rows.append({
                "cohort": cohort, "model": name, "risk_strokes": len(keep), "rallies": rally_count,
                "tournaments": keep["tournament"].nunique(), "ends_within_scope": int(outcome.sum()),
                "observed_end_rate": outcome.mean(), "predicted_end_rate": forecasts[name][mask].mean(),
                "nll_per_risk_stroke": loss.mean(),
                "nll_per_rally": loss.sum() / rally_count if full_rallies else None,
                "brier_per_risk_stroke": np.square(forecasts[name][mask] - outcome).mean(),
            })
        for model, reference in comparisons:
            difference = losses[model] - losses[reference]
            group = keep.assign(delta=difference, rally_start=begins).groupby("tournament").agg(
                delta=("delta", "sum"), strokes=("delta", "size"), rallies=("rally_start", "sum"),
            )
            draws = np.random.default_rng(SEED).integers(len(group), size=(DRAWS, len(group)))
            total = group["delta"].to_numpy()[draws].sum(axis=1)
            bases = {"nll_per_risk_stroke": ("strokes", losses[reference].mean())}
            if full_rallies:
                bases["nll_per_rally"] = ("rallies", losses[reference].sum() / rally_count)
            for metric, (count_name, reference_nll) in bases.items():
                counts = group[count_name]
                delta = difference.sum() / counts.sum()
                relative = -delta / reference_nll
                boot = total / counts.to_numpy()[draws].sum(axis=1)
                lo, hi = np.quantile(boot, [.025, .975])
                lower = group["delta"].lt(0.)
                common = {"cohort": cohort, "model": model, "reference": reference, "metric": metric}
                paired.append({
                    **common, "at_risk_strokes": len(keep), "rallies": rally_count, "tournaments": len(group),
                    "delta": delta, "ci_low": lo, "ci_high": hi,
                    "relative_improvement": relative, "reference_nll": reference_nll,
                    "tournaments_improved": int(lower.sum()), "tournaments_tied": int(group.delta.eq(0.).sum()),
                    "equal_tournament_delta": (group["delta"] / counts).mean(),
                })
                for key, detail in group.iterrows():
                    tournament_details.append({
                        **common, "tournament": key, "delta": detail["delta"] / detail[count_name],
                        "sum_loss_delta": detail["delta"], "risk_strokes": int(detail["strokes"]),
                        "rallies": int(detail["rallies"]),
                    })
    return tuple(pd.DataFrame(table) for table in (rows, paired, tournament_details))


def count_calibration(pairs, states):
    """Check the held-out count distribution by fixed horizons, including rallies ending sooner."""
    horizons = (4, 8, 12, 20)
    estimates = []
    with threadpool_limits(limits=1):
        for tournament, part in pairs.groupby("tournament", sort=True):
            state = states[tournament]
            working = pd.concat([part.assign(stroke=k) for k in range(1, horizons[-1] + 1)], ignore_index=True)
            for model, values in design(working, state["preprocessing"]).items():
                hazard = predict_logistic(state["models"][model], values).reshape(horizons[-1], len(part))
                probabilities = 1. - np.cumprod(1. - hazard, axis=0)
                for horizon in horizons:
                    estimates.append(part[["sex", "source_row"]].assign(
                        model=model, horizon=horizon, observed=part["next_count"].le(horizon).astype(int),
                        predicted=probabilities[horizon - 1],
                    ))
    counts = pd.concat(estimates, ignore_index=True)
    full = pd.concat([counts, counts.assign(sex="pooled")], ignore_index=True)
    return full.groupby(["sex", "model", "horizon"], as_index=False).agg(
        pairs=("source_row", "size"), observed_proportion=("observed", "mean"),
        predicted_probability=("predicted", "mean"),
    )


def gate_summary(paired, folds, pairs):
    headline = paired[
        paired["cohort"].eq("pooled") & paired["model"].eq("B_add_U_H")
        & paired["reference"].isin(("B_add", "B_add_U")) & paired["metric"].eq("nll_per_risk_stroke")
    ]
    tests = {}
    for row in headline.itertuples(index=False):
        tests[row.reference] = {
            "delta_nll_per_risk_stroke": float(row.delta), "ci_low": float(row.ci_low), "ci_high": float(row.ci_high),
            "relative_improvement": float(row.relative_improvement),
            "passes": bool(row.delta <= -.001 and row.relative_improvement >= .02 and row.ci_high < 0.),
        }
    dose = pairs.assign(dose=_work(pairs) * np.exp(-pairs["rest_seconds"]/30.))
    varying = int(dose.groupby("tournament")["dose"].nunique().gt(1).sum())
    slope = folds["standardized_work_coefficient"]
    return {
        "reference_comparisons": tests, "median_standardized_work_coefficient": float(slope.median()),
        "folds_positive_standardized_work_coefficient": int(slope.gt(1e-6).sum()),
        "tournaments_with_varying_dose": varying,
        "passes": bool(len(tests) == 2 and all(t["passes"] for t in tests.values())
                       and slope.median() > 1e-6 and 3 * varying >= 2 * len(folds)),
    }


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Expected the independent badminton repository")
    directory = HERE.relative_to(ROOT).as_posix()
    required = {f"{directory}/{name}" for name in ("PROTOCOL.md", "evaluate_recovery.py", "test_evaluate_recovery.py")}
    if not required.issubset(set(git("ls-files", "--", directory).splitlines())) or git(
        "status", "--porcelain", "--untracked-files=all", "--", directory
    ):
        raise ValueError("Commit the temporal study protocol, evaluator and tests before scoring")
    return git("rev-parse", "HEAD"), [file_record(ROOT / name, ROOT) for name in sorted(required)]


def build_manifest(head, source, inputs, stage, output):
    script = Path(__file__).relative_to(ROOT).as_posix()
    target = output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else output.as_posix()
    return {
        "schema_version": 1, "status": "completed", "run_id": output.name, "code_commit": head,
        "command": f'python "{script}" --input-dir "$GomezInput" --output "{target}"',
        "seed": SEED, "bootstrap_draws": DRAWS,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: version(name) for name in (
                            "numpy", "pandas", "pyreadstat", "scipy", "threadpoolctl",
                        )}},
        "inputs": inputs, "config": file_record(HERE / "PROTOCOL.md", ROOT), "source": source,
        "split": "Leave each of 14 canonical 2015 tournaments out in turn with both sexes in the same holdout.",
        "metrics": "metrics.csv; paired_intervals.csv; per_tournament.csv; gate.json",
        "outputs": [file_record(path, stage) for path in sorted(stage.iterdir())],
        "limitations": [
            "Retrospective data are selected completed long-rally pairs, not complete chronological match records.",
            "The two labels are end at the current ordinal and continue. No fault, winner, athlete-specific "
            "performance, or 16-zone F0 is inferred.",
            "Work counts and elapsed broadcast-observed recovery are proxies. Rest is not assigned at random.",
        ],
    }


def run(folder, output):
    if output.exists():
        raise FileExistsError(f"Use a new long-rally recovery run directory: {output}")
    head, source = source_version()
    frame, inputs = load_pairs(folder, with_target=True)
    total = frame["next_count"]
    eligible = np.isfinite(total) & total.ge(1.) & total.eq(np.floor(total))
    coverage = pd.crosstab(frame["sex"], eligible).reindex(columns=[False, True], fill_value=0)
    coverage.columns = ["invalid_or_missing_next_count", "pair_count_eligible"]
    pairs = frame.loc[eligible].copy()
    risks = landmark_rows(pairs, tuple(range(1, int(pairs["next_count"].max()) + 1)))
    forecasts, fold_state, folds = crossfit(pairs, risks)
    metrics, paired, per_tournament = summarize(risks, forecasts)
    count_check = count_calibration(pairs, fold_state)
    prediction = risks[["sex", "source_row", "tournament", "stroke", "end"]].assign(**forecasts)
    summary = gate_summary(paired, folds, pairs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".long-rally-recovery-", dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        for name, table in (
            ("metrics", metrics), ("paired_intervals", paired), ("per_tournament", per_tournament),
            ("folds", folds), ("risk_predictions", prediction), ("coverage", coverage.reset_index()),
            ("source_audit", structural_audit(frame)), ("count_calibration", count_check),
        ):
            table.to_csv(stage / f"{name}.csv", index=False)
        for name, state in (("fold_state", fold_state), ("gate", summary),
                            ("RUN", None)):
            if state is None:
                state = build_manifest(head, source, inputs, stage, output)
            (stage / f"{name}.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"Scored {len(pairs)} selected rally pairs with {len(risks)} at-risk strokes in 14 held tournaments.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit-only", action="store_true")
    action.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.audit_only:
        frame, _ = load_pairs(args.input_dir.resolve())
        print(structural_audit(frame).to_string(index=False))
    else:
        run(args.input_dir.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
