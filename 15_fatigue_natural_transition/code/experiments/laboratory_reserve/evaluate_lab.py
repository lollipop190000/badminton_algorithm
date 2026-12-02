"""Held-athlete next-stage smash forecasts within a published laboratory protocol."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STAGES = (0, 20, 40, 60)
OUTCOMES = ("speed_km_h", "accuracy_points")
MODELS = ("rested", "scheduled", "scheduled_prior", "bounded_schedule", "bounded_prior", "bounded_capacity")
K_GRID = np.array([.1, .25, .5, 1., 2.])
RIDGE = .1
SEED = 20261202
DRAWS = 10000
S1_HASH = "cb5f7ff924a7b3c1c56ff949c7919023a68554fdb1202cc58dafaf5ac5963c41"
S2_HASH = "a0d887daadbdcedc7f058ca44ef34da87a78fc5876596028e806d627a1c036fc"
S1_COLUMNS = ("number", "gender", "VASF_0", "RPE_0", "RMSSD (ms)_0", "VASF_20", "RPE_20",
              "RMSSD (ms)_20", "VASF_40", "RPE_40", "RMSSD (ms)_40", "VASF_60", "RPE_60")
S2_COLUMNS = ("number", "gender", "time (min)", "speed", "accuracy")
PAPER = "https://doi.org/10.1371/journal.pone.0337467"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_record(path, base):
    return {"path": path.relative_to(base).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)}


def input_rows(folder, filename, sheet, expected_hash, columns):
    path = folder / filename
    if digest(path) != expected_hash:
        raise ValueError(f"Public data source hash differs: {filename}")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book[sheet].values if sheet else book.active.values)
        if next(rows) != columns:
            raise ValueError(f"Source schema changed: {filename}")
        return [row for row in rows if any(cell is not None for cell in row)]
    finally:
        book.close()


def source_audit(folder):
    fatigue = input_rows(folder, "s001.xlsx", None, S1_HASH, S1_COLUMNS)
    performance = input_rows(folder, "s002.xlsx", "Portrait", S2_HASH, S2_COLUMNS)
    fatigue_sex = {key: sex for key, sex, *_ in fatigue}
    performance_sex = {key: sex for key, sex, *_ in performance}
    if len(fatigue_sex) != len(fatigue) or any(None in row for row in fatigue):
        raise ValueError("Unexpected duplicated or incomplete fatigue worksheet rows")
    by_subject = {}
    for key, sex, minute, speed, accuracy in performance:
        if None in (key, sex, minute, speed, accuracy) or performance_sex[key] != sex:
            raise ValueError("Missing value or inconsistent sex code within one performance ID")
        stage = by_subject.setdefault(key, {})
        if minute in stage:
            raise ValueError("Duplicate performance subject-stage")
        stage[minute] = (speed, accuracy)
    if any(set(stage) != set(STAGES) for stage in by_subject.values()):
        raise ValueError("A performance athlete lacks a required stage")
    checks = {
        "source": PAPER, "s1_ids": len(fatigue_sex), "s2_ids": len(performance_sex),
        "s2_complete_four_stage_pairs": len(by_subject),
        "s1_reported_sex_codes": dict(sorted(Counter(fatigue_sex.values()).items())),
        "s2_reported_sex_codes": dict(sorted(Counter(performance_sex.values()).items())),
        "paper_reported_counts": {"male": 20, "female": 4},
        "id_overlap": len(fatigue_sex.keys() & performance_sex.keys()),
        "sex_code_conflicts": sorted(key for key in fatigue_sex.keys() & performance_sex.keys()
                                     if fatigue_sex[key] != performance_sex[key]),
        "unmatched_performance_ids": sorted(performance_sex.keys() - fatigue_sex.keys()),
        "rmssd_stages_min": [0, 20, 40], "rmssd_60_column": False, "cross_file_model_linkage": False,
    }
    if (checks["s1_ids"], checks["s2_ids"], checks["unmatched_performance_ids"]) != (24, 25, [25]):
        raise ValueError("The study cohort no longer matches the registered source audit")
    return checks, by_subject


def _curves(k):
    return -np.expm1(-np.arange(1, 4)[:, None] * np.asarray(k))


def _amplitude(delta, k):
    curves = _curves(k)
    return np.maximum(0., -(delta * curves).mean(axis=(0, 1)) / np.square(curves).mean(axis=0))


def _nested_shape(delta):
    errors = np.zeros((len(K_GRID), delta.shape[-1]))
    for i, held in enumerate(delta):
        kept = np.arange(len(delta)) != i
        for j, k in enumerate(K_GRID):
            estimates = -_curves(k) * _amplitude(delta[kept], k)
            errors[j] += np.square(held - estimates).mean(axis=0)
    return K_GRID[errors.argmin(axis=0)]


def _extra_deficit(lag, k, stage):
    prior_below_stage = np.clip(-lag, 0., 3.).mean(axis=-1, keepdims=True)
    return np.exp(-np.asarray(stage) * k) * (-np.expm1(-.25 * prior_below_stage))


def _fit_others(other):
    delta = other - other[:, [0]]
    common = delta.mean(axis=0)
    scale = other[:, 0].std(axis=0, ddof=1)
    if (scale == 0).any():
        raise ValueError("Training baseline outcomes require positive variance")
    y = (delta[:, 1:] - common[1:]) / scale
    lag = (delta[:, :-1] - common[:-1]) / scale
    x, residual = lag.reshape(-1, len(OUTCOMES)), y.reshape(-1, len(OUTCOMES))
    coef = np.linalg.solve(x.T @ x / len(x) + RIDGE * np.eye(x.shape[1]), x.T @ residual / len(x))
    k = _nested_shape(delta[:, 1:])
    amplitude = _amplitude(delta[:, 1:], k)
    extra = _extra_deficit(lag, k, np.arange(1, 4)[:, None]).reshape(-1, len(OUTCOMES))
    extra_sd = extra.std(axis=0)
    extra_sd = np.where(extra_sd > 0., extra_sd, 1.)
    z = extra / extra_sd
    unexplained = residual - x @ coef
    contraction = np.maximum(0., -(z * unexplained).mean(axis=0) / (np.square(z).mean(axis=0) + RIDGE))
    return {
        "stage_change": common, "baseline_sd": scale, "prior_coef": coef,
        "curve_k": k, "amplitude": amplitude, "reserve_sd": extra_sd, "reserve_coef": contraction,
    }


def _predict_stage(state, known, stage):
    baseline, previous = known[0], known[-1]
    common, scale = state["stage_change"], state["baseline_sd"]
    scheduled = baseline + common[stage]
    lag = (previous - baseline - common[stage - 1]) / scale
    lag_correction = (lag @ state["prior_coef"]) * scale
    bounded = baseline + np.expm1(-stage * state["curve_k"]) * state["amplitude"]
    reserve = _extra_deficit(lag, state["curve_k"], stage)
    reserve_correction = reserve / state["reserve_sd"] * state["reserve_coef"] * scale
    return {
        "rested": baseline, "scheduled": scheduled, "scheduled_prior": scheduled + lag_correction,
        "bounded_schedule": bounded, "bounded_prior": bounded + lag_correction,
        "bounded_capacity": scheduled + lag_correction - reserve_correction,
    }


def forecast(observations):
    observations = np.asarray(observations, dtype=float)
    if (observations.ndim != 3 or observations.shape[1:] != (len(STAGES), len(OUTCOMES))
        or len(observations) < 4 or not np.isfinite(observations).all()):
        raise ValueError("Forecasting needs complete finite athlete × stage × outcome records")
    predictions = {name: np.empty_like(observations[:, 1:]) for name in MODELS}
    fits = []
    for i, athlete in enumerate(observations):
        state = _fit_others(observations[np.arange(len(observations)) != i])
        fits.append({key: value.tolist() for key, value in state.items()})
        for j in range(1, len(STAGES)):
            for model, prediction in _predict_stage(state, athlete[:j], j).items():
                predictions[model][i, j-1] = prediction
    return predictions, fits


def _errors(residual):
    return {
        "mae": np.mean(np.abs(residual), axis=1),
        "mse": np.mean(np.square(residual), axis=1),
    }


def _estimate(athlete_losses, statistic):
    return np.sqrt(athlete_losses.mean(axis=-1)) if statistic == "rmse" else athlete_losses.mean(axis=-1)


def evaluate(cohort, subject_ids, values):
    estimates, folds = forecast(values)
    scale = np.asarray([fit["baseline_sd"] for fit in folds])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(values), size=(DRAWS, len(values)))
    tables = {name: [] for name in ("metrics", "paired_intervals", "stage_metrics", "athlete_error", "predictions")}
    for q, outcome in enumerate(OUTCOMES):
        observed = values[:, 1:, q]
        physical = {model: _errors(pred[:, :, q] - observed) for model, pred in estimates.items()}
        standardized = {model: _errors((pred[:, :, q] - observed) / scale[:, [q]])
                        for model, pred in estimates.items()}
        labels = {"cohort": cohort, "outcome": outcome}
        comparisons = (
            ("scheduled", "rested"), ("scheduled_prior", "scheduled"), ("bounded_schedule", "scheduled"),
            ("bounded_prior", "scheduled_prior"), ("bounded_capacity", "scheduled_prior"),
            ("bounded_capacity", "rested"),
        )
        for model, reference in comparisons:
            for name, source, statistic in (
                ("mae", physical, "mae"), ("rmse", physical, "rmse"), ("standardized_rmse", standardized, "rmse"),
            ):
                key = "mse" if statistic == "rmse" else "mae"
                a, b = source[model][key], source[reference][key]
                full, baseline = _estimate(a, statistic), _estimate(b, statistic)
                diff = _estimate(a[draws], statistic) - _estimate(b[draws], statistic)
                lower, upper = np.quantile(diff, [.025, .975])
                tables["paired_intervals"].append({
                    **labels, "model": model, "reference": reference, "metric": name, "athletes": len(values),
                    "delta": float(full - baseline), "ci_low": float(lower), "ci_high": float(upper),
                    "relative_improvement_pct": float(100 * (1 - full / baseline)) if baseline > 0 else None,
                    "athletes_lower_loss": int((a < b).sum()), "athletes_equal_loss": int((a == b).sum()),
                })
        for model, prediction in estimates.items():
            residual = prediction[:, :, q] - observed
            by_athlete = physical[model]
            tables["metrics"].append({
                **labels, "model": model, "athletes": len(values), "stages_per_athlete": len(STAGES) - 1,
                "mae": by_athlete["mae"].mean(), "rmse": _estimate(by_athlete["mse"], "rmse"),
                "standardized_rmse": _estimate(standardized[model]["mse"], "rmse"),
            })
            for j, stage in enumerate(STAGES[1:]):
                tables["stage_metrics"].append({
                    **labels, "model": model, "minute": stage, "athletes": len(values),
                    "mae": np.abs(residual[:, j]).mean(), "rmse": np.sqrt(np.square(residual[:, j]).mean()),
                })
            for i, athlete in enumerate(subject_ids):
                tables["athlete_error"].append({
                    **labels, "model": model, "source_id": athlete,
                    "mae": by_athlete["mae"][i], "rmse": np.sqrt(by_athlete["mse"][i]),
                })
                for j, stage in enumerate(STAGES[1:]):
                    tables["predictions"].append({
                        **labels, "model": model, "source_id": athlete, "minute": stage,
                        "observed": observed[i, j], "predicted": prediction[i, j, q], "training_baseline_sd": scale[i, q],
                    })
    return tables, {athlete: fit for athlete, fit in zip(subject_ids, folds, strict=True)}


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Expected the independent badminton repository")
    this_dir = HERE.relative_to(ROOT).as_posix()
    required = {f"{this_dir}/{name}" for name in ("PROTOCOL.md", "evaluate_lab.py", "test_evaluate_lab.py")}
    tracked = set(git("ls-files", "--", this_dir).splitlines())
    if not required.issubset(tracked) or git("status", "--porcelain", "--untracked-files=all", "--", this_dir):
        raise ValueError("Commit the laboratory protocol, evaluator and tests before scoring")
    return git("rev-parse", "HEAD"), [file_record(ROOT / name, ROOT) for name in sorted(required)]


def manifest(head, sources, folder, stage, output):
    target = output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else output.as_posix()
    return {
        "schema_version": 1, "status": "completed", "run_id": output.name, "code_commit": head,
        "source": sources, "seed": SEED, "bootstrap_draws": DRAWS, "bootstrap_cluster": "athlete",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "openpyxl")},
        },
        "config": file_record(HERE / "PROTOCOL.md", ROOT),
        "inputs": [
            {**file_record(folder / name, folder), "doi": f"{PAPER}.{name[:4]}", "path_base": "--input-dir"}
            for name in ("s001.xlsx", "s002.xlsx")
        ],
        "outputs": [file_record(path, stage) for path in sorted(stage.iterdir())],
        "command": f'python "{Path(__file__).relative_to(ROOT).as_posix()}" --input-dir "$LabInput" --output "{target}"',
        "split": "Leave one athlete out at a time in the original S2 file. 25 complete athletes with a 24-ID "
                 "single-unmatched-ID sensitivity. Only earlier assessments for the held athlete.",
        "metrics": "metrics.csv; paired_intervals.csv; stage_metrics.csv; athlete_error.csv",
        "estimand": "Next scheduled smash quality forecast in a held athlete under one mixed-fatigue protocol",
        "limitations": [
            "Unverified labels prevent individual linkage to the fatigue-marker file.",
            "Scheduled exercise and mental tasks were simultaneous with a fixed order. The observed trajectory "
            "may reflect physical exertion, mental fatigue, repeated testing and differences in technique.",
            "Prediction is restricted to the published laboratory protocol. The data do not identify "
            "physiology by itself or real match probabilities.",
        ],
    }


def run(folder, output):
    if output.exists():
        raise FileExistsError(f"Use a new laboratory run directory: {output}")
    head, sources = source_version()
    audit, subjects = source_audit(folder)
    tables, folds = {}, {}
    for cohort, keys in (("s2_all25", sorted(subjects)), ("s2_ids1_to24", sorted(set(subjects) - {25}))):
        observed = np.array([[subjects[athlete][stage] for stage in STAGES] for athlete in keys], dtype=float)
        result, fits = evaluate(cohort, keys, observed)
        folds[cohort] = fits
        for name, rows in result.items():
            tables.setdefault(name, []).extend(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".laboratory-reserve-", dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        for name, rows in tables.items():
            with (stage / f"{name}.csv").open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for name, records in (("source_audit", audit), ("fold_fits", folds)):
            (stage / f"{name}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        run_info = manifest(head, sources, folder, stage, output)
        (stage / "RUN.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"Forecasts for the 25- and 24-athlete laboratory cohorts saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit-only", action="store_true")
    action.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.audit_only:
        audit, _ = source_audit(args.input_dir.resolve())
        print(json.dumps(audit, indent=2))
    else:
        run(args.input_dir.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
