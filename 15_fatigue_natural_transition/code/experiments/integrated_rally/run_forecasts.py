"""Fit the registered train-only system and generate forecasts without reading held results."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fit_rally import fit_all
import legacy_kernel
from mechanisms import CANDIDATES, NATURAL, PAIRED
from rally_data import BUDGETS, LEDGER, PROVENANCE, ROOT, SHOT_NAMES, load_contacts, openings
from rally_engine import DEFAULT_REPLICAS, DEFAULT_SEED, budgets_from_table, simulate_many
from transition_kernel import fit_kernel

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "movement_end"))
import evaluate as shared  # noqa: E402

TOPIC = SOURCE.parents[2]
F0 = TOPIC / "results/runs/20261201-natural-v3/natural_kernel.npz"
CALIBRATION = TOPIC / "results/runs/20261201-natural-v3/predictions.parquet"
WINDOWS = (25, 50, 90)
CAUSAL_HARD = tuple(f"hard_{m}_P{r}" for m in ("M0", "M3") for r in WINDOWS)
ARCHIVED_HARD = tuple(f"archived_{key}" for key in CAUSAL_HARD)
ARCHIVED_C = ("archived_C_hard_M0_P50", "archived_C_hard_M3_P50")
ALL_ARMS = (NATURAL, *CANDIDATES, *PAIRED.values(), *CAUSAL_HARD, *ARCHIVED_HARD, *ARCHIVED_C)


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Run from the isolated research repository")
    scope = shared.text_path(SOURCE)
    fixed = [
        SOURCE.parent / "contact_offset/evaluate_offset.py",
        SOURCE.parent / "contact_offset/historical_anchor.py",
        SOURCE.parent / "movement_end/evaluate.py",
        TOPIC / "code/src/natural_transition.py",
        legacy_kernel.ENVIRONMENT,
    ]
    dependencies = [shared.text_path(path) for path in fixed]
    files = git("ls-files", "--", scope, *dependencies).splitlines()
    required = {f"{scope}/{name}" for name in (
        "PROTOCOL.md", "mechanisms.py", "rally_engine.py", "run_forecasts.py", "fit_rally.py",
        "transition_kernel.py", "rally_data.py", "serve_forecast.py", "legacy_kernel.py",
    )} | set(dependencies)
    if not required.issubset(files) or git("status", "--porcelain", "--untracked-files=all", "--", scope, *dependencies):
        raise ValueError("Commit the registered simulator and protocol before producing outcome forecasts")
    return git("rev-parse", "HEAD"), [shared.file_record(ROOT / path) for path in files]


def inputs():
    records = (*PROVENANCE, *legacy_kernel.INPUTS, F0, CALIBRATION,
               LEDGER / "ledger_totals.parquet")
    return [shared.file_record(path) for path in dict.fromkeys(records)]


def kernel_for(train):
    kernel = fit_kernel(train)
    with np.load(F0, allow_pickle=False) as natural:
        event = natural["event"]
        if tuple(natural["shots"].tolist()) != SHOT_NAMES or event.shape != (4096, 8, 3):
            raise ValueError("Unexpected original F0 state/action support")
    np.testing.assert_allclose(event.sum(axis=-1), 1., rtol=0., atol=1e-12)
    kernel.event = event
    return kernel


def freeze_fit(out, percentile):
    if out.exists():
        raise FileExistsError(f"Choose a new train fit output: {out}")
    version_id, code = source_version()
    source = inputs()
    train = load_contacts("train", with_targets=True)
    if train.match_id.nunique() != 62 or not train.split.eq("train").all():
        raise ValueError("Only the official 62 training matches may set model parameters")
    origin = openings("train", percentile=percentile)
    with threadpool_limits(limits=1):
        kernel = kernel_for(train)
        estimates = fit_all(train, origin, kernel)
    meta = {
        "schema_version": 1, "code_commit": version_id, "sources": code, "inputs": source,
        "phase": "train_only", "percentile_opening_audit": percentile,
        "cohort_train": int(train.match_id.nunique()), "train_origins": len(origin),
        "event_order": ["L0", "W1", "C2"], "shot_names": list(SHOT_NAMES), "registered_arms": list(ALL_ARMS),
        "parameters": estimates, "bank_coverage": kernel.coverage,
        "engine": "Common counter-based random numbers; no holdout labels read.",
        "environment": {"python": platform.python_version(), "packages": {
            name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")}},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rally-fit-", dir=out.parent) as tmp:
        local = Path(tmp) / out.name
        shared.write_json(local, meta)
        local.rename(out)
    print(json.dumps({"stage": "fit", "train_strokes": estimates["fit_strokes"], "arm_count": len(ALL_ARMS),
                      "sha256": shared.file_digest(out), "no_holdout_labels_read": True}))


def generate(fit_file, out, split, replicas, batch_size):
    sidecar = out.with_suffix(".json")
    traces = out.with_name(f"{split}_trace.parquet")
    bank_path = out.parent / "bank.parquet"
    if out.exists() or sidecar.exists() or traces.exists() or (split == "bank" and bank_path.exists()):
        raise FileExistsError(f"Choose a new forecast output path: {out}")
    version_id, code = source_version()
    state = json.loads(fit_file.read_text(encoding="utf-8"))
    if state["sources"] != code or state["inputs"] != inputs() or state["registered_arms"] != list(ALL_ARMS):
        raise ValueError("The registered code or input sources changed after freezing the fitted parameters")
    train = load_contacts("train", with_targets=True)
    kernel = kernel_for(train)
    percentile = state["percentile_opening_audit"]
    if split == "bank":
        from serve_forecast import choose_training_bank

        registered = choose_training_bank(openings("train", percentile=percentile))
        origin = registered.copy()
    else:
        origin = openings(split, percentile=percentile)
    budgets = budgets_from_table(pd.read_csv(BUDGETS))
    trace = []
    with threadpool_limits(limits=1):
        predictions = simulate_many(origin, kernel, ALL_ARMS, fitted=state["parameters"], budgets=budgets,
                                    replicas=replicas, seed=DEFAULT_SEED, batch_size=batch_size, trace=trace)
    evidence = {
        "schema_version": 1, "code_commit": version_id, "fit_sha256": shared.file_digest(fit_file),
        "kind": split, "origins": len(origin), "forecasts": len(predictions),
        "seed": DEFAULT_SEED, "replicas": replicas, "registered_arms": list(ALL_ARMS),
        "source": "Recorded prior-three pre-action states or the train-only serve entry bank.",
        "holdout_labels_read": False, "zones": "Conditional on a natural first-hit continuation.",
        "distances": "Expected role movement among continuations; archived table hard arms have no movement trace.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rally-forecast-", dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        predictions.to_parquet(stage, index=False, compression="zstd")
        evidence["file"] = shared.file_record(stage, stage.parent)
        stage_trace = Path(tmp) / traces.name
        pd.DataFrame(trace).to_parquet(stage_trace, index=False, compression="zstd")
        evidence["trace"] = shared.file_record(stage_trace, stage_trace.parent)
        if split == "bank":
            stage_bank = Path(tmp) / bank_path.name
            registered.to_parquet(stage_bank, index=False, compression="zstd")
            evidence["bank"] = shared.file_record(stage_bank, stage_bank.parent)
        meta_file = Path(tmp) / sidecar.name
        shared.write_json(meta_file, evidence)
        stage.rename(out)
        stage_trace.rename(traces)
        if split == "bank":
            stage_bank.rename(bank_path)
        meta_file.rename(sidecar)
    print(json.dumps(evidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    trainer = commands.add_parser("fit")
    trainer.add_argument("--percentile", type=int, choices=WINDOWS, default=50)
    predictor = commands.add_parser("predict")
    predictor.add_argument("--fit", type=Path, required=True)
    predictor.add_argument("--split", choices=("validation", "test", "bank"), required=True)
    predictor.add_argument("--replicas", default=DEFAULT_REPLICAS, type=int)
    predictor.add_argument("--batch-size", default=32, type=int)
    for command in (trainer, predictor):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "fit":
        freeze_fit(args.output.resolve(), args.percentile)
    else:
        generate(args.fit.resolve(), args.output.resolve(), args.split, args.replicas, args.batch_size)


if __name__ == "__main__":
    main()
