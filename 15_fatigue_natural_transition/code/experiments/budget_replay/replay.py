"""Replay published training budgets against complete observed Shuttle rallies."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "movement_end"))
from evaluate import TOPIC, ROOT, SEED, file_record, write_json

SOURCE = Path(__file__).resolve().parent
ORIGINAL = ROOT / "14_stamina_policy_integration"
ARCHIVE = ORIGINAL / "results/runs/20261125-opening-cost-ledger-codex"
DEFAULT = TOPIC / "results/runs/20261202-fixed-budget-replay"
IDS = ["match_id", "set_id", "rally_id"]
PLAYERS = ("A", "B")
LEVELS = (25, 50, 90)


def aligned_rallies(events):
    e = events.sort_values([*IDS, "stroke_no"]).copy()
    group = e.groupby(IDS, sort=False)
    if (e.duplicated([*IDS, "stroke_no"]).any() or not group.stroke_no.first().eq(4).all()
            or not group.terminal.last().eq(1).all() or not group.terminal.sum().eq(1).all()
            or not e["actual_rally_winner"].isin(PLAYERS).all() or not group.actual_rally_winner.nunique().eq(1).all()
            or not group.stroke_no.diff().dropna().eq(1).all()):
        raise ValueError("Replay needs one complete, ordered suffix and a named winning side per rally")
    for p in PLAYERS:
        spent, cost = e[f"state_D_{p}"], e[f"state_cost_{p}"]
        if (not np.isfinite(spent).all() or not np.isfinite(cost).all() or cost.lt(0).any()
                or not np.allclose(group[f"state_D_{p}"].first(), group[f"opening_{p}"].first())):
            raise ValueError("Invalid start budget or transition charge")
        next_spent = group[f"state_D_{p}"].shift(-1)
        ongoing = e.terminal.eq(0)
        if not np.allclose((spent + cost)[ongoing], next_spent[ongoing], atol=1e-7, rtol=1e-8):
            raise ValueError("Published costs do not reconcile with the next contact")
    return e


def replay(events, budget):
    frame = events.copy()
    for p in PLAYERS:
        frame[f"empty_{p}"] = frame[f"state_D_{p}"] + frame[f"state_cost_{p}"] >= budget
    empty = frame.empty_A | frame.empty_B
    starts = frame.groupby(IDS, sort=False).agg(
        opening_A=("opening_A", "first"), opening_B=("opening_B", "first"),
        natural_last=("stroke_no", "last"), actual_winner=("actual_rally_winner", "first"))
    starts["eligible"] = starts[["opening_A", "opening_B"]].max(axis=1).lt(budget)
    # A natural outcome is resolved first. The first continuing charge to exhaust a side ends a replay.
    hits = frame.loc[empty & frame.terminal.eq(0)].drop_duplicates(IDS).set_index(IDS)
    starts = starts.join(hits[["stroke_no", "empty_A", "empty_B"]].rename(columns={"stroke_no": "first_cut_hit"}))
    starts["early_stop"] = starts.eligible & starts.first_cut_hit.notna()
    cutoff = starts.early_stop
    starts["first_cut_hit"] = starts.first_cut_hit.where(cutoff)
    starts["missing_later_contacts"] = (starts.natural_last - starts.first_cut_hit).where(cutoff)
    stops = starts.loc[cutoff]
    side = np.select([stops.empty_A.eq(True) & stops.empty_B.eq(True), stops.empty_A.eq(True)], ["both", "A"], default="B")
    starts["exhausted_side"] = pd.Series(side, index=stops.index, dtype="string").reindex(starts.index)
    starts["single_side"] = starts.exhausted_side.isin(PLAYERS)
    starts["exhausted_side_won"] = starts.single_side & starts.actual_winner.eq(starts.exhausted_side)
    starts["natural_at_charge_boundary"] = starts.eligible & ~cutoff & starts.index.isin(
        frame.loc[empty & frame.terminal.eq(1)].set_index(IDS).index)
    return starts.drop(columns=["empty_A", "empty_B"]).reset_index()


def summarize(rows):
    by_match = rows.groupby("match_id")[["early_stop", "eligible"]].sum()
    cut, n = by_match.early_stop.to_numpy(dtype=int), by_match.eligible.to_numpy(dtype=int)
    idx = np.random.default_rng(SEED).integers(0, len(by_match), (20000, len(by_match)))
    rate = cut[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.quantile(rate, [.025, .975])
    stopped = rows.loc[rows.early_stop]
    return {"matches": len(by_match), "rallies": len(rows), "entry_excluded": int((~rows.eligible).sum()),
            "eligible": int(n.sum()), "early_stops": int(cut.sum()), "early_pct": 100*cut.sum()/n.sum(),
            "early_low_pct": 100*lo, "early_high_pct": 100*hi,
            "natural_at_charge_boundary": int(rows.natural_at_charge_boundary.sum()),
            "single_side": int(stopped.single_side.sum()), "both_sides": int(stopped.exhausted_side.eq("both").sum()),
            "exhausted_side_later_won": int(stopped.exhausted_side_won.sum()),
            "median_remaining_contacts_if_cut": float(stopped.missing_later_contacts.median()) if len(stopped) else None}


def main(out):
    if out.exists():
        raise FileExistsError(out)
    relative_source = SOURCE.relative_to(ROOT)
    if subprocess.check_output(["git", "status", "--porcelain", "--", relative_source], cwd=ROOT).strip():
        raise ValueError("Commit the definition and source before running the replay")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    event_file, budget_file = ARCHIVE / "ledger_events.parquet", ARCHIVE / "ledger_budget_table.csv"
    budgets = pd.read_csv(budget_file).query("definition == 'hybrid'").set_index(["model_id", "percentile"]).budget_J_per_kg
    historical = pd.read_parquet(event_file, filters=[("split", "==", "test")])
    if historical.match_id.nunique() != 15:
        raise ValueError("Unexpected historical test")
    tables, ledgers = [], []
    for model, subset in historical.groupby("model_id"):
        events = aligned_rallies(subset)
        for level in LEVELS:
            budget = budgets.loc[model, level]
            per_rally = replay(events, budget)
            labels = {"model": model, "percentile": level, "budget_J_per_kg": budget}
            ledgers.append(per_rally.assign(**labels))
            common = per_rally[["opening_A", "opening_B"]].max(axis=1).lt(budgets.loc[model, 25])
            for name, part in (("budget_specific", per_rally), ("common_p25_entry", per_rally.loc[common])):
                tables.append({**labels, "cohort": name, **summarize(part)})
    summary = pd.DataFrame(tables)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        summary.to_csv(stage / "summary.csv", index=False)
        pd.concat(ledgers, ignore_index=True).to_parquet(stage / "rallies.parquet", index=False)
        write_json(stage / "RUN.json", {
            "schema_version": 1, "run_id": out.name, "code_commit": head, "status": "completed", "seed": SEED,
            "command": f"python {(SOURCE / 'replay.py').relative_to(ROOT).as_posix()} --output {out.relative_to(ROOT).as_posix()}",
            "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
            "split": "Fifteen historical Shuttle test matches. Every complete recorded suffix eligible at its fourth contact.",
            "config": file_record(SOURCE / "PROTOCOL.md"), "inputs": [file_record(f) for f in (event_file, budget_file)],
            "metrics": "summary.csv", "outputs": [file_record(f, stage) for f in sorted(stage.iterdir())],
            "limitations": ["The realised action sequence is replayed. Its later continuation enters the ledger only for accounting.",
                            "Model-defined budgets and charges are not measured physiological capacity. The comparison is descriptive, not a forward forecast."],
        })
        stage.rename(out)
    print(summary.query("cohort == 'common_p25_entry'")[["model", "percentile", "eligible", "early_stops", "early_pct"]].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    main(cli.parse_args().output.resolve())
