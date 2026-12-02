"""Render budget replay and same-information fatigue contrasts from saved contact probabilities."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_end_figures import (DRAWS, MUTED, NEGATIVE, POSITIVE, ROOT, RUNS, SEED,
                                 paired_summary, record, save_formats, style_axis)


def figure(budgets, history, out):
    height = 4.5 + .23 * max(0, len(history) - 3)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, height), gridspec_kw={"width_ratios": [1, 1.16]})
    fig.subplots_adjust(left=.09, right=.965, top=.75, bottom=.24, wspace=.57)
    fig.text(.045, .924, "What does the fatigue budget explain?", fontsize=17, weight="bold", color="#20343F")
    left.set_title("A   Recorded rallies cut short", loc="left", fontsize=12, pad=13)
    x = np.arange(3)
    for i, (model, color) in enumerate((("M0_v2", POSITIVE), ("M3_v2", "#A65D35"))):
        row = budgets.loc[budgets.model.eq(model)].sort_values("percentile")
        if row.percentile.tolist() != [25, 50, 90]:
            raise ValueError("Three published budget levels required per cost model")
        pos = x + (i - .5) * .27
        val = row.early_pct.to_numpy()
        left.bar(pos, val, width=.25, color=color, label=model[:2], alpha=.88)
        left.errorbar(pos, val, yerr=np.vstack((val-row.early_low_pct, row.early_high_pct-val)),
                      fmt="none", color="#31434C", lw=1, capsize=2)
        for point, center in zip(pos, val, strict=True):
            left.text(point, center + 6.3, f"{center:.0f}%", ha="center", color=color, fontsize=9)
    left.set(xticks=x, xticklabels=["25th", "50th", "90th"], ylim=(0, 100),
             xlabel="Training percentile used for the budget", ylabel="Observed rallies cut short (%)")
    left.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    left.grid(axis="y", color="#E4EBED", linewidth=.6)
    left.set_axisbelow(True)
    right.set_title("B   Predictive gain from work history", loc="left", fontsize=12, pad=13)
    for pos, row in enumerate(history.itertuples()):
        color = POSITIVE if row.gain_pct >= 0 else NEGATIVE
        right.hlines(pos, row.lower_pct, row.upper_pct, color=color, lw=1.5, zorder=3)
        right.plot([row.lower_pct, row.upper_pct], [pos, pos], "|", color=color, markersize=7)
        right.scatter(row.gain_pct, pos, color=color, zorder=4, s=35)
        right.text(1.025, pos, f"{row.gain_pct:+.3f}%", va="center", color=color, ha="right",
                   transform=right.get_yaxis_transform(), fontsize=9,
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    style_axis(right)
    right.axvline(2, color="#9A7345", linewidth=1.1, ls="--")
    right.set(yticks=np.arange(len(history)), yticklabels=history.label, ylim=(len(history)-.5,-.5),
              xlabel="Relative reduction in per-stroke log loss (%)")
    right.set_xlim(min(-.28, history.lower_pct.min()-.12), max(2.4,history.upper_pct.max()+.35))
    right.tick_params(axis="y", labelsize=8)
    fig.text(.045, .087, "A   Natural endings take precedence. B   Each pair uses the same strokes and current context. "
             "The dashed line marks the 2% target.", fontsize=9, color=MUTED)
    fig.text(.045, .037, "Intervals resample whole matches. The replay uses observed paths. Physiological fatigue was not measured in these matches.",
             fontsize=9, color=MUTED)
    save_formats(fig, out, "fatigue_budget_and_prediction")


def main(release, output):
    release, output = release.resolve(), output.resolve()
    if output.exists() or not output.is_relative_to(RUNS):
        raise ValueError("A new results/runs directory is required")
    script = Path(__file__).resolve()
    source = [script, script.with_name("compare_end_figures.py"), release]
    for s in source:
        if (subprocess.check_output(["git", "status", "--porcelain", "--", s.relative_to(ROOT)], cwd=ROOT).strip()
                or subprocess.call(["git", "ls-files", "--error-unmatch", "--", s.relative_to(ROOT)], cwd=ROOT,
                                   stdout=subprocess.DEVNULL)):
            raise ValueError("Commit the script and figure definitions before publication")
    budget_input = RUNS / "20261202-fixed-budget-replay/summary.csv"
    budgets = pd.read_csv(budget_input).query("cohort == 'common_p25_entry'")
    inputs, results = {budget_input: record(budget_input)}, []
    for spec in json.loads(release.read_text(encoding="utf-8")):
        path = RUNS / spec["predictions"]
        metrics, _ = paired_summary(path, spec["cohort"], "match_id", spec["reference"], spec["full"])
        results.append({**spec, **metrics})
        inputs[path] = record(path)
    table = pd.DataFrame(results)
    with TemporaryDirectory(dir=RUNS) as stage_dir:
        stage = Path(stage_dir) / output.name
        stage.mkdir()
        budgets.to_csv(stage / "budget_panel.csv", index=False)
        table.to_csv(stage / "history_panel.csv", index=False)
        figure(budgets, table, stage)
        cmd = f"python {script.relative_to(ROOT).as_posix()} --release {release.relative_to(ROOT).as_posix()} --output {output.relative_to(ROOT).as_posix()}"
        run = {"schema_version": 1, "run_id": output.name, "status": "completed", "seed": SEED,
               "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "command": cmd, "config": record(release), "source": [record(f) for f in source[:-1]],
               "inputs": list(inputs.values()),
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
               "metrics": {"budget": "budget_panel.csv", "history": "history_panel.csv", "paired_draws": DRAWS},
               "split": "Same recorded histories within each printed cohort; comparison arms use identical strokes.",
               "outputs": [record(f, stage) for f in sorted(stage.iterdir())],
               "limitations": ["Descriptive 95% intervals; consult the registered run for adoption tests.",
                               "Early stopping in a replay is distinct from predictive improvement attributable to workload."]}
        (stage / "RUN.json").write_text(json.dumps(run, indent=2)+"\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    main(args.release, args.output)
