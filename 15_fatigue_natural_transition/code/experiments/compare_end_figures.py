"""Plot paired contact-level forecasts with match or player-pair uncertainty."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve()
TOPIC = HERE.parents[2]
ROOT = TOPIC.parent
RUNS = TOPIC / "results/runs"
SEED = 20261202
DRAWS = 20000
POSITIVE = "#245D79"
NEGATIVE = "#AA5536"
MUTED = "#63717A"
EVENTS = {"L0": 0, "W1": 1, "C2": 2}

# One selection per round. Historical Shuttle and independent BFMD use different benchmarks.
# Each panel states its benchmark, to preserve the meaning of a percent reduction.
ROUNDS = [
    ("1", "Shuttle · earlier test", "movement-end-comparison", "confirmation/predictions.parquet",
     "shuttle_reused_test", "match_id", "F0", "cadence"),
    ("1", "BFMD · external", "movement-end-comparison", "confirmation/predictions.parquet",
     "bfmd_external", "match_id", "B", "cadence"),
    ("2", "Shuttle · selection", "portable-end-comparison", "development_predictions.parquet",
     "validation", "match_id", "Bp", "depth_reversal"),
    ("3", "Fine · selection", "contact-zone-comparison", "development_predictions.parquet",
     "validation", "group_id", "C9_ridge", "bilateral_dose"),
    ("4", "Fine · selection", "contact-offset-comparison", "development_predictions.parquet",
     "validation", "group_id", "C9_ridge", "two_window_preparation"),
]


def record(path, relative_to=ROOT):
    return {"path": path.relative_to(relative_to).as_posix(), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def paired_summary(source, cohort, group, reference, candidate):
    cols = [f"{model}_{event}" for model in (reference, candidate) for event in ("L", "W", "C")]
    frame = pd.read_parquet(source, columns=["cohort", group, "event", *cols])
    frame = frame.loc[frame.cohort.eq(cohort)].reset_index(drop=True)
    if frame.empty or frame[group].isna().any() or not frame.event.isin(EVENTS).all():
        raise ValueError(f"Invalid cohort or labels in {source} ({cohort})")
    truth = frame.event.map(EVENTS).to_numpy(dtype=int)
    losses = pd.DataFrame({"group": frame[group], "strokes": 1})
    for ix, name in enumerate(("baseline", "candidate")):
        prob = frame[cols[3*ix:3*ix+3]].to_numpy(dtype=float)
        if (not np.isfinite(prob).all() or np.any(prob <= 0) or np.any(prob > 1)
                or not np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-8)):
            raise ValueError(f"Invalid probabilities for {(reference, candidate)[ix]} in {source}")
        losses[name] = -np.log(prob[np.arange(len(frame)), truth])
    groups = losses.groupby("group", sort=True).sum()
    n, base, chosen = (groups[key].to_numpy() for key in ("strokes", "baseline", "candidate"))
    gain = 100 * (base - chosen) / base
    draw = np.random.default_rng(SEED).integers(0, len(groups), (DRAWS, len(groups)))
    boot = 100 * (base - chosen)[draw].sum(axis=1) / base[draw].sum(axis=1)
    lo, hi = np.quantile(boot, [.025, .975])
    summary = {"reference": reference, "candidate": candidate, "n_strokes": int(n.sum()),
               "n_groups": len(n), "favorable": int(np.count_nonzero(base > chosen)),
               "baseline_nll": base.sum() / n.sum(), "candidate_nll": chosen.sum() / n.sum(),
               "gain_pct": 100 * (base - chosen).sum() / base.sum(), "lower_pct": lo, "upper_pct": hi}
    details = pd.DataFrame({"group": groups.index, "strokes": n, "baseline_nll": base / n,
                            "candidate_nll": chosen / n, "gain_pct": gain})
    return summary, details


def style_axis(ax):
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color("#B0BCC0")
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", labelsize=9, color="#B0BCC0")
    ax.grid(axis="x", color="#E4EBED", linewidth=.6)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#818C94", linewidth=1.1)


def save_formats(fig, directory, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=320, facecolor="white",
                    metadata={"CreationDate": None} if suffix == "pdf" else {})
    plt.close(fig)


def draw_rounds(table, output):
    fig = plt.figure(figsize=(10.8, 2.05 + .56 * len(table)))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, .70], left=.235, right=.985, bottom=.22,
                            top=.84, wspace=.07)
    ax, data = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    fig.text(.035, .935, "How much did each selected model improve prediction?",
             fontsize=15, weight="bold", color="#20343F")
    labels = []
    for i, row in enumerate(table.itertuples()):
        color = POSITIVE if row.gain_pct >= 0 else NEGATIVE
        ax.hlines(i, row.lower_pct, row.upper_pct, colors=color, lw=1.5)
        ax.scatter([row.lower_pct, row.upper_pct], [i, i], marker="|", color=color)
        ax.scatter(row.gain_pct, i, color=color, s=34, zorder=3)
        labels.append(f"R{row.round}  {row.label}")
        data.text(.02, i, f"{row.gain_pct:+.2f}%", va="center", color=color, fontweight="bold")
        data.text(.31, i, f"{row.baseline_nll:.4f} → {row.candidate_nll:.4f}", va="center")
        data.text(.98, i, f"{row.favorable}/{row.n_groups}", va="center", ha="right")
    style_axis(ax)
    ax.set_yticks(range(len(table)), labels, fontsize=10)
    ax.set_xlabel("Relative reduction in per-stroke log loss (%)", fontsize=10)
    for panel in (ax, data):
        panel.set_ylim(len(table) - .5, -.5)
    data.set_xlim(0, 1)
    data.axis("off")
    for pos, heading, align in ((.02, "Gain", "left"), (.31, "Baseline → model", "left"),
                                (.98, "Improved", "right")):
        data.text(pos, 1.02, heading, transform=data.transAxes, ha=align,
                  va="bottom", fontsize=9, color=MUTED)
    fig.text(.035, .055, "Right of zero = lower loss. Bars show paired 95% cluster-bootstrap intervals. "
             "Counts refer to matches (Shuttle, BFMD) or player pairs (Fine).", fontsize=9, color=MUTED)
    save_formats(fig, output, "round_comparison")


def draw_groups(row, groups, output):
    groups = groups.sort_values("gain_pct")
    fig, ax = plt.subplots(figsize=(8.1, 2.8 + .19 * len(groups)))
    fig.subplots_adjust(left=.115, right=.97, bottom=.16, top=.81)
    fig.text(.055, .94, f"{row['label']}   |   {row['reference']} → {row['candidate']}",
             fontsize=14, weight="bold", color="#20343F")
    fig.text(.055, .875, f"Loss {row['baseline_nll']:.4f} → {row['candidate_nll']:.4f}     "
             f"Change {row['gain_pct']:+.2f}%     "
             f"{row['favorable']}/{row['n_groups']} groups improved     {row['n_strokes']:,} strokes",
             fontsize=11)
    style_axis(ax)
    for i, val in enumerate(groups.gain_pct):
        color = POSITIVE if val >= 0 else NEGATIVE
        ax.hlines(i, min(val, 0), max(val, 0), color=color, linewidth=1.3)
        ax.scatter(val, i, color=color, s=22)
    ax.set_yticks([])
    ax.set_ylabel("One row per group")
    ax.set_xlabel("Relative reduction in log loss (%)")
    ax.axvline(row["gain_pct"], linestyle="--", color=POSITIVE, linewidth=1)
    fig.text(.055, .045, "Dashed line = gain pooled over strokes. Group names and stroke counts are in groups.csv.",
             fontsize=9, color=MUTED)
    save_formats(fig, output, "group_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release", type=Path, help="JSON array with additional frozen round/label/run/file/cohort/group/baseline/model rows")
    parser.add_argument("--detail", type=int, default=1, help="Zero-based index of row for the per-group plot")
    args = parser.parse_args()
    specs = list(ROUNDS)
    if args.release:
        specs.extend(json.loads(args.release.read_text(encoding="utf-8")))
    if not 0 <= args.detail < len(specs):
        raise ValueError("Per-group panel does not identify a comparison")
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(RUNS):
        raise ValueError("Choose a new run folder within the topic's results/runs directory")
    summary, all_groups, inputs = [], [], {}
    for number, label, experiment, filename, cohort, group, base, selected in specs:
        source = RUNS / f"20261202-{experiment}" / filename
        result, details = paired_summary(source, cohort, group, base, selected)
        provenance = {"round": number, "label": label, "cohort": cohort, "group_unit": group,
                      "source": source.relative_to(ROOT).as_posix()}
        summary.append({**provenance, **result})
        all_groups.append(details.assign(**provenance))
        inputs[source] = record(source)
    table = pd.DataFrame(summary)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tracked = [HERE] + ([args.release.resolve()] if args.release else [])
    for src in tracked:
        if (subprocess.check_output(["git", "status", "--porcelain", "--", src.relative_to(ROOT)],
                                    cwd=ROOT, text=True).strip()
                or subprocess.call(["git", "ls-files", "--error-unmatch", "--", src.relative_to(ROOT)],
                                   cwd=ROOT, stdout=subprocess.DEVNULL)):
            raise ValueError(f"Commit the plotting source and configuration before rendering: {src.name}")
    command = f"python {HERE.relative_to(ROOT).as_posix()} --output {out.relative_to(ROOT).as_posix()} --detail {args.detail}"
    if args.release:
        command += f" --release {args.release.resolve().relative_to(ROOT).as_posix()}"
    with TemporaryDirectory(dir=RUNS) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        table.to_csv(stage / "comparison.csv", index=False)
        pd.concat(all_groups, ignore_index=True).to_csv(stage / "groups.csv", index=False)
        draw_rounds(table, stage)
        draw_groups(summary[args.detail], all_groups[args.detail], stage)
        run = {"schema_version": 1, "run_id": out.name, "code_commit": commit, "status": "completed",
               "command": command, "seed": SEED, "split": "Stored out-of-training forecasts; cohort and group unit in comparison.csv.",
               "config": record(tracked[-1]), "source": [record(HERE)], "inputs": list(inputs.values()),
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
               "metrics": {"table": "comparison.csv", "groups": "groups.csv", "paired_draws": DRAWS},
               "limitations": ["95% intervals describe each comparison. Formal selection gates are in each experiment's run.",
                               "Different cohorts and reference models are not interchangeable. A reduction in log loss is not a change in match win rate."],
               "outputs": [record(f, stage) for f in sorted(stage.iterdir())]}
        (stage / "RUN.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    print(table[["round", "label", "reference", "candidate", "gain_pct", "favorable", "n_groups"]].to_string(index=False))


if __name__ == "__main__":
    main()
