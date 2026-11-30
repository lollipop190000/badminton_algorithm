"""Render the paper figures from the archived follow-up comparison tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"M0_v2": "#2C5B88", "M3_v2": "#B45A34"}


def save(figure, output, name):
    for extension in ("png", "pdf"):
        figure.savefig(output / f"{name}.{extension}", dpi=320, facecolor="white")
    plt.close(figure)


def natural_end(figure_data, output):
    rows = pd.read_csv(figure_data / "natural_end_summary.csv")
    rows = rows.query('evaluation == "test_Q_fourth" and stratum == "all" and slope == "C0"')
    assert len(rows) == 6
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), layout="constrained")
    x = np.arange(3)
    for index, (model, color) in enumerate(COLORS.items()):
        selected = rows.loc[rows.model.eq(model)].sort_values("percentile")
        assert selected.percentile.tolist() == [25, 50, 90]
        pos = x + (index - .5) * .20
        axes[0].bar(pos, 100 * selected.changed, width=.18, color=color, label=model[:2])
        y = selected.delta_win.to_numpy()
        error = 100 * np.vstack([y - selected.win_lo, selected.win_hi - y])
        axes[1].errorbar(pos, 100 * y, yerr=error, fmt="o", color=color, capsize=3)
    for ax in axes:
        ax.set_xticks(x, ["P25", "P50", "P90"])
        ax.set_xlabel("Equal budget for both players")
    axes[0].set_title("A   First-shot recommendations")
    axes[0].set_ylabel("Recommendations changed (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(frameon=False)
    axes[1].set_title("B   Value under natural scoring")
    axes[1].set_ylabel("Natural policy − exhaustion policy (pp)")
    axes[1].axhline(0, color="#9DA3AA", lw=.8)
    save(fig, output, "natural_end_budget")


def frontier(figure_data, output):
    rows = pd.read_csv(figure_data / "natural_end_frontier.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), layout="constrained", sharex=True)
    for ax, cohort, title in zip(axes, ["train_Q", "test_Q"], ["A   Training transitions", "B   Held-out transitions"]):
        for model, color in COLORS.items():
            data = rows.loc[(rows.model == model) & (rows.evaluation == cohort)].sort_values("weight")
            assert len(data) == 14
            ax.plot(data.own_cost, 100 * data.win, "o-", color=color, ms=2.4, lw=1, label=model[:2])
            selected = data.loc[data.weight.eq(.0002)]
            ax.scatter(selected.own_cost, 100 * selected.win, marker="D", color=color, s=28, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("Expected own cost (J/kg)")
        ax.set_ylabel("Model win probability (%)")
    axes[0].legend(frameon=False)
    save(fig, output, "natural_end_cost")


def conditional(figure_data, output):
    table = pd.read_csv(figure_data / "terminal_movement_comparison.csv").set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15), layout="constrained")
    models = ["B", "A", "shot_frequency", "fixed_q_intercept", "M0", "M3"]
    names = ["Recent movement", "Tactical context", "Shot frequency", "Fixed Q + intercept", "M0 load", "M3 load"]
    values = table.loc[models]
    y = np.arange(len(models))
    axes[0].scatter(values.log_loss, y, color="#2C5B88")
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Conditional win/loss log loss")
    axes[0].set_title("A   Held-out terminal shots")
    a = table.loc["A"]
    axes[1].errorbar(1000 * a.difference_B_minus_model, 0,
                     xerr=1000 * np.array([[a.difference_B_minus_model - a.ci_low],
                                          [a.ci_high - a.difference_B_minus_model]]),
                     fmt="o", color="#2C5B88", capsize=4)
    axes[1].set_yticks([0], ["B − A"])
    axes[1].axvline(0, color="#9DA3AA", lw=.8)
    axes[1].set_xlabel("Log loss difference (× 1,000)")
    axes[1].set_title("B   Added recent movement")
    save(fig, output, "conditional_movement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    natural_end(args.input, args.output)
    frontier(args.input, args.output)
    conditional(args.input, args.output)
