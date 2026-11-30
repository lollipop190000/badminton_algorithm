"""Plot paired changes in log loss from the model with no workload features."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {
    "context_3": "Tactical context, 3 outcomes",
    "movement_6": "Recent movement",
    "cumulative_6": "Cumulative energy proxy",
    "power_6": "Recent energy rate",
    "recovery_6": "Within-rally recovery",
    "nonlinear_6": "Nonlinear intensity",
    "intense_6": "Time at high intensity",
    "pressure_6": "Workload under pressure",
    "carry_6": "Between-rally recovery",
    "dual_6": "Two recovery time scales",
}


def plot(run, output):
    comparisons = pd.read_csv(run / "paired_intervals.csv")
    comparisons = comparisons.loc[comparisons.reference.eq("context_6") & comparisons.model.isin(LABELS)]
    scopes = [("nested_dev", "Nested CV · 76 matches"), ("published_test", "Previous test · 15 matches"),
              ("out_of_scope_matches", "Group stage · 3 matches")]
    order = comparisons.loc[comparisons.scope.eq("nested_dev")].sort_values("delta").model
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), sharey=True)
    for ax, (scope, title) in zip(axes, scopes):
        rows = comparisons.loc[comparisons.scope.eq(scope)].set_index("model").loc[order]
        point = rows.delta.to_numpy() * 1000
        bounds = rows[["ci_low", "ci_high"]].to_numpy() * 1000
        ax.hlines(y, bounds[:, 0], bounds[:, 1], color="#286678", linewidth=1.5)
        ax.scatter(point, y, color="#153746", s=28, zorder=3)
        ax.axvline(0, color="#696969", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=11, pad=12)
        ax.grid(axis="x", color="#e7ebee")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlabel("Change in log loss (× 1,000)")
    axes[0].set_yticks(y, [LABELS[model] for model in order])
    axes[0].invert_yaxis()
    fig.suptitle("Do recent workload and recovery improve shot-outcome prediction?", fontsize=15)
    fig.text(.5, .018, "Reference: tactical context with six training outcomes and no workload features. "
             "Bars: paired match-bootstrap 95% intervals. Negative values favor the candidate.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .95))
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)
