"""Generate the three follow-up result panels from verified runs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from followup import OUT, ROOT, digest

NAVY = "#123D53"
TEAL = "#087A72"
ORANGE = "#BC561C"


def intervals(ax, data, labels, center, low, high, scale, colors):
    for row, label, color in zip(data.to_dict("records"), labels, colors):
        mean = row[center] * scale
        ax.hlines(label, row[low] * scale, row[high] * scale, color=color, lw=2)
        ax.scatter(mean, label, color=color, s=22, zorder=3)
    ax.axvline(0, color="#64727C", lw=.9, ls="--")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#DFE5E9", lw=.55)


def plot(policy, transfer, target):
    target.mkdir(parents=True, exist_ok=False)
    comparison = pd.read_csv(policy / "policy_comparison.csv")
    costs = pd.read_csv(policy / "cost_frontier.csv")
    external = pd.read_csv(transfer / "intervals.csv")
    fig, (planning, cost, movement) = plt.subplots(3, 1, figsize=(9.0, 8.9), layout="constrained")
    fig.set_constrained_layout_pads(h_pad=.13)
    for ax in (planning, cost, movement):
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    data = [comparison.loc[(comparison.environment == env) & (comparison.population == population)]
            for env, population in [
                ("train_F0", "all_starts"),
                ("reused_test_reestimated", "all_starts"),
                ("reused_test_leave_one_match_out", "all_starts"),
                ("reused_test_leave_one_match_out", "observed_A_turn_disagrees_both_supported"),
            ]]
    intervals(planning, pd.concat(data), [
        "Training transition, full policy",
        "Reused test transition, full policy",
        "Leave-one-match-out, full policy",
        "Supported disagreements, next shot only",
    ], "mean", "ci_low", "ci_high", 100, [NAVY, NAVY, NAVY, TEAL])
    planning.set_title("A  |  Sequence-aware vs immediate scoring", loc="left", fontweight="bold")
    planning.set_xlabel("Difference in modeled rally win probability (percentage points)")

    held_out = costs.loc[costs.environment.eq("reused_test_reestimated")]
    for mode, color, marker in [("M0", NAVY, "o"), ("M3", TEAL, "s")]:
        frame = held_out.loc[held_out["mode"].eq(mode)].set_index("policy")
        names = ["bellman", "weight_5e-05", "weight_0.0001", "weight_0.0002",
                 "weight_0.0005", "weight_0.001"]
        trace = frame.loc[names]
        x = -trace.delta_own_cost_mean
        y = 100 * trace.delta_win_mean
        cost.plot(x, y, marker=marker, ms=4.5, color=color, label=mode)
        cost.scatter(x.iloc[3], y.iloc[3], marker=marker, s=130, facecolors="none",
                     edgecolors=color, linewidth=1.2)
        greedy = frame.loc["greedy"]
        cost.scatter(-greedy.delta_own_cost_mean, 100*greedy.delta_win_mean, marker="x",
                     color=color, s=52, label="Immediate scoring" if mode == "M0" else None)
    cost.axhline(0, color="#64727C", lw=.9, ls="--")
    cost.grid(color="#DFE5E9", linewidth=.55)
    cost.set_title("B  |  Cost–win trade-off with shot-only control", loc="left", fontweight="bold")
    cost.set_xlabel("Own estimated cost saved vs win-only Bellman (J/kg)")
    cost.set_ylabel("Win probability change (pp)")
    cost.legend(frameon=False, fontsize=9, title="Ring: weight 0.0002")

    rows = [external.loc[external.scope.eq("bfmd_external") & external.endpoint.eq(endpoint) &
                         external.model.eq(model)] for endpoint in ("all_strokes","smash_net") for model in ("B","D")]
    intervals(movement, pd.concat(rows), [
        "All strokes, B − A", "All strokes, D − B",
        "Smash net fault, B − A", "Smash net fault, D − B"
    ], "mean", "ci_low", "ci_high", 1000, [NAVY, TEAL, NAVY, TEAL])
    movement.set_title("C  |  Movement features in 2025 BFMD singles", loc="left", fontweight="bold")
    movement.set_xlabel("Log loss difference (×10⁻³)    ← lower is better")

    for fmt in ("png", "pdf"):
        fig.savefig(target / f"natural_policy_followup.{fmt}", dpi=220)
    plt.close(fig)
    sources = [policy / name for name in ("policy_comparison.csv", "cost_frontier.csv")]
    sources.extend([transfer / "intervals.csv", Path(__file__)])
    record = dict(inputs={str(path.relative_to(ROOT)): digest(path) for path in sources},
                  outputs={path.name: digest(path) for path in target.iterdir()})
    (target / "RUN.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy_run")
    parser.add_argument("transfer_run")
    parser.add_argument("figure_run")
    args = parser.parse_args()
    plot(Path(args.policy_run).resolve(), Path(args.transfer_run).resolve(), OUT / args.figure_run)
