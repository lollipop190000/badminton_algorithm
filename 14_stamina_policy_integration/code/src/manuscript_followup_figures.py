"""Plots for the natural-end and movement comparisons."""
import numpy as np

from src.manuscript_figure_style import BLUE, TEAL, grid, legend_below, panel, reference_line, subplots

COLORS = {"M0_v2": BLUE, "M3_v2": TEAL}


def natural_end(rows):
    rows = rows.query('evaluation == "test_Q_fourth" and stratum == "all" and slope == "C0"')
    assert len(rows) == 6
    fig, axes = subplots(height=3.2)
    x = np.arange(3)
    for index, (model, color) in enumerate(COLORS.items()):
        selected = rows.loc[rows.model.eq(model)].sort_values("percentile")
        assert selected.percentile.tolist() == [25, 50, 90]
        pos = x + (index - .5) * .20
        axes[0].bar(pos, 100 * selected.changed, width=.18, color=color, label=model[:2])
        y = selected.delta_win.to_numpy()
        error = 100 * np.vstack([y - selected.win_lo, selected.win_hi - y])
        axes[1].errorbar(pos, 100 * y, yerr=error, fmt="o" if index == 0 else "s", color=color, capsize=3)
    for ax in axes:
        ax.set_xticks(x, ["P25", "P50", "P90"])
        ax.set_xlabel("Equal budget for both players")
    panel(axes[0], "a", "Fourth-shot recommendations")
    axes[0].set_ylabel("Recommendations changed (%)")
    axes[0].set_ylim(0, 100)
    legend_below(fig, axes[0], ncols=2)
    panel(axes[1], "b", "Value under natural scoring")
    axes[1].set_ylabel("Policy value difference (pp)")
    reference_line(axes[1], y=0)
    for ax in axes:
        grid(ax)
    return fig


def frontier(rows):
    fig, axes = subplots(height=3.2)
    axes[1].sharex(axes[0])
    for label, ax, cohort, title in zip("ab", axes, ["train_Q", "test_Q"],
                                        ["Training transitions", "Test transitions"]):
        for model, color in COLORS.items():
            data = rows.loc[(rows.model == model) & (rows.evaluation == cohort)].sort_values("weight")
            assert len(data) == 14
            ax.plot(data.own_cost, 100 * data.win, color=color, ms=3, lw=1, label=model[:2],
                    marker="o" if model == "M0_v2" else "s")
            selected = data.loc[data.weight.eq(.0002)]
            ax.scatter(selected.own_cost, 100 * selected.win, marker="D", color=color, s=17, edgecolor="white", lw=.45, zorder=5)
        panel(ax, label, title)
        grid(ax)
        ax.set_xlabel("Expected own cost (J/kg)")
        ax.set_ylabel("Model win probability (%)")
    legend_below(fig, axes[0], ncols=3,
                 extra=[("Weight 0.0002", dict(marker="D", color="#626B78", linestyle="none", markersize=5))])
    return fig


def conditional(frame):
    table = frame.set_index("model")
    fig, axes = subplots(height=3.2)
    models = ["B", "A", "shot_frequency", "fixed_q_intercept", "M0", "M3"]
    names = ["Recent movement", "Tactical context", "Shot frequency", "Fixed Q + intercept", "M0 load", "M3 load"]
    values = table.loc[models]
    y = np.arange(len(models))
    axes[0].scatter(values.log_loss, y, color=BLUE)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Conditional win/loss log loss")
    panel(axes[0], "a", "Terminal shots in test matches")
    a = table.loc["A"]
    axes[1].errorbar(1000 * a.difference_B_minus_model, 0,
                     xerr=1000 * np.array([[a.difference_B_minus_model - a.ci_low],
                                          [a.ci_high - a.difference_B_minus_model]]),
                     fmt="o", color=BLUE, capsize=4)
    axes[1].set_yticks([0], ["B − A"])
    reference_line(axes[1], x=0)
    axes[1].set_ylim(-.65, .65)
    axes[1].set_xlabel("Log loss difference (× 1,000)")
    panel(axes[1], "b", "Added recent movement")
    return fig


