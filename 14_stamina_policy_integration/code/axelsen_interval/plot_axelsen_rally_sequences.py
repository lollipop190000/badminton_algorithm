"""Draw consecutive shot locations on numbered full courts."""

import argparse
from itertools import pairwise
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
data = json.loads(args.input.read_text(encoding="utf-8"))
entries = data["entries"]
assert len(entries) == 6
assert all(e["first_continues"] and e["returns"] for e in entries)

ink, line, grid = "#1F2329", "#7B8794", "#D9DEE6"
blue, red = "#3C5488", "#E64B35"
black = "#000000"
movement_dash = (0, (2.1, 1.6))
pale_blue, pale_red = "#E5EBF5", "#FBE5DF"
pale = {blue: pale_blue, red: pale_red}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "pdf.fonttype": 42,
        "savefig.dpi": 320,
    }
)

fig = plt.figure(figsize=(8.80, 8.20), facecolor="white")
fig.text(
    0.045,
    0.968,
    "Recommended rally sequences against the Axelsen model",
    size=14,
    weight="bold",
    va="top",
)
columns = (0.139, 0.380, 0.621, 0.862)
headers = (
    "Starting history",
    "First recommendation",
    "Axelsen’s predicted reply",
    "Recommended follow-up",
)
for x, heading in zip(columns, headers):
    fig.text(x, 0.911, heading, size=9.4, weight="bold", ha="center", va="center")
    fig.text(x - 0.047, 0.881, "Our side", size=7.4, ha="center", va="center")
    fig.text(x + 0.047, 0.881, "Axelsen’s side", size=7.4, ha="center", va="center")

edges = (0, 1 / 6, 0.5, 5 / 6, 1)
half_length, width = 6.70, 5.18
names = {
    "high_clear": "High clear",
    "hairpin": "Hairpin",
    "push": "Push",
    "smash": "Smash",
    "drop": "Drop",
    "drive": "Drive",
    "under_clear": "Underhand clear",
    "defensive_shot": "Defensive shot",
}


def bounds(side, zone):
    depth, col = divmod(zone - 1, 4)
    near = half_length * (1 - edges[depth + 1])
    far = half_length * (1 - edges[depth])
    if side == "axelsen":
        return (
            near,
            width * (1 - edges[col + 1]),
            far - near,
            width * (edges[col + 1] - edges[col]),
        )
    return -far, width * edges[col], far - near, width * (edges[col + 1] - edges[col])


def anchor(position):
    x, y, w, h = bounds(*position)
    return x + w * 0.50, y + h * 0.25


def movement_anchor(position):
    x, y, w, h = bounds(*position)
    return x + w * 0.50, y + h * 0.45


def rule(y):
    fig.add_artist(
        Line2D(
            [0.045, 0.955],
            [y, y],
            transform=fig.transFigure,
            color=grid,
            linewidth=0.55,
        )
    )


def court(center, y, positions, colors, label, movement, history=False):
    ax = fig.add_axes([center - 0.105, y - 0.040, 0.210, 0.080])
    highlights = {
        position: pale[color] for position, color in zip(positions[1:], colors)
    }
    for side in ("ours", "axelsen"):
        for zone in range(1, 17):
            x0, y0, w, h = bounds(side, zone)
            fill = highlights.get((side, zone), "#F8F9FB")
            ax.add_patch(
                Rectangle(
                    (x0, y0), w, h, facecolor=fill, edgecolor=grid, linewidth=0.38
                )
            )
            label_x = x0 + w * 0.50
            if zone >= 13:
                label_x += 0.15 if side == "axelsen" else -0.15
            ax.text(
                label_x,
                y0 + h * 0.67,
                f"Z{zone}",
                size=5.05,
                ha="center",
                va="center",
                color="#414953",
                zorder=5,
            )
    ax.add_patch(
        Rectangle(
            (-half_length, 0),
            2 * half_length,
            width,
            fill=False,
            edgecolor=line,
            linewidth=0.55,
            zorder=3,
        )
    )
    ax.plot(
        [0, 0],
        [-0.07, width + 0.07],
        color=black,
        linewidth=0.75,
        linestyle=(0, (2.5, 2)),
        zorder=3,
    )
    for (initial, target), color in zip(pairwise(positions), colors):
        source_point, target_point = anchor(initial), anchor(target)
        sx, sy = source_point
        tx, ty = target_point
        toward_middle = 0.055 if (sy + ty) / 2 > width / 2 else -0.055
        curve = toward_middle * (1 if tx > sx else -1) if history else 0
        ax.add_patch(
            FancyArrowPatch(
                source_point,
                target_point,
                arrowstyle="-|>",
                linewidth=1.15,
                mutation_scale=6.8,
                color=color,
                connectionstyle=f"arc3,rad={curve}",
                shrinkA=2.3,
                shrinkB=0,
                zorder=4,
            )
        )
    x_start, y_start = anchor(positions[0])
    ax.scatter(
        x_start,
        y_start,
        s=8.5,
        facecolors="white",
        edgecolors=colors[0],
        linewidths=0.85,
        zorder=4,
    )
    origin, destination = movement
    assert origin[0] == destination[0]
    if origin == destination:
        ax.scatter(
            *movement_anchor(destination),
            s=16,
            facecolors="none",
            edgecolors=black,
            linewidths=1.05,
            zorder=4.8,
        )
    else:
        ax.add_patch(
            FancyArrowPatch(
                movement_anchor(origin),
                movement_anchor(destination),
                arrowstyle="-|>",
                mutation_scale=8,
                color=black,
                linewidth=1.30,
                linestyle=movement_dash,
                shrinkA=0,
                shrinkB=0,
                zorder=4.8,
            )
        )
    ax.set(xlim=(-6.83, 6.83), ylim=(-0.13, 5.31), aspect="equal")
    ax.axis("off")
    fig.text(
        center,
        y - 0.047,
        label,
        size=8.1,
        ha="center",
        va="top",
        weight="semibold" if not history else "normal",
    )


assert bounds("axelsen", 2)[1] > bounds("ours", 2)[1]
assert all(
    bounds("axelsen", z)[0] >= 0 and bounds("ours", z)[0] < 0 for z in range(1, 17)
)
for index, entry in enumerate(entries):
    y = 0.821 - index * 0.127
    setup = entry["row"]
    reply = entry["returns"][0]
    history = setup["history"]
    prior = [("ours", history[0]), ("axelsen", history[1]), ("ours", history[2])]
    first_target = ("axelsen", setup["target"])
    reply_target = ("ours", reply["reply_target"])
    next_target = ("axelsen", reply["next_target"])
    court(
        columns[0],
        y,
        prior,
        [blue, red],
        "  →  ".join(f"Z{z}" for z in history),
        movement=(prior[0], prior[2]),
        history=True,
    )
    court(
        columns[1],
        y,
        [prior[-1], first_target],
        [blue],
        f"{names[setup['shot']]} · Z{setup['target']}",
        movement=(prior[1], first_target),
    )
    court(
        columns[2],
        y,
        [first_target, reply_target],
        [red],
        f"{names[reply['reply_shot']]} · Z{reply['reply_target']} ({reply['probability']:.1%})",
        movement=(prior[2], reply_target),
    )
    court(
        columns[3],
        y,
        [reply_target, next_target],
        [blue],
        f"{names[reply['next_shot']]} · Z{reply['next_target']}",
        movement=(first_target, next_target),
    )
    if index < len(entries) - 1:
        rule(y - 0.077)

for x, color, label, dash in [
    (0.239, blue, "Our shot", "solid"),
    (0.396, red, "Axelsen’s shot", "solid"),
    (0.590, black, "Player movement", movement_dash),
]:
    fig.add_artist(
        FancyArrowPatch(
            (x, 0.111),
            (x + 0.043, 0.111),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.25,
            linestyle=dash,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )
    fig.text(x + 0.054, 0.111, label, size=8.1, va="center")
args.output.mkdir(parents=True, exist_ok=True)
for extension in ("pdf", "png"):
    fig.savefig(
        args.output / f"axelsen-rally-sequences-player-movement.{extension}",
        bbox_inches="tight",
        pad_inches=0.15,
    )
