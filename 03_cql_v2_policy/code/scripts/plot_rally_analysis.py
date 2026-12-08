"""Render publication-ready figures from the local rally analysis tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from analyze_rallies import MODELS, OPPONENTS, REASONS, SHOTS


LABEL = {"regular": "일반 상대", "axelsen": "악셀센 모형"}
SHOT_LABEL = dict(zip(SHOTS, ("하이클리어", "언더클리어", "드롭", "스매시", "드라이브",
                              "푸시", "헤어핀", "수비 타구"), strict=True))


def heatmap_labels(ax, values, *, fmt, dark):
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        ax.text(col, row, format(value, fmt), ha="center", va="center",
                fontsize=11, color="white" if dark(value) else "#192436",
                fontweight="medium")


def budget_map(data, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    limit = np.ceil(data["gap_pp"].max() / 5) * 5
    for i, model in enumerate(MODELS):
        for j, opponent in enumerate(OPPONENTS):
            ax = axes[i, j]
            rows = data.loc[(data.model == model) & (data.opponent == opponent)]
            values = rows.pivot(index="our_budget_level", columns="opponent_budget_level", values="gap_pp")
            pic = ax.imshow(values.to_numpy(), cmap="Blues", vmin=0, vmax=limit)
            heatmap_labels(ax, values.to_numpy(), fmt=".1f", dark=lambda x: x >= .65 * limit)
            ax.set_title(f"{model} · {LABEL[opponent]}", loc="left")
            ax.set_xticks(range(4), range(1, 5))
            ax.set_yticks(range(4), range(1, 5))
            if i == 1:
                ax.set_xlabel("상대의 시작 예산 단계")
            if j == 0:
                ax.set_ylabel("우리의 시작 예산 단계")
    fig.colorbar(pic, ax=axes, shrink=.8, label="벨만 승률 - CQL 승률 (%p)")
    fig.suptitle("시작 체력 예산별 승률 격차", fontsize=17, fontweight="bold")
    fig.savefig(output / "01_budget_win_gap.png", dpi=200)
    plt.close(fig)


def win_reasons(data, output):
    fields = [x + "_pct" for x in (*REASONS, "wins")]
    values = data.pivot(index=["model", "opponent"], columns="family", values=fields)
    delta = values.xs("Bellman", axis=1, level="family") - values.xs("CQL", axis=1, level="family")
    order = [(model, opponent) for model in MODELS for opponent in OPPONENTS]
    delta = delta.loc[order]
    labels = ("우리 위너", "상대 실수", "상대 체력 소진", "전체 승률")
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    x = np.arange(len(order))
    width = .18
    colors = ("#b55b48", "#cc897a", "#287d79", "#294d7a")
    for j, (field, label, color) in enumerate(zip(fields, labels, colors, strict=True)):
        bars = ax.bar(x + (j-1.5)*width, delta[field], width, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8.5)
    ax.axhline(0, color="#243448", linewidth=.8)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(x, [f"{model}\n{LABEL[opponent]}" for model, opponent in order])
    ax.set_ylabel("벨만 - CQL (%p, 전체 랠리 기준)")
    ax.set_ylim(-6.5, 21.5)
    ax.set_title("승리 방식별 기여", fontsize=17, fontweight="bold", loc="left")
    ax.legend(loc="upper center", ncols=4, frameon=False)
    fig.savefig(output / "02_win_endings.png", dpi=200)
    plt.close(fig)


def shots_map(data, output):
    grouped = data.groupby(["model", "opponent", "family", "shot_type"]).share_pct.sum().unstack("family")
    delta = (grouped["Bellman"] - grouped["CQL"]).unstack("shot_type")
    order = [(model, opponent) for model in MODELS for opponent in OPPONENTS]
    values = delta.loc[order, list(SHOTS)].to_numpy()
    limit = np.ceil(np.abs(values).max() / 5) * 5
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    pic = ax.imshow(values, cmap="PuOr", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    heatmap_labels(ax, values, fmt="+.1f", dark=lambda x: abs(x) >= .68 * limit)
    ax.set_xticks(range(len(SHOTS)), [SHOT_LABEL[shot] for shot in SHOTS])
    ax.set_yticks(range(len(order)), [f"{m} · {LABEL[o]}" for m, o in order])
    ax.set_title("같은 상황에서 우리 쪽 샷 선택 차이", fontsize=17, fontweight="bold", loc="left")
    ax.set_xlabel("공통으로 방문한 체력·구역·타구 순서 조건에서 비교")
    fig.colorbar(pic, ax=ax, shrink=.85, label="벨만 비중 - CQL 비중 (%p)")
    fig.savefig(output / "03_matched_shots.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", default="Malgun Gothic", help="Installed font with Korean glyphs")
    args = parser.parse_args()
    plt.rcParams.update({"font.family":args.font, "axes.unicode_minus":False,
                         "axes.labelcolor":"#192436", "axes.titlecolor":"#192436",
                         "text.color":"#192436", "xtick.color":"#192436", "ytick.color":"#192436"})
    budget_map(pd.read_csv(args.output / "budget_gaps.csv"), args.output)
    win_reasons(pd.read_csv(args.output / "win_endings_overview.csv"), args.output)
    shots_map(pd.read_csv(args.output / "matched_shots.csv"), args.output)


if __name__ == "__main__":
    main()
