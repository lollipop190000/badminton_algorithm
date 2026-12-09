"""Render the matched response comparisons with the manuscript figure style."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from src.research_paper_figures import BLUE, GRAY, INK, ORANGE, TEAL, grid, panel, save, set_style


POLICIES = [
    ("actual", "Observed", INK), ("cql", "CQL", GRAY), ("baseline", "Bellman", BLUE),
    ("zone_low", "Zone (low)", "#e5b59e"), ("zone_middle", "Zone (mid)", "#cd8b6a"),
    ("zone_high", "Zone (high)", ORANGE), ("incoming_low", "Incoming (low)", "#a4cfc8"),
    ("incoming_middle", "Incoming (mid)", "#5eaaa0"), ("incoming_high", "Incoming (high)", TEAL),
]
SHOTS = {
    "defensive_shot": "Defence", "drive": "Drive", "drop": "Drop", "hairpin": "Hairpin",
    "high_clear": "High clear", "push": "Push", "smash": "Smash", "under_clear": "Under-clear",
}
EXAMPLES = [("smash","smash"), ("high_clear","under_clear"), ("drop","high_clear"), ("hairpin","high_clear")]
MODELS = ["M0_v2","M3_v2"]


def label(pair):
    return f"{SHOTS[pair[0]]} → {SHOTS[pair[1]].lower()}"


def display_rate(x):
    if not np.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    if x < .0001:
        return "<.01"
    return f"{100*x:.2f}"


def pairs_figure(data, output, policies):
    fig, axes = plt.subplots(2,2,figsize=(7.05,6.7),sharey=True)
    fig.subplots_adjust(left=.22,right=.98,bottom=.135,top=.91,wspace=.34,hspace=.36)
    index = pd.MultiIndex.from_product([MODELS,[p[0] for p in policies]],names=["model","key"])
    for ax, pair, letter in zip(axes.flat,EXAMPLES,"abcd",strict=True):
        loc = data.loc[data.incoming.eq(pair[0]) & data.response.eq(pair[1])]
        values = loc.set_index(["model","policy_key"]).rename_axis(["model","key"]).rate.reindex(index)
        values = values.to_numpy().reshape(len(MODELS),len(policies))
        positions = np.arange(len(policies))[::-1]
        colors = [p[2] for p in policies]
        max_rate = max(.0005,np.nanmax(values))
        for i,(height,face,edge) in enumerate(((.18,colors,colors),(-.18,"white",colors))):
            nums = values[i]
            ax.barh(positions+height,np.nan_to_num(nums,nan=0),height=.31,color=face,edgecolor=edge,linewidth=.75)
            for yy, rr, color in zip(positions+height,nums,colors,strict=True):
                if rr == 0:
                    ax.scatter(0,yy,s=8,facecolor=color if i==0 else "white",
                               edgecolor=color,linewidth=.65,clip_on=False,zorder=5)
                elif not np.isfinite(rr):
                    ax.text(.02*max_rate,yy,"—",color=GRAY,fontsize=7,va="center")
        panel(ax,letter,label(pair))
        ax.set_xlim(0,max_rate*1.09)
        ax.set_ylim(-.55,len(policies)-.45)
        ax.set_yticks(positions,[item[1] for item in policies],fontsize=8)
        ax.tick_params(axis="y",length=0)
        if np.nanmax(values)==0:
            ax.set_xticks([0],["0%"])
            ax.text(.5,.51,"0% for every row",ha="center",va="center",transform=ax.transAxes,fontsize=8)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=2 if max_rate<.02 else 1))
            grid(ax,"x")
    fig.supxlabel("Response rate conditional on the incoming shot",y=.078,fontsize=9)
    fig.legend(handles=[Patch(facecolor=BLUE,edgecolor=BLUE,label="M0"),
                        Patch(facecolor="white",edgecolor=BLUE,label="M3")],
               loc="lower center",bbox_to_anchor=(.5,.013),ncol=2)
    save(fig,output.parent,output.name)


def rare_matrix(data, train, output, policies):
    pairs = list(train.loc[train.rare].sort_values(["incoming_index","rate","response_index"])
                 [["incoming","response"]].itertuples(index=False,name=None))
    fig, axes = plt.subplots(1,2,figsize=(7.05,5.15),sharey=True)
    fig.subplots_adjust(left=.27,right=.95,bottom=.27,top=.86,wspace=.22)
    own_map = LinearSegmentedColormap.from_list("paper_blue",["#F3F6FA","#9BB7D0",BLUE])
    sub = data.set_index(["model","incoming","response","policy_key"]).rate
    cube = np.asarray([[[sub.get((m,i,r,p[0]),np.nan) for p in policies] for i,r in pairs] for m in MODELS])
    bound = max(.0001,np.nanmax(cube))
    for i,(ax,model) in enumerate(zip(axes,MODELS,strict=True)):
        values = cube[i]
        im = ax.imshow(values,cmap=own_map,aspect="auto",vmin=0,vmax=bound)
        for y,row in enumerate(values):
            for x,v in enumerate(row):
                ax.text(x,y,display_rate(v),ha="center",va="center",
                        fontsize=5.3,color="white" if v>.58*bound else INK)
        ax.set_yticks(np.arange(len(pairs)),[label(p) for p in pairs],fontsize=8)
        ax.set_xticks(range(len(policies)),[p[1] for p in policies],rotation=58,ha="right",fontsize=7)
        ax.tick_params(length=0)
        panel(ax,"ab"[i],model[:2])
    cax = fig.add_axes([.42,.061,.37,.025])
    cb = fig.colorbar(im,cax=cax,orientation="horizontal",format=PercentFormatter(1))
    cb.ax.tick_params(labelsize=7)
    cb.set_label("Conditional rate",fontsize=8)
    save(fig,output.parent,output.name)


def render(run):
    set_style()
    train = pd.read_csv(run/"train_response_pairs.csv")
    frame = pd.read_csv(run/"response_comparison.csv").fillna({"policy_key":""})
    for cohort, rows in frame.groupby("cohort"):
        if cohort not in ("test_receipts","simulation_fourth","simulation_all"):
            continue
        policies = [p for p in POLICIES if p[0] in set(rows.policy_key)]
        if len(policies) not in (8,9):
            raise ValueError(f"Missing policies in {cohort}")
        pairs_figure(rows,run/f"{cohort}_examples",policies)
        rare_matrix(rows,train,run/f"{cohort}_all_rare",policies)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    render(parser.parse_args().run)
