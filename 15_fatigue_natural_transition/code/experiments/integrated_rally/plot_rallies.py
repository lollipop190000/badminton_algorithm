"""Plot held-match terminal forecast comparisons directly from the scored rally tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

NAMES = {
    "budget_boundary": "회복 가능한 예산 경계", "coupled_stores": "단기·장기 피로",
    "critical_power": "기준 일률을 넘긴 부하", "direction_repeat": "같은 방향 반복",
    "braking_eccentric": "제동과 방향 전환", "repeated_attack": "반복 공격",
    "individual_capacity": "선수별 체력 용량", "asymmetric_execution_reach": "타격과 수신의 부담",
    "protective_pacing": "공격 강도 조절", "integrated_capacity": "단기·장기 피로와 이동 요구",
    "no_state": "체력 비의존 자연 종료", "hard_M0_P50": "공통 전이 + 고정 예산 M0",
    "hard_M3_P50": "공통 전이 + 고정 예산 M3",
    "archived_hard_M0_P50": "기존 모형 M0", "archived_hard_M3_P50": "기존 모형 M3",
}


def paired_figure(folder, chosen, family):
    pairs = pd.read_csv(folder / "test/paired.csv")
    references = ["archived_hard_M0_P50", "archived_hard_M3_P50", "hard_M0_P50",
                  "hard_M3_P50", "no_state", chosen + "_typical"]
    y = np.arange(len(references))
    with plt.rc_context({"font.family": family, "axes.unicode_minus": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        fig.subplots_adjust(left=.25, right=.96, top=.72, bottom=.20, wspace=.29)
        fig.text(.035,.91, f"선택한 모형이 줄인 예측 오차  ·  {NAMES[chosen]}", size=16,weight="bold")
        fig.text(.035,.825,"점은 같은 랠리에서 계산한 평균 차이, 가로선은 경기 단위 95% 구간이다.",size=11,color="#4F626B")
        for ax, metric, factor, title in zip(axes, ["brier","length_crps"], [1000.,1.],
                ["랠리 승자  ·  Brier 점수 차이 × 1,000","남은 타수 분포  ·  CRPS 차이"]):
            block = pairs.loc[pairs.model.eq(chosen) & pairs.metric.eq(metric)].set_index("reference").loc[references]
            vals = block.delta.to_numpy() * factor
            ax.axvline(0.,color="#617B82",lw=1.,linestyle="--")
            for i, (_, row) in enumerate(block.iterrows()):
                color = "#31566B" if i < 4 else "#994629"
                ax.plot([row.lower*factor, row.upper*factor],[i,i],color=color,lw=2)
                ax.scatter(vals[i], i, s=40, color=color, zorder=3)
            ax.set_title(title, fontsize=11, loc="left", weight="bold")
            ax.set_ylim(len(references)-.5,-.5)
            ax.grid(axis="x",color="#E1E8EA",lw=.6)
            ax.spines[["top","left","right"]].set_visible(False)
            ax.tick_params(axis="y",length=0)
            ax.axhline(3.5,color="#D3DADC",lw=.7)
        axes[0].set_yticks(y, [NAMES.get(n,"해당 모형의 대표 운동량 대조") for n in references],fontsize=10)
        fig.text(.035,.065,"가로축은 선택한 모형의 오차에서 비교 모형의 오차를 뺀 값이다. 0보다 작을수록 선택한 모형이 우세하다.",size=10,color="#4F626B")
        for ext in ("png","pdf"):
            fig.savefig(folder/f"paired_rally_errors.{ext}",dpi=320,metadata={"CreationDate":None} if ext=="pdf" else {})
        plt.close(fig)


def draw(folder):
    chosen = json.loads((folder / "validation/selection.json").read_text(encoding="utf-8"))["selected"]
    data = pd.read_csv(folder / "test/metrics.csv").set_index("model")
    family = next((f for f in ("Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "NanumGothic")
                   if any(font.name == f for font in font_manager.fontManager.ttflist)), None)
    if not family:
        raise RuntimeError("Install a Korean font to reproduce the figure")
    order = ["archived_hard_M0_P50", "archived_hard_M3_P50",
             "hard_M0_P50", "hard_M3_P50", "no_state", *list(NAMES)[:10]]
    y = np.arange(len(order))
    colors = ["#994629" if name == chosen else "#31566B" if "hard" in name else "#537F84" for name in order]
    with plt.rc_context({"font.family": family, "axes.unicode_minus": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 6.4), sharey=True)
        fig.subplots_adjust(left=.26, right=.95, top=.80, bottom=.16, wspace=.27)
        fig.text(.035,.94,"체력 모형으로 랠리 끝까지 예측한 결과",size=18,weight="bold")
        fig.text(.035,.875,f"기존 시험 {int(data.at[chosen,'matches'])}경기, 네 번째 타구 진입 {int(data.at[chosen,'rallies']):,}랠리  ·  왼쪽일수록 오차가 작다",size=11,color="#4F626B")
        for ax, metric, title in zip(axes, ["brier","length_crps"], ["랠리 승자  ·  Brier 점수","남은 타수 분포  ·  CRPS"]):
            values = data.loc[order, metric].to_numpy()
            ax.scatter(values, y, c=colors, s=42, zorder=3)
            ax.axvline(data.at["archived_hard_M3_P50",metric],color="#8CA3A7",linestyle="--",lw=1)
            ax.axhline(4.5,color="#D3DADC",lw=.7)
            ax.grid(axis="x",color="#E1E8EA",lw=.6)
            ax.set_title(title,loc="left",fontsize=11,weight="bold")
            ax.spines[["top","left","right"]].set_visible(False)
            ax.tick_params(axis="y",length=0)
            ax.ticklabel_format(axis="x",style="plain",useOffset=False)
            ax.set_ylim(len(order)-.5,-.5)
        axes[0].set_yticks(y, [NAMES[n]+("  ◀" if n==chosen else "") for n in order],fontsize=10)
        fig.text(.035,.052,"삼각형은 검증 경기의 승자 예측으로 선택한 후보, 세로 점선은 기존 모형 M3의 오차다.",size=10,color="#4F626B")
        for ext in ("png","pdf"):
            fig.savefig(folder/f"rally_forecasts.{ext}",dpi=320,metadata={"CreationDate":None} if ext=="pdf" else {})
        plt.close(fig)
    paired_figure(folder, chosen, family)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    draw(cli.parse_args().folder)
