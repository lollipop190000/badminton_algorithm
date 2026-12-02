"""Render the measured-work contrast for all registered round 7 and 8 candidates."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import pandas as pd

from compare_end_figures import DRAWS, MUTED, POSITIVE, ROOT, RUNS, SEED, paired_summary, record, save_formats

PANELS = {
    "observed-reserve": (
        "7차   이동과 회복 이력",
        {
            "published_boundary": "M0·M3 예산 경계",
            "coupled_stores": "빠른·느린 회복의 결합",
            "critical_balance": "기준 일률을 넘긴 운동",
            "directional_reserve": "같은 방향으로 반복한 이동",
            "braking_debt": "방향 반전 때의 제동",
            "individual_filter": "복귀 동작으로 개인 상태 갱신",
            "confirmed_decline": "복귀 저하와 누적 비용",
            "previous_bout": "직전 랠리의 잔여 부담",
            "fast_slow_roles": "타구·수신별 회복 속도",
            "bilateral_margin": "양 선수의 남은 체력 차이",
        },
    ),
    "capacity-challenge": (
        "8차   움직임의 한계와 타구 난이도",
        {
            "incoming_execution": "현재 타구의 도달 시간",
            "marginal_reach": "상대가 다음 공에 닿을 가능성",
            "lateral_shuffling": "옆걸음 이동",
            "turnaround_braking": "제동 후 방향 전환",
            "acceleration_limit": "짧은 구간의 첫 가속",
            "separate_axes": "앞뒤·좌우 속력 제한",
            "frontcourt_stop": "네트 앞에서 멈추기",
            "loaded_smash_execution": "부하 뒤의 스매시",
            "variable_capacity": "같은 선수의 수행 변동",
            "joint_capacity_challenge": "타구자와 수신자의 한계",
        },
    ),
}


def plot_panels(summary, folder):
    installed = {font.name for font in font_manager.fontManager.ttflist}
    families = ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", "AppleGothic")
    family = next((name for name in families if name in installed), None)
    if family is None:
        raise RuntimeError("A Korean font is required: " + ", ".join(families))
    with plt.rc_context({"font.family": family, "axes.unicode_minus": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.0))
        fig.subplots_adjust(left=.195, right=.96, bottom=.235, top=.785, wspace=1.04)
        fig.text(.035, .92, "실제 운동량을 알면 타구 결과를 더 잘 예측하는가?", size=18, weight="bold", color="#20343F")
        fig.text(.035, .851, "같은 타구 이력에서 운동량만 대표값으로 바꾼 모형과 비교한 로그손실 감소율 (%)", size=11, color=MUTED)
        for ax, (key, (title, labels)) in zip(axes, PANELS.items(), strict=True):
            panel = summary.loc[summary["experiment"].eq(key)].reset_index(drop=True)
            ax.set_title(title, loc="left", size=12, pad=12, weight="bold")
            ax.grid(axis="x", color="#DBE2E5", lw=.65)
            ax.axvline(0, color="#465964", lw=1.1)
            for pos, row in enumerate(panel.itertuples()):
                ax.hlines(pos, row.lower_pct, row.upper_pct, color=POSITIVE, lw=1.8)
                ax.plot([row.lower_pct, row.upper_pct], [pos, pos], "|", color=POSITIVE, ms=7)
                ax.scatter(row.gain_pct, pos, color=POSITIVE, s=29, zorder=4)
            ax.set_yticks(range(len(panel)), [labels[model] for model in panel["candidate"]], fontsize=8.7)
            ax.set_ylim(len(panel) - .5, -.5)
            bound = max(.01, 1.16 * float(panel[["lower_pct", "upper_pct"]].abs().max().max()))
            ax.set_xlim(-bound, bound)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, symmetric=True))
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.2g}"))
            ax.tick_params(axis="y", length=0, pad=5)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#A5B4BB")
            ax.set_xlabel("감소율 (%)", size=10)
        fig.text(.035, .105, "오른쪽일수록 실제 운동량을 쓴 쪽의 오차가 작다. 가로선은 같은 14경기를 짝지어 재표집한 95% 구간이다.", color=MUTED, size=9.5)
        fig.text(.035, .048, "작은 차이를 읽을 수 있게 각 축을 따로 확대했다. 경기 예측의 사전 목표는 상대 오차 2% 및 타구당 0.001 nat 감소였다.", color=MUTED, size=9.5)
        save_formats(fig, folder, "measured_work_by_model")
    return family


def main(output):
    output = output.resolve()
    if output.exists() or output.parent != RUNS:
        raise ValueError("Choose a new topic-15 results/runs directory")
    script = Path(__file__).resolve()
    helper = script.with_name("compare_end_figures.py")
    records, rows = [], []
    for key, (_, labels) in PANELS.items():
        source = RUNS / f"20261202-{key}-comparison" / "development_predictions.parquet"
        for candidate in labels:
            summary, _ = paired_summary(source, "validation", "match_id", candidate + "_no_load", candidate)
            rows.append({"experiment": key, **summary})
        records.append(record(source))
    summary = pd.DataFrame(rows)
    sources = [script.relative_to(ROOT).as_posix(), helper.relative_to(ROOT).as_posix()]
    tracked = subprocess.check_output(["git", "ls-files", "--", *sources], cwd=ROOT, text=True).splitlines()
    if set(tracked) != set(sources) or subprocess.check_output(["git", "status", "--porcelain", "--", *sources], cwd=ROOT):
        raise ValueError("Commit plot sources before generating the research figure")
    with TemporaryDirectory(dir=RUNS) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        summary.to_csv(stage / "paired_gains.csv", index=False)
        font = plot_panels(summary, stage)
        run = {
            "schema_version": 1, "run_id": output.name, "status": "completed",
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "command": f"python {sources[0]} --output {output.relative_to(ROOT).as_posix()}",
            "environment": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                            "pandas": pd.__version__, "numpy": np.__version__, "font": font},
            "seed": SEED, "inputs": records, "config": record(script), "figure_helper": record(helper),
            "split": "Recorded paired predictions on the reused 14-match development cohort in each experiment",
            "metrics": {"table": "paired_gains.csv", "whole_match_draws": DRAWS},
            "outputs": [record(path, stage) for path in sorted(stage.iterdir())],
            "limitations": ["The two sets of models use slightly different eligible contacts and separate horizontal scales.",
                            "Descriptive group intervals; application decisions use the original experiment gate."],
        }
        (stage / "RUN.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    main(cli.parse_args().output)
