"""Plot registered incremental workload comparisons on an absolute log-loss scale."""

import argparse
from dataclasses import dataclass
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

from compare_end_figures import MUTED, NEGATIVE, POSITIVE, ROOT, RUNS, SEED, record, save_formats, style_axis

DEFAULT = RUNS / "20261202-fatigue-evidence-figures"
ABSOLUTE_TARGET = .001
RELATIVE_TARGET = .02


@dataclass(frozen=True)
class Comparison:
    round: int
    label: str
    sample: str
    run: str
    directory: str
    cohort: str
    candidate: str
    reference: str
    cluster: str


COMPARISONS = (
    Comparison(6, "전술 통제 후 이동량 기반 부하", "Shuttle 기존 시험", "fatigue-context-factorial",
               "", "shuttle_test:measured", "tactics_dose", "tactics", "matches"),
    Comparison(7, "방향 전환의 제동 부하", "Shuttle 기존 시험", "observed-reserve-comparison",
               "retrospective", "shuttle_reused_test", "braking_debt", "braking_debt_no_load", "matches"),
    Comparison(8, "타구 과제와 추정 운동 여력", "Shuttle 기존 시험", "capacity-challenge-comparison",
               "retrospective", "shuttle_reused_test", "joint_capacity_challenge", "joint_capacity_challenge_no_load", "matches"),
    Comparison(10, "이전 날짜의 초과 경기시간", "Shuttle 기존 시험", "tournament-reserve-comparison",
               "retrospective", "shuttle_reused_test", "paired_tournament_reserve", "B_schedule", "tournaments"),
    Comparison(11, "이동 부하와 다리 펴짐 지연", "BFMD 기존 대회 보류", "observed-pose-recovery",
               "", "bfmd_held_edition_exploratory", "observed_loaded_recovery", "B_plus_U", "editions"),
)


def _single(frame, fields, path):
    take = frame.copy()
    for field, value in fields.items():
        take = take.loc[take[field].eq(value)]
    if len(take) != 1:
        raise ValueError(f"Expected one registered summary row in {path}: {fields}")
    return take.iloc[0]


def _checked_input(folder, path, manifest):
    item = record(path, folder)
    exact = {row["path"]: row["sha256"] for row in manifest["outputs"]}
    if exact.get(item["path"]) != item["sha256"]:
        raise ValueError(f"Input hash disagrees with its experiment RUN: {path}")
    return record(path)


def extract(comparison):
    folder = RUNS / f"20261202-{comparison.run}"
    manifest_path = folder / "RUN.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError(f"Wait for the completed registered experiment: {folder.name}")
    tables = folder / comparison.directory
    metrics_path = tables / "metrics.csv"
    paired_path = tables / "paired_intervals.csv"
    records = [record(manifest_path), *(_checked_input(folder, path, manifest) for path in (metrics_path, paired_path))]
    metrics = pd.read_csv(metrics_path)
    paired = _single(pd.read_csv(paired_path), {
        "cohort": comparison.cohort, "model": comparison.candidate, "reference": comparison.reference, "metric": "nll",
    }, paired_path)
    candidate, reference = (
        _single(metrics, {"cohort": comparison.cohort, "model": name}, metrics_path)
        for name in (comparison.candidate, comparison.reference)
    )
    for column in ("strokes", "matches"):
        if not (int(candidate[column]) == int(reference[column]) == int(paired[column]) > 0):
            raise ValueError(f"Unmatched candidate and comparator {column} at round {comparison.round}")
    if float(reference.nll) <= 0 or not np.isclose(float(candidate.nll) - float(reference.nll), float(paired.delta),
                                                  atol=1e-10, rtol=0):
        raise ValueError(f"Unmatched candidate and comparator scores at round {comparison.round}")
    delta, lower, upper = (float(paired[field]) for field in ("delta", "ci_low", "ci_high"))
    if not np.isfinite([delta, lower, upper]).all() or lower > upper or float(paired.upper_quantile) != .975:
        raise ValueError(f"Invalid registered confidence interval at round {comparison.round}")
    improvement = -delta
    relative = improvement / float(reference.nll)
    row = {
        "round": comparison.round, "label_ko": comparison.label, "cohort_ko": comparison.sample,
        "cohort": comparison.cohort, "candidate": comparison.candidate, "reference": comparison.reference,
        "strokes": int(paired.strokes), "matches": int(candidate.matches),
        "ci_cluster": "경기" if comparison.cluster == "matches" else "대회",
        "ci_clusters": int(paired[comparison.cluster]), "ci_upper_quantile": float(paired.upper_quantile),
        "ci_method": "exact_cluster_resampling" if comparison.cluster == "editions" else "cluster_bootstrap",
        "reference_nll": float(reference.nll), "candidate_nll": float(candidate.nll),
        "decrease_nat_per_1000": 1000. * improvement, "ci_low_nat_per_1000": -1000. * upper,
        "ci_high_nat_per_1000": -1000. * lower, "decrease_pct": 100. * relative,
        "absolute_target_nat_per_stroke": ABSOLUTE_TARGET, "absolute_target_nat_per_1000": 1000. * ABSOLUTE_TARGET,
        "relative_target_pct": 100. * RELATIVE_TARGET,
        "meets_absolute_target": improvement >= ABSOLUTE_TARGET, "meets_relative_target": relative >= RELATIVE_TARGET,
        "paired_upper_nll_difference_below_zero": upper < 0,
        "run": manifest_path.relative_to(ROOT).as_posix(), "paired_source": paired_path.relative_to(ROOT).as_posix(),
    }
    return row, records


def render(table, output):
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", "AppleGothic"):
        if name in installed:
            break
    else:
        raise RuntimeError("Install a Korean plotting font such as Malgun Gothic or Noto Sans CJK KR")
    with plt.rc_context({"font.family": name, "axes.unicode_minus": False, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(11, 4.8))
        grid = fig.add_gridspec(1, 3, width_ratios=(3.15, 4.9, 2.0), left=.039, right=.971, bottom=.25, top=.76, wspace=.025)
        label, axis, totals = (fig.add_subplot(grid[i]) for i in range(3))
        fig.text(.04, .94, "누적 부하를 알면 타구 결과를 더 잘 예측하는가?", fontsize=17, weight="bold", color="#20343F")
        fig.text(.04, .865, "각 분석에서 동일한 타구의 실점·득점·지속(L/W/C)을 예측한 두 모형을 비교했다.",
                 fontsize=10.5, color=MUTED)
        style_axis(axis)
        threshold = 1000. * ABSOLUTE_TARGET
        axis.axvline(threshold, color="#946F4B", linestyle=(0, (4, 3)), linewidth=1.25)
        lower = min(0., table.ci_low_nat_per_1000.min(), table.decrease_nat_per_1000.min())
        upper = max(threshold, table.ci_high_nat_per_1000.max(), table.decrease_nat_per_1000.max())
        padding = .09 * (upper - lower)
        axis.set_xlim(lower - padding, upper + padding)
        axis.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
        axis.xaxis.set_major_formatter(ticker.FuncFormatter(lambda point, _: f"{point:g}"))
        axis.set_yticks([])
        axis.set_xlabel("로그손실 감소 (nat/1,000타)", labelpad=9, fontsize=10)
        axis.text(0, 1.035, "차이 없음", ha="center", fontsize=8, color=MUTED, transform=axis.get_xaxis_transform())
        axis.text(threshold, 1.035, "절대 기준 +1", ha="center", fontsize=8, color="#795735",
                  transform=axis.get_xaxis_transform())
        totals.text(.43, 1.035, "감소량", ha="right", fontsize=8.5, color=MUTED, transform=totals.transAxes)
        totals.text(.99, 1.035, "상대 감소율", ha="right", fontsize=8.5, color=MUTED, transform=totals.transAxes)
        for panel in (label, axis, totals):
            panel.set_ylim(len(table) - .44, -.56)
        for panel in (label, totals):
            panel.set_axis_off()
        for i, row in enumerate(table.itertuples()):
            color = POSITIVE if row.decrease_nat_per_1000 >= 0 else NEGATIVE
            axis.hlines(i, row.ci_low_nat_per_1000, row.ci_high_nat_per_1000, color=color, lw=1.7)
            axis.plot((row.ci_low_nat_per_1000, row.ci_high_nat_per_1000), (i, i), "|", color=color, ms=8)
            axis.scatter(row.decrease_nat_per_1000, i, s=34, color=color, edgecolors="white", linewidths=.45, zorder=4)
            label.text(0., i - .11, f"{row.round}차  {row.label_ko}", fontsize=10.5, weight="bold", color="#20343F",
                       va="center", transform=label.get_yaxis_transform())
            counts = f"{row.strokes:,}타 · {row.matches}경기"
            if row.ci_cluster == "대회":
                counts += f" / {row.ci_clusters}대회"
            label.text(0., i + .21, f"{row.cohort_ko} · {counts}",
                       fontsize=8.6, color=MUTED, va="center", transform=label.get_yaxis_transform())
            totals.text(.43, i, f"{row.decrease_nat_per_1000:+.3f}", color=color, fontsize=10.5, ha="right",
                        va="center", transform=totals.get_yaxis_transform())
            totals.text(.99, i, f"{row.decrease_pct:+.4f}%", color=color, fontsize=10.5, ha="right",
                        va="center", transform=totals.get_yaxis_transform())
        fig.text(.04, .101, "오른쪽은 개선이다. 가로선은 각 평가의 경기 또는 대회 단위 95% 짝지은 재표집 구간이다.",
                 color=MUTED, fontsize=9.1)
        fig.text(.04, .054, "사전 실용 기준은 1,000타당 1 nat 이상이면서 각 대조 대비 2% 이상 감소였다.",
                 color=MUTED, fontsize=9.1)
        save_formats(fig, output, "fatigue_evidence")
    return name


def source_version():
    paths = [Path(__file__).resolve(), Path(__file__).with_name("compare_end_figures.py").resolve()]
    files = [path.relative_to(ROOT).as_posix() for path in paths]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if (Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT
        or set(git("ls-files", "--", *files).splitlines()) != set(files)
        or git("status", "--porcelain", "--", *files)):
        raise ValueError("Freeze the independent figure sources before rendering the published run")
    return git("rev-parse", "HEAD"), [record(path) for path in paths]


def main(output):
    output = output.resolve()
    if output.exists() or output.parent != RUNS:
        raise ValueError("Choose a new topic-15 run directory")
    head, sources = source_version()
    together = [extract(comparison) for comparison in COMPARISONS]
    table = pd.DataFrame([row for row, _ in together])
    with TemporaryDirectory(dir=RUNS) as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        table.to_csv(stage / "fatigue_evidence.csv", index=False, encoding="utf-8")
        family = render(table, stage)
        metadata = {
            "schema_version": 1, "run_id": output.name, "status": "completed", "code_commit": head,
            "command": f"python {sources[0]['path']} --output {output.relative_to(ROOT).as_posix()}",
            "seed": SEED, "environment": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                                         "pandas": pd.__version__, "numpy": np.__version__, "korean_font": family},
            "config": sources[0], "source": sources,
            "inputs": [item for _, records in together for item in records],
            "split": "Archived Shuttle test forecasts and pooled four-tournament holdout forecasts on reused BFMD.",
            "metrics": "fatigue_evidence.csv with original registered paired intervals and baseline-relative gains.",
            "outputs": [record(path, stage) for path in sorted(stage.iterdir())],
            "limitations": [
                "Comparisons use their own matched cohorts and controls. No new scores or pooled effect are fitted.",
                "The plotted thresholds mark magnitude; the original studies specify additional uncertainty "
                "and support conditions. Their original confidence intervals are copied without recalibration.",
            ],
        }
        (stage / "RUN.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    main(parser.parse_args().output)
