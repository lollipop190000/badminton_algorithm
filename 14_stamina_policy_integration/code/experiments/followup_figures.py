"""Render the follow-up figures using the shared manuscript style."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.manuscript_figure_style import save, set_style
from src.manuscript_followup_figures import conditional, frontier, natural_end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    set_style()
    for filename, renderer, stem in (
        ("natural_end_summary.csv", natural_end, "natural_end_budget"),
        ("natural_end_frontier.csv", frontier, "natural_end_cost"),
        ("terminal_movement_comparison.csv", conditional, "conditional_movement"),
    ):
        save(renderer(pd.read_csv(args.input / filename)), args.output, stem)
