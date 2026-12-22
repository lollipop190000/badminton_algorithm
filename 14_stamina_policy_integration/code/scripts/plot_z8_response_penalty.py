"""Plot observed smash replies and their Bellman penalties at receiving zone Z8."""
import argparse
import os
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from src.research_paper_figures import BLUE, GRAY, ORANGE, REPO, grid, panel, save, set_style


TOPIC = REPO / '14_stamina_policy_integration'


def render(out):
    frame = pd.read_csv(TOPIC / 'results/response_penalty_values.csv')
    data = frame.loc[frame.receive_zone.eq(8) & frame.response_shot.eq('smash')].set_index('incoming_shot')
    labels = [('smash', 'Smash', ORANGE, 's'), ('high_clear', 'High clear', BLUE, 'o'),
              ('*', 'All incoming shots', GRAY, 'D')]
    set_style()
    fig, (counts, cost) = plt.subplots(1, 2, figsize=(7.05, 2.8), layout='constrained')
    for y, (key, _, color, marker) in enumerate(labels):
        row = data.loc[key]
        observed = 100 * row.observed_count / row.observed_total
        counts.hlines(y, 0, observed, color=color, lw=1.8)
        counts.scatter(observed, y, color=color, marker=marker, s=32, clip_on=False, zorder=3)
        counts.annotate(f'{row.observed_count:,}/{row.observed_total:,}', (observed, y),
                        xytext=(5, 0), textcoords='offset points', va='center', fontsize=8)
        cost.plot([1, 2, 4], row[['penalty_low', 'penalty_middle', 'penalty_high']].astype(float),
                  color=color, marker=marker, lw=1.6, markersize=5)
    counts.set(yticks=range(3), yticklabels=[item[1] for item in labels], ylim=(2.5, -.5),
               xlim=(0, 52), xticks=np.arange(0, 51, 10), xlabel='Observed smash replies (%)')
    cost.set(xticks=[1, 2, 4], xticklabels=['Low', 'Middle', 'High'],
             ylim=(-.015, .425), yticks=np.arange(0, .41, .1),
             xlabel='Penalty strength', ylabel='Penalty (reward units)')
    panel(counts, 'a', 'Smash replies at Z8')
    panel(cost, 'b', 'Penalty for a smash reply')
    grid(counts, 'x')
    grid(cost)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, 'z8_response_penalty')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=TOPIC / 'results/figures/z8_response_penalty')
    # Keep the vector PDF reproducible when only the render time changes.
    os.environ.setdefault('SOURCE_DATE_EPOCH', '0')
    render(parser.parse_args().out)
