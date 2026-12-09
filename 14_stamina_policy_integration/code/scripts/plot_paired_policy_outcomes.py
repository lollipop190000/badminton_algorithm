"""Plot paired policy returns, Monte Carlo intervals and causes from the p50 run."""
import argparse
import json
import os
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from src.research_paper_figures import BLUE, INK, ORANGE, REPO, grid, panel, save, set_style


TOPIC = REPO / '14_stamina_policy_integration'
RUN = TOPIC / 'results/runs/20261209-pr41-p50-paired-rallies'


def render(out):
    set_style()
    fig = plt.figure(figsize=(7.05, 4.6), layout='constrained')
    layout = fig.add_gridspec(2, 2, height_ratios=[1, 1.25])
    score, gap, ending = fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1]), fig.add_subplot(layout[1, :])
    columns = ['natural_win', 'opponent_exhaustion', 'both_exhaustion', 'self_exhaustion', 'natural_loss']
    colors = [BLUE, '#86afcc', '#c7cbd1', '#e9b497', ORANGE]
    labels = ['Shot win', 'Opponent exhausted', 'Both exhausted', 'Self exhausted', 'Shot loss']
    rows, names = [], []
    for i, model in enumerate(['M0', 'M3']):
        run = RUN / f'{model}_v2'
        summary = pd.read_csv(run / 'summary.csv').set_index('strategy')
        pair = json.loads((run / 'paired.json').read_text(encoding='utf-8'))
        conditions = pd.read_csv(run / 'conditions.csv')
        bell, cql = 100 * summary.loc[['Bellman high incoming', 'CQL 53'], 'win_value'].to_numpy()
        center = 100 * pair['win_value_difference']
        low, high = 100 * np.asarray(pair['mc_ci_95'])
        np.testing.assert_allclose(bell - cql, center)
        score.hlines(i, cql, bell, color='#aeb5bc', lw=1.4)
        for x, name, color, marker in [(cql, 'CQL (53)', ORANGE, 's'), (bell, 'Bellman', BLUE, 'o')]:
            score.scatter(x, i, color=color, marker=marker, label=name if i == 0 else None, zorder=3)
            score.annotate(f'{x:.2f}', (x, i), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)
        gap.errorbar(center, i, xerr=[[center-low], [high-center]], fmt='o', color=INK, capsize=4)
        gap.annotate(f'{center:.2f} [{low:.2f}, {high:.2f}]', (center, i), xytext=(0, 8),
                     textcoords='offset points', ha='center', fontsize=8)
        for name, mask in [('Bellman', conditions.policy.eq('incoming')),
                           ('CQL (53)', conditions.policy.str.startswith('cql53_seed'))]:
            rates = np.average(conditions.loc[mask, columns], weights=conditions.loc[mask, 'samples'], axis=0)
            np.testing.assert_allclose(rates.sum(), 1.)
            rows.append(100 * rates)
            names.append(f'{model}  {name}')
    for ax in [score, gap]:
        ax.set(yticks=[0, 1], yticklabels=['M0', 'M3'], ylim=(1.6, -.6))
        grid(ax, 'x')
    score.set(xlim=(30, 85), xticks=range(30, 81, 10), xlabel='Mean payoff (×100)')
    score.legend(loc='lower center', ncol=2, fontsize=7.5, handletextpad=.3)
    gap.set(xlim=(26.5, 29.3), xticks=[27, 28, 29], xlabel='Bellman − CQL (percentage points)')
    left = np.zeros(len(rows))
    for values, label, color in zip(np.array(rows).T, labels, colors, strict=True):
        ending.barh(range(len(rows)), values, left=left, height=.68, color=color, label=label,
                    edgecolor='white', linewidth=.55)
        left += values
    ending.set(xlim=(0, 100), xticks=range(0, 101, 25), yticks=range(len(names)), yticklabels=names,
               ylim=(3.6, -.6), xlabel='Share of simulated rallies (%)')
    ending.legend(loc='upper center', bbox_to_anchor=(.5, -.38), ncol=5, fontsize=7,
                  handlelength=1.2, columnspacing=1.)
    panel(score, 'a', 'Policy payoff')
    panel(gap, 'b', 'Paired difference (95% MC interval)')
    ending.set_title('How rallies ended', loc='left')
    ending.text(-.055, 1.07, 'c', transform=ending.transAxes, weight='bold', va='bottom')
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, 'paired_policy_outcomes')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=TOPIC / 'results/figures/paired_policy_outcomes')
    # Keep the vector PDF reproducible when only the render time changes.
    os.environ.setdefault('SOURCE_DATE_EPOCH', '0')
    render(parser.parse_args().out)
