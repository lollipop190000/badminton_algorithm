"""Show empirical reply frequencies and held-out loss of the two-zone opponent."""
import argparse
import json
import os
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from src.research_paper_figures import BLUE, INK, TEAL, REPO, grid, panel, save, set_style


TOPIC = REPO / '03_cql_v2_policy'
RUN = TOPIC / 'results/runs/20261208-two-zone-opponent-response'


def render(out):
    with np.load(RUN / 'opponent_response.npz', allow_pickle=False) as profile:
        counts = profile['shot_counts'].sum(axis=0)
        labels = [s.replace('_shot', '').replace('_', ' ').capitalize() for s in profile['shot_labels']]
    shares = 100 * counts / counts.sum(axis=1, keepdims=True)
    stats = json.loads((RUN / 'validation.json').read_text(encoding='utf-8'))
    curves = stats['models']['reply_shot']
    set_style()
    fig, (matrix, loss) = plt.subplots(1, 2, figsize=(7.05, 3.55), layout='constrained',
                                        gridspec_kw={'width_ratios': [1.35, 1]})
    cmap = LinearSegmentedColormap.from_list('response', ['#ffffff', '#83bcb5', '#105d56'])
    edges = np.arange(len(labels) + 1) - .5
    heat = matrix.pcolormesh(edges, edges, shares, vmin=0, vmax=100, cmap=cmap)
    matrix.set(aspect='equal', ylim=(edges[-1], edges[0]))
    for y, row in enumerate(shares):
        x = int(row.argmax())
        matrix.text(x, y, f'{row[x]:.0f}', ha='center', va='center',
                    color='white' if row[x] > 60 else INK, fontsize=7)
    matrix.set(xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels,
               xlabel='Reply shot', ylabel='Incoming shot')
    matrix.set_xticks(range(len(labels)), labels, rotation=45, ha='right', rotation_mode='anchor')
    matrix.tick_params(length=0, labelsize=7)
    bar = fig.colorbar(heat, ax=matrix, orientation='horizontal', shrink=.85, pad=.04,
                       ticks=[0, 25, 50, 75, 100], label='Share of replies in each row (%)')
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor('face')
    for key, name, color, marker in [('zones_only', 'Zones only', BLUE, 's'),
                                     ('incoming_shot_and_zones', 'Incoming shot + zones', TEAL, 'o')]:
        depth = [1, 2, 3]
        values = [curves[key][str(d)]['test_nll'] for d in depth]
        loss.plot(depth, values, marker=marker, linestyle='--' if key == 'zones_only' else '-',
                  color=color, label=name, lw=1.6, markersize=5)
        i = 2 if key == 'zones_only' else 1
        loss.annotate(f'{values[i]:.3f}', (depth[i], values[i]), xytext=(0, 8),
                      textcoords='offset points', ha='center', fontsize=8, color=color)
    loss.set(xticks=[1, 2, 3], xlim=(.82, 3.18), ylim=(1., 1.36),
             xlabel='Number of recent landing zones', ylabel='Mean log loss (nats)')
    loss.legend(loc='center right', fontsize=7.5)
    grid(loss)
    panel(matrix, 'a', 'Replies in training matches')
    panel(loss, 'b', 'Test-match prediction')
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, 'two_zone_response')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=TOPIC / 'results/figures/two_zone_response')
    # Keep the vector PDF reproducible when only the render time changes.
    os.environ.setdefault('SOURCE_DATE_EPOCH', '0')
    render(parser.parse_args().out)
