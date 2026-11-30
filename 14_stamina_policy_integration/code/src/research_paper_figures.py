"""Render manuscript figures from hash-verified research tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from src.budget_cql_contract import digest
from src.research_validation import COMPARISON, DATA
from src.stamina_environment import REPO, TOPIC
from src.stamina_historical import finish_run, new_run, write_json


INK, BLUE, ORANGE, GRAY, TEAL = '#202735', '#2C5B88', '#B45A34', '#A4AAB4', '#238378'
MODELS = ('M0_v2', 'M3_v2')
MODEL_TITLE = {'M0_v2': 'M0', 'M3_v2': 'M3'}
ESTIMATORS = {'energy': 'Previous Bellman', 'bellman53': 'Bellman', 'CQL': 'CQL'}
GALLERY = 'https://github.com/Dsadd4/AgentFigureGallery/tree/main/examples/plot_type_examples'


def set_style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9,
                         'axes.titlesize': 10, 'axes.titleweight': 'medium', 'axes.titlepad': 7,
                         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .65,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'legend.fontsize': 8, 'pdf.fonttype': 42})


def table(directory, filename, inputs):
    record = directory / 'RUN.json'
    data = json.loads(record.read_text(encoding='utf-8'))
    bound = {Path(x['path']).name: x['sha256'] for x in data['outputs']}
    source = directory / filename
    if data['status'] != 'completed' or digest(source) != bound[filename]:
        raise ValueError(f'Unverified figure input: {source}')
    inputs.extend([record, source])
    return pd.read_csv(source)


def subplots(width=7.05, height=3.1):
    return plt.subplots(1, 2, figsize=(width, height), layout='constrained')


def panel(ax, label, title):
    ax.set_title(title, loc='left')
    ax.text(-.12, 1.07, label, transform=ax.transAxes, ha='left', va='bottom', weight='bold')


def grid(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color='#DDE2E8', linewidth=.6)


def save(fig, out, stem):
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'{stem}.{extension}', dpi=320, bbox_inches='tight', pad_inches=.08, facecolor='white')
    plt.close(fig)


def rally_outcomes(frame):
    fig, axs = subplots(height=3.25)
    fields = ['natural_win', 'opponent_exhaustion', 'both_exhaustion', 'self_exhaustion', 'natural_loss']
    causes = ['Natural win', 'Opponent exhausted', 'Both exhausted', 'Self exhausted', 'Natural loss']
    colors = [BLUE, '#80A6C5', '#D1D4DB', '#E8B098', ORANGE]
    base = frame.copy()
    base['policy'] = base.policy.where(~base.policy.str.startswith('cql53_seed'), 'CQL')
    groups = base.groupby(['model', 'policy'])[fields].mean()
    order = ['bellman53', 'energy', 'CQL']
    for j, (model, ax) in enumerate(zip(MODELS, axs)):
        y = np.arange(len(order))
        left = np.zeros(len(order))
        for field, cause, color in zip(fields, causes, colors):
            values = groups.loc[model].loc[order, field].to_numpy() * 100
            ax.barh(y, values, left=left, height=.53, label=cause, color=color, edgecolor='white', linewidth=.55)
            left += values
        ax.set(xticks=np.arange(0, 101, 25), xlim=(0, 100), xlabel='Share of rallies (%)',
               yticks=y, ylim=(2.6, -.6))
        ax.set_yticklabels([ESTIMATORS[p] for p in order] if j == 0 else [])
        ax.tick_params(axis='y', length=0)
        panel(ax, 'ab'[j], MODEL_TITLE[model])
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc='outside lower center')
    return fig


def match_resampling(cases, summary):
    fig, ax = plt.subplots(figsize=(6.25, 2.9), layout='constrained')
    rng = np.random.default_rng(42)
    for y, row in enumerate(summary.itertuples(index=False)):
        group = cases[(cases.model == row.model) & (cases.percentile == row.percentile) & (cases.replicate >= 0)]
        draws = group.groupby('replicate').difference.mean() * 100
        color = BLUE if row.model == 'M0_v2' else TEAL
        ax.scatter(draws, y+rng.uniform(-.1, .1, len(draws)), s=8, color=color, alpha=.2, edgecolor='none')
        ax.hlines(y, row.low*100, row.high*100, linewidth=1.45, color=color)
        ax.scatter(row.median*100, y, s=34, color=color, edgecolor='white', linewidth=.5, zorder=3)
    ax.axvline(0, color=GRAY, linewidth=.85, linestyle='--')
    ax.set(yticks=np.arange(len(summary)), yticklabels=[f'{MODEL_TITLE[m]}  |  P{p}' for m, p in
                                                     zip(summary.model, summary.percentile)],
           xlabel='Bellman minus CQL (percentage points)', title='Policy gap after match resampling')
    ax.invert_yaxis()
    grid(ax, 'x')
    return fig


def matchups(frame):
    order = ['Experience', 'Bellman', 'CQL']
    fig, axs = subplots(height=3.1)
    values = frame.groupby(['model', 'policy', 'opponent']).model_win_value.mean() * 100
    cmap = LinearSegmentedColormap.from_list('outcomes', ['#AD532F', '#F7F7F5', '#2C5B88'])
    extent = max(10, 5 * int(np.ceil(np.max(np.abs(values - 50)) / 5)))
    norm = TwoSlopeNorm(vmin=50-extent, vcenter=50, vmax=50+extent)
    for j, (model, ax) in enumerate(zip(MODELS, axs)):
        data = values.loc[model].unstack().loc[order, order].to_numpy()
        im = ax.imshow(data, cmap=cmap, norm=norm)
        for (row, col), value in np.ndenumerate(data):
            ax.text(col, row, f'{value:.1f}', va='center', ha='center', color='white' if abs(value-50) > extent*.65 else INK)
        ax.set(xticks=range(3), xticklabels=order, yticks=range(3), yticklabels=order if j == 0 else [],
               xlabel='Opponent policy', ylabel='Focal policy' if j == 0 else '')
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        panel(ax, 'ab'[j], MODEL_TITLE[model])
    fig.colorbar(im, ax=axs, fraction=.05, shrink=.9, label='Model win value (%)')
    return fig


def cost_and_scoring(frame):
    fig, ax = plt.subplots(figsize=(5.65, 3.3), layout='constrained')
    for model, group in frame[frame.nondominated].groupby('model'):
        data = group.sort_values('cost')
        ax.plot(data.cost, data.win*100, marker='o' if model == 'M0_v2' else 's', markersize=4,
                color=BLUE if model == 'M0_v2' else TEAL, linewidth=1.4, label=MODEL_TITLE[model])
    ax.set(xlabel='Mean cost (J/kg)', ylabel='Natural win (%)', title='Scoring and rally cost')
    ax.legend()
    grid(ax)
    return fig


def calibration(frame):
    fig, axs = subplots(height=3.25)
    colors = {'Shot frequency': GRAY, 'Markov model': BLUE, 'Shot intercept': BLUE,
              'Shot intercept and load': ORANGE}
    selected = frame[(frame.model == 'M0_v2') & (frame.n >= 10)]
    for j, (endpoint, title, ax) in enumerate(zip(['rally_ends', 'hitter_win_given_end'],
                                                 ['Rally ends', 'Hitter wins given termination'], axs)):
        ax.plot([0, 1], [0, 1], linestyle='--', linewidth=.85, color=GRAY)
        rows = selected[selected.endpoint == endpoint]
        for name, group in rows.groupby('estimator', sort=False):
            ax.plot(group.predicted, group.observed, color=colors[name], linewidth=1.1, marker='o',
                    markersize=3.3, label=name)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Predicted probability',
               ylabel='Observed frequency' if j == 0 else '')
        ax.legend(loc='upper left', fontsize=7.5)
        panel(ax, 'ab'[j], title)
    return fig


def placement_plot(frame):
    fig, axs = subplots(height=2.85)
    grouped = frame.groupby(['model', 'policy', 'accuracy']).difference_vs_exact.mean().reset_index()
    for j, (model, ax) in enumerate(zip(MODELS, axs)):
        for name, data in grouped[grouped.model == model].groupby('policy'):
            ax.plot(100*data.accuracy, 100*data.difference_vs_exact, marker='o' if name == 'Bellman' else 's',
                    color=BLUE if name == 'Bellman' else ORANGE, label=name, linewidth=1.4, markersize=4.2)
        ax.axhline(0, color=GRAY, linestyle='--', linewidth=.85)
        ax.set(xticks=[100, 90, 80], xlim=(102, 78), xlabel='Target accuracy (%)',
               ylabel='Change in model win value (pp)' if j == 0 else '')
        grid(ax)
        panel(ax, 'ab'[j], MODEL_TITLE[model])
    bounds = [ax.get_ylim() for ax in axs]
    for ax in axs:
        ax.set_ylim(min(lo for lo, hi in bounds), max(hi for lo, hi in bounds))
    axs[0].legend(loc='best')
    return fig


def court_zones():
    fig, ax = plt.subplots(figsize=(3.3, 3.55), layout='constrained')
    width, length = 5.18, 6.7
    edges = np.array([0, 1, 3, 5, 6])/6
    for y in range(4):
        for x in range(4):
            patch = Rectangle((width*edges[x], length*edges[y]), width*np.diff(edges)[x], length*np.diff(edges)[y],
                              facecolor='#EBF1F7' if y % 2 == 0 else '#F7F9FB', edgecolor=BLUE, linewidth=.75)
            ax.add_patch(patch)
            ax.text(*patch.get_center(), f'Z{y*4+x+1}', ha='center', va='center')
    ax.plot([0, width], [length, length], color=INK, linewidth=1.25)
    ax.text(width/2, length+.16, 'Net', ha='center', va='bottom')
    ax.text(width/2, -.16, 'Baseline', ha='center', va='top')
    ax.set(xlim=(-.25, width+.25), ylim=(-.6, length+.65), aspect='equal', title='Singles half-court zones')
    ax.axis('off')
    return fig


def rally_example(paths, recommendations, scores):
    example = recommendations[recommendations.model.eq('M0_v2')].iloc[0]
    shots = paths[paths.model.eq('M0_v2') & paths.policy.eq('stamina_bellman') & paths.kind.eq('recorded')]
    values = scores[scores.model.eq('M0_v2') & scores.rally_id.eq(example.rally_id)]
    display = list(dict.fromkeys([example.new_action, example.old_action, *values.nlargest(3, 'stamina_value').action]))
    actions = values.set_index('action').loc[display].sort_values('stamina_value')
    fig, axs = subplots(height=3.05)
    for player, color in [('A', BLUE), ('B', ORANGE)]:
        axs[0].plot(np.r_[0, shots.hit], np.r_[0, shots[f'D_{player}']], marker='o', color=color,
                    markersize=4, linewidth=1.4, label=f'Player {player}')
    axs[0].set(xticks=[0, 1, 2, 3], xlabel='Recorded hit', ylabel='Cumulative cost (J/kg)')
    axs[0].legend()
    axs[1].barh([name.replace('_', ' ').capitalize().replace(' z', ' Z') for name in actions.index],
                actions.stamina_value*100, color=[BLUE if name == example.new_action else GRAY for name in actions.index],
                height=.55)
    axs[1].set(xlabel='Model win value (%)')
    grid(axs[0])
    grid(axs[1], 'x')
    panel(axs[0], 'a', 'First three hits')
    panel(axs[1], 'b', 'Fourth-shot options')
    return fig


def run(run_id, validation_id, bootstrap_id, tactics_id):
    out = new_run(run_id)
    root = TOPIC / 'results/runs'
    val, boot, tactics = [root / name for name in (validation_id, bootstrap_id, tactics_id)]
    rally = root / '20261125-stamina-tactical-cases-codex'
    inputs = [DATA.parent / 'code/scripts/build_processed_dataset.py']
    set_style()
    plots = {
        'rally_outcomes': rally_outcomes(table(COMPARISON, 'stamina_bellman_matched_summary.csv', inputs)),
        'match_resampling': match_resampling(table(boot, 'bootstrap_cases.csv', inputs),
                                            table(boot, 'bootstrap_summary.csv', inputs)),
        'policy_matchups': matchups(table(tactics, 'cross_play.csv', inputs)),
        'scoring_and_cost': cost_and_scoring(table(tactics, 'cost_win_frontier.csv', inputs)),
        'forecast_calibration': calibration(table(val, 'calibration.csv', inputs)),
        'placement_sensitivity': placement_plot(table(tactics, 'shot_placement.csv', inputs)),
        'court_zones': court_zones(),
        'rally_example': rally_example(table(rally, 'representative_paths.csv', inputs),
                                       table(rally, 'representative_recommendations.csv', inputs),
                                       table(rally, 'representative_action_values.csv', inputs)),
    }
    for name, fig in plots.items():
        save(fig, out, name)
    write_json(out / 'config.json', dict(style_reference=GALLERY, dpi=320, file_types=['png', 'pdf'],
                                        validation=validation_id, bootstrap=bootstrap_id, tactics=tactics_id,
                                        matplotlib=matplotlib.__version__))
    finish_run(out, f'python run.py exec -m src.research_paper_figures --run-id {run_id} '
                    f'--validation {validation_id} --bootstrap {bootstrap_id} --tactics {tactics_id}', 42,
               inputs, [TOPIC / 'code/src/research_paper_figures.py'], dict(figures=list(plots)),
               'All panels use archived recorded or model results as described in the figure captions. '
               'Plate images and video stills are referenced by the captions and are not simulation outputs.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--validation', required=True)
    p.add_argument('--bootstrap', required=True)
    p.add_argument('--tactics', required=True)
    a = p.parse_args()
    run(a.run_id, a.validation, a.bootstrap, a.tactics)
