"""Render manuscript figures from hash-verified research tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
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
    fig, (origin, ax) = plt.subplots(1, 2, sharey=True, figsize=(6.25, 2.9),
                                     width_ratios=(1, 7), layout='constrained')
    rng = np.random.default_rng(42)
    bounds = []
    for y, row in enumerate(summary.itertuples(index=False)):
        group = cases[(cases.model == row.model) & (cases.percentile == row.percentile) & (cases.replicate >= 0)]
        draws = group.groupby('replicate').difference.mean() * 100
        bounds.extend([draws.min(), draws.max(), row.low*100, row.high*100])
        color = BLUE if row.model == 'M0_v2' else TEAL
        ax.scatter(draws, y+rng.uniform(-.1, .1, len(draws)), s=8, color=color, alpha=.2, edgecolor='none')
        ax.hlines(y, row.low*100, row.high*100, linewidth=1.45, color=color)
        ax.scatter(row.median*100, y, s=34, color=color, edgecolor='white', linewidth=.5, zorder=3)
    lo, hi = min(bounds), max(bounds)
    margin = max(.35, .05*(hi-lo))
    if lo - margin <= 1:
        raise ValueError('The broken-axis view must retain every draw and interval beyond its zero panel')
    origin.set(xlim=(-.65, 1), xticks=[0], yticks=np.arange(len(summary)),
               yticklabels=[f'{MODEL_TITLE[m]}  |  P{p}' for m, p in zip(summary.model, summary.percentile)])
    origin.axvline(0, color=GRAY, linewidth=.85, linestyle='--')
    ax.set(xlim=(lo-margin, hi+margin))
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', left=False, labelleft=False)
    for side, x in ((origin, 1), (ax, 0)):
        # Same physical width on each panel despite their different width ratios.
        width = .10 if x else .10/7
        t = np.linspace(-1, 1, 30)
        side.plot(x + width*t, .017*np.sin(np.pi*t), transform=side.transAxes,
                  color=INK, linewidth=1, clip_on=False, zorder=5)
    fig.suptitle('Policy gap after match resampling')
    fig.supxlabel('Bellman minus CQL (percentage points)', fontsize=9)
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


def draw_court(ax, highlights=None, dimensions=False, numbers=True):
    highlights = highlights or {}
    width, length = 5.18, 6.7
    edges = np.array([0, 1, 3, 5, 6])/6
    for y in range(4):
        for x in range(4):
            zone = y*4+x+1
            face, label_color = highlights.get(zone, ('#F1F5F9', INK))
            patch = Rectangle((width*edges[x], length*edges[y]), width*np.diff(edges)[x], length*np.diff(edges)[y],
                              facecolor=face, edgecolor=BLUE, linewidth=.7)
            ax.add_patch(patch)
            if numbers or zone in highlights:
                ax.text(*patch.get_center(), f'Z{zone}', ha='center', va='center', color=label_color, fontsize=8)
    ax.plot([0, width], [length, length], color=INK, linewidth=1.25)
    ax.text(width/2, length+.16, 'Net', ha='center', va='bottom')
    ax.text(width/2, -.16, 'Baseline', ha='center', va='top')
    if dimensions:
        ax.annotate('', (0, -.85), (width, -.85), arrowprops={'arrowstyle':'<->', 'lw':.7})
        ax.text(width/2, -1.04, '5.18 m', ha='center', va='top', fontsize=8)
        ax.annotate('', (-.43, 0), (-.43, length), arrowprops={'arrowstyle':'<->', 'lw':.7})
        ax.text(-.62, length/2, '6.70 m', rotation=90, ha='right', va='center', fontsize=8)
    ax.set(xlim=(-1 if dimensions else -.22, width+.28),
           ylim=(-1.42 if dimensions else -.62, length+.62), aspect='equal')
    ax.axis('off')


def rally_state():
    fig, axs = plt.subplots(1, 2, figsize=(7.05, 3.3), width_ratios=(1, 1.55), layout='constrained')
    draw_court(axs[0], dimensions=True)
    panel(axs[0], 'a', 'Singles half-court zones')
    ax = axs[1]
    ax.axis('off')
    ax.set(xlim=(0, 1), ylim=(0, 1))
    panel(ax, 'b', 'State update')
    for y, label, turn, symbols in (
        (.75, 'Before shot t', 'A to play', (r'$z_{t-3}$', r'$z_{t-2}$', r'$z_{t-1}$')),
        (.23, 'Before shot t + 1', 'B to play', (r'$z_{t-2}$', r'$z_{t-1}$', r'$z_t$')),
    ):
        ax.text(.04, y+.13, label, weight='medium')
        ax.text(.96, y+.13, turn, color=BLUE, ha='right')
        for j, symbol in enumerate(symbols):
            left = .045 + .32*j
            face = '#D8E9E5' if y < .5 and j == 2 else '#EAF0F7'
            ax.add_patch(Rectangle((left, y-.055), .26, .115, facecolor=face,
                                   edgecolor='none'))
            ax.text(left+.13, y, symbol, ha='center', va='center', fontsize=11)
    ax.annotate('', (.15, .37), (.15, .66), arrowprops={'arrowstyle':'->', 'lw':.95, 'color':BLUE})
    ax.text(.18, .51, 'Continues', va='center', color=BLUE)
    ax.annotate('', (.47, .49), (.47, .67),
                arrowprops={'arrowstyle':'->', 'lw':.85, 'color':ORANGE})
    ax.text(.50, .54, 'Ends: A wins or loses', ha='left', va='center', color=ORANGE)
    return fig


def cost_accounting():
    fig, ax = plt.subplots(figsize=(7.05, 2.35), layout='constrained')
    ax.set(xlim=(-.6, 3.5), ylim=(-.85, 1))
    ax.axis('off')
    ax.set_title('Rally cost accounting', loc='left')
    ax.plot([0, 3], [.12, .12], color=GRAY, lw=1.2)
    for index in range(4):
        color = TEAL if index == 3 else BLUE
        ax.scatter(index, .12, color=color, s=124, zorder=3)
        ax.text(index, .12, str(index+1), color='white', ha='center', va='center', weight='bold')
        ax.text(index, .65, 'First decision' if index == 3 else f'Shot {index+1}',
                ha='center', weight='bold' if index == 3 else 'normal', color=color)
        if index < 3:
            ax.text(index, .43, 'Shot cost', ha='center', fontsize=8)
            ax.annotate('', (index+.87, -.22), (index+.13, -.22),
                        arrowprops={'arrowstyle':'<->', 'lw':.75, 'color':BLUE})
            ax.text(index+.5, -.41, 'Both players move', ha='center', fontsize=8)
    ax.text(1.5, -.73, 'Remaining budget at shot 4 = starting budget − cost of shots 1–3 and intervening movement',
            ha='center', fontsize=8.5)
    return fig


def path_error(metrics):
    fig, axs = subplots(height=2.75)
    ax = axs[0]
    ax.axis('off')
    ax.set(xlim=(-.1, 1.04), ylim=(-.03, .84))
    panel(ax, 'a', 'Straight and traveled paths')
    x = np.array([.02, .12, .27, .42, .55, .71, .89])
    y = np.array([.12, .39, .51, .56, .43, .42, .22])
    ax.plot(x, y, color=BLUE, linewidth=1.75)
    ax.plot(x[[0, -1]], y[[0, -1]], '--', color=GRAY, linewidth=1.15)
    ax.scatter(x[[0, -1]], y[[0, -1]], color=INK, s=24, zorder=3)
    ax.text(x[0], .025, 'Start', ha='center')
    ax.text(x[-1], .115, 'End', ha='center')
    ax.text(.46, .68, 'Traveled path, $L$', ha='center', color=BLUE)
    ax.text(.44, .12, 'Straight distance, $d$', ha='center')
    ax = axs[1]
    base = metrics.loc[metrics.model_id.eq('straight_ridge_0.0')].squeeze(axis=0)
    selected = metrics.loc[metrics.selected].squeeze(axis=0)
    for i, (label, key) in enumerate((('MAE', 'mae'), ('RMSE', 'rmse'))):
        ax.hlines(i, selected[key], base[key], color=GRAY, linewidth=1)
        ax.scatter(base[key], i, color=GRAY, marker='s', label='Straight distance' if i == 0 else None, s=34)
        ax.scatter(selected[key], i, color=BLUE, label='Selected model' if i == 0 else None, s=34)
    ax.set(yticks=[0, 1], yticklabels=['MAE', 'RMSE'], xlim=(0, .77), ylim=(1.55, -.55),
           xlabel='Error (m)')
    ax.legend(loc='lower left', fontsize=8)
    grid(ax, 'x')
    panel(ax, 'b', 'Held-out path length error')
    return fig


def budget_gap_grid(frame, model):
    data = frame[(frame.model == model) & (frame.cohort == 'domain') & (frame.environment == 'C')
                 & (frame.policy == 'bellman53') & (frame.comparator == 'updated_mean')]
    own = np.where(data.focal.eq('A'), data.qa, data.qb)
    other = np.where(data.focal.eq('A'), data.qb, data.qa)
    if not data.focal.isin(['A', 'B']).all() or len(data) != 32:
        raise ValueError(f'Expected 32 focal-turn comparisons for {model}')
    pairs = data.assign(own=own, other=other)
    if len(pairs.groupby(['own', 'other'])) != 16 or not pairs.groupby(['own', 'other']).focal.nunique().eq(2).all():
        raise ValueError(f'Unbalanced budget comparisons for {model}')
    return 100*pairs.pivot_table(index='other', columns='own', values='difference').sort_index(ascending=False)


def budget_gap(frame):
    fig, axs = subplots(height=3.3)
    values = [budget_gap_grid(frame, model) for model in MODELS]
    maximum = max(5, 5*np.ceil(max(v.max().max() for v in values)/5))
    minimum = min(0, 5*np.floor(min(v.min().min() for v in values)/5))
    for j, (model, data, ax) in enumerate(zip(MODELS, values, axs)):
        img = ax.imshow(data, cmap='Blues', vmin=minimum, vmax=maximum)
        for (row, col), value in np.ndenumerate(data.values):
            if data.index[row] == data.columns[col]:
                ax.add_patch(Rectangle((col-.48, row-.48), .96, .96, fill=False, lw=.8, edgecolor=INK))
            ax.text(col, row, f'{value:.1f}', ha='center', va='center',
                    color='white' if value > .62*maximum else INK)
        ax.set(xticks=range(4), yticks=range(4),
               xticklabels=[f'P{x}' for x in data.columns],
               yticklabels=[f'P{x}' for x in data.index] if j == 0 else [],
               xlabel='Focal player budget', ylabel='Opponent budget' if j == 0 else '')
        ax.tick_params(length=0)
        panel(ax, 'ab'[j], MODEL_TITLE[model])
    fig.colorbar(img, ax=axs, fraction=.05, shrink=.87, label='Bellman minus CQL (pp)')
    return fig


def rally_example(recommendations, scores):
    example = recommendations[recommendations.model.eq('M0_v2')].iloc[0]
    values = scores[scores.model.eq('M0_v2') & scores.rally_id.eq(example.rally_id)]
    names = [example.old_action, example.new_action]
    actions = values.set_index('action').loc[names]
    zones = [int(name.rsplit(' Z', 1)[1]) for name in names]
    colors = [ORANGE, BLUE]
    fig, axs = plt.subplots(1, 2, figsize=(7.05, 3), width_ratios=(1, 1.5), layout='constrained')
    draw_court(axs[0], dict(zip(zones, [(color, 'white') for color in colors])), numbers=False)
    panel(axs[0], 'a', 'Fourth-shot targets')
    axs[1].barh(['Defensive shot Z'+str(zones[0]), 'Smash Z'+str(zones[1])],
                actions.stamina_value*100, color=colors, height=.44)
    for y, value in enumerate(actions.stamina_value*100):
        axs[1].text(value+1.3, y, f'{value:.1f}', va='center', fontsize=8)
    axs[1].set(xlim=(0, 100), ylim=(1.58, -.7), xlabel='Model win value (%)')
    panel(axs[1], 'b', 'Value in the same state')
    grid(axs[1], 'x')
    fig.suptitle(f'History {example.history}   |   Remaining budget (J/kg): A {example.remaining_A:.2f}, B {example.remaining_B:.2f}',
                 fontsize=9)
    return fig


def load_by_shot(frame):
    fig, axs = subplots(height=2.85)
    for j, (model, ax) in enumerate(zip(MODELS, axs)):
        for player, color in [('A', BLUE), ('B', ORANGE)]:
            sub = frame[(frame.model_id == model) & (frame.player == player) & frame.stroke_no.between(1, 20)]
            ax.plot(sub.stroke_no, sub['median'], color=color, linewidth=1.4, label=f'Player {player}')
            ax.fill_between(sub.stroke_no, sub.p25, sub.p75, color=color, alpha=.11, linewidth=0)
        ax.axvline(4, color=GRAY, linestyle='--', lw=.8)
        ax.set(xticks=[1, 4, 8, 12, 16, 20], xlabel='Shot number',
               ylabel='Cost before shot (J/kg)' if j == 0 else '')
        grid(ax)
        panel(ax, 'ab'[j], MODEL_TITLE[model])
    axs[0].legend()
    axs[0].set_ylim(0, max(ax.get_ylim()[1] for ax in axs))
    axs[1].set_ylim(axs[0].get_ylim())
    return fig


def conditional_response(frame):
    fig, axs = subplots(height=3.05)
    subset = frame[frame.model.eq('M0_v2')]
    for j, (varying, title, ax) in enumerate(zip(('self', 'opp'),
                                               ('Hitter load', 'Opponent load'), axs)):
        for color, (shot, rows) in zip(plt.cm.tab10.colors, subset[subset.varying.eq(varying)].groupby('shot_type')):
            ax.plot(rows.load, 100*rows.terminal_win_conditioned, color=color, lw=1.1,
                    label=shot.replace('_', ' ').capitalize())
        ax.set(ylim=(0, 100), xlabel='Accumulated cost (J/kg)',
               ylabel='Hitter win given rally end (%)' if j == 0 else '')
        grid(ax)
        panel(ax, 'ab'[j], title)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc='outside lower center', fontsize=7.5)
    return fig


def manuscript_tables(out, validation, ledger, inputs):
    population = table(validation, 'populations.csv', inputs)
    membership = table(validation, 'ledger_membership.csv', inputs)
    entries = membership[(membership.model == MODELS[0]) & (membership.entry_status == 'candidate')]
    budget = table(ledger, 'ledger_budget_table.csv', inputs).query("definition == 'hybrid'")
    scores = table(validation, 'heldout_scores.csv', inputs)
    comparison = table(validation, 'comparison_recheck.csv', inputs)
    paired = table(COMPARISON, 'stamina_paired_summary.csv', inputs).query(
        "environment == 'C' and cohort == 'domain' and policy == 'bellman53' and comparator == 'updated_mean'"
    ).set_index('model')
    text = ['# Manuscript tables', '', '## Study sample', '',
            '| Stage | Matches | Rallies | Shots |', '|---|---:|---:|---:|']
    for row in population.itertuples():
        label = 'Merged records' if row.split == 'raw' else f'{row.split.capitalize()} after winner check'
        text.append(f'| {label} | {row.matches:,} | {row.rallies:,} | {row.strokes:,} |')
    text += ['', 'Eleven rallies (146 shots) lacked a recorded winner. Fourth-shot candidates by split '
             '(train, validation, test): ' + ', '.join(f'{entries.set_index("split").loc[s, "rallies"]:,}'
             for s in ('train', 'validation', 'test')) + '. The condition-specific analysis also requires '
             'positive remaining budgets and the applicable policy input range.',
             '', '## Starting budgets (J/kg)', '',
             '| Cost model | P25 | P50 | P75 | P90 |', '|---|---:|---:|---:|---:|']
    for model, group in budget.groupby('model_id'):
        values = group.set_index('percentile').loc[[25, 50, 75, 90], 'budget_J_per_kg']
        text.append('| ' + ' | '.join([model, *(f'{v:.2f}' for v in values)]) + ' |')
    text += ['', '## Held-out log loss', '',
             '| Prediction target | Events | Shot frequency | Markov / intercept-only | With load |',
             '|---|---:|---:|---:|---:|']
    for endpoint, label in [('rally_ends', 'Rally ends'), ('next_shot', 'Next shot type'),
                            ('next_zone_given_shot_and_continuation', 'Next zone given a continuing shot'),
                            ('hitter_win_given_end', 'Hitter wins given rally end')]:
        subset = scores[scores.endpoint.eq(endpoint)]
        base = subset[subset.model.eq(MODELS[0])].set_index('estimator')
        key = 'Markov model' if 'Markov model' in base.index else 'Shot intercept'
        load = subset[subset.estimator.eq('Shot intercept and load')]
        cell = ', '.join(f'{MODEL_TITLE[r.model]} {r.log_loss:.4f}' for r in load.itertuples()) or '—'
        row = base.loc['Shot frequency']
        text.append(f'| {label} | {int(row.n):,} | {row.log_loss:.4f} | {base.loc[key,"log_loss"]:.4f} | {cell} |')
    text += ['', '## Model win value in environment C', '',
             '| Cost model | Previous Bellman (%) | Bellman (%) | CQL (%) | Bellman minus CQL [95% MC interval] (pp) |',
             '|---|---:|---:|---:|---:|']
    for row in comparison.itertuples():
        interval = paired.loc[row.model]
        text.append(f'| {row.model} | {100*row.old_bellman:.2f} | {100*row.new_bellman:.2f} | '
                    f'{100*row.cql_mean:.2f} | {100*interval.difference:+.2f} '
                    f'[{100*interval.ci_low:.2f}, {100*interval.ci_high:.2f}] |')
    text += ['', 'Values average 32 common-domain conditions. The paired interval measures simulation error.', '']
    (out / 'manuscript_tables.md').write_text('\n'.join(text), encoding='utf-8')


def recommended_zones(frame):
    fig, axs = plt.subplots(1, 3, figsize=(7.05, 2.8), layout='constrained')
    subset = frame[frame.model.eq('M0_v2') & frame.environment.eq('C') & frame.cohort.eq('domain')]
    edges = np.array([0, 1, 3, 5, 6])/6
    policies = [('behavior', 'Experience'), ('updated_mean', 'CQL'), ('bellman53', 'Bellman')]
    zones = [100*subset[subset.policy.eq(policy)].groupby('zone').share.sum().reindex(range(1, 17), fill_value=0)
             for policy, _ in policies]
    if not np.allclose([values.sum() for values in zones], 100):
        raise ValueError('Recommendation shares must sum to 100%')
    maximum = 5*np.ceil(max(v.max() for v in zones)/5)
    for index, (values, (policy, title), ax) in enumerate(zip(zones, policies, axs)):
        img = ax.pcolormesh(edges*5.18, edges*6.7, values.to_numpy().reshape(4, 4), cmap='Blues',
                            vmin=0, vmax=maximum, edgecolors='white', linewidth=.6)
        ax.set(aspect='equal', xticks=[], yticks=[])
        ax.text(2.59, 6.85, 'Net', ha='center', fontsize=7)
        panel(ax, 'abc'[index], title)
    fig.colorbar(img, ax=axs, fraction=.05, shrink=.84, label='Recommended targets (%)')
    return fig


def run(run_id, validation_id, bootstrap_id, tactics_id):
    out = new_run(run_id)
    root = TOPIC / 'results/runs'
    val, boot, tactics = [root / name for name in (validation_id, bootstrap_id, tactics_id)]
    rally = root / '20261125-stamina-tactical-cases-codex'
    ledger = root / '20261125-opening-cost-ledger-codex'
    distance = REPO / '11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon'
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
        'rally_state': rally_state(),
        'cost_accounting': cost_accounting(),
        'path_error': path_error(table(distance, 'distance_test_metrics.csv', inputs)),
        'budget_gap': budget_gap(table(COMPARISON, 'stamina_paired_cases.csv', inputs)),
        'rally_example': rally_example(table(rally, 'representative_recommendations.csv', inputs),
                                       table(rally, 'representative_action_values.csv', inputs)),
        'cost_by_shot': load_by_shot(table(ledger, 'ledger_load_by_hit.csv', inputs)),
        'conditional_response': conditional_response(table(COMPARISON, 'stamina_fixed_q_response.csv', inputs)),
        'recommended_zones': recommended_zones(table(COMPARISON, 'stamina_recommendations.csv', inputs)),
    }
    for name, fig in plots.items():
        save(fig, out, name)
    manuscript_tables(out, val, ledger, inputs)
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
