"""Verify the saved runs and render the comparison figure from their tables."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import (REPO, ROOT, RUNTIME, SEED, action_values, as_stationary, baseline_events,
                 build_environments, condition_markov, fit_baseline, hash_file,
                 heldout_environment, match_interval, select)


def verify_run(path):
    manifest = json.loads((path / 'RUN.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'completed'
    if manifest.get('schema_version') == 1:
        for record in manifest['outputs']:
            assert hash_file(path / record['path']) == record['sha256'], record['path']
        source = json.loads((path / 'source_run.json').read_text(encoding='utf-8'))
        for name, expected in source['outputs'].items():
            assert hash_file(path / name) == expected, name
        return len(source['outputs']), len(source['inputs'])
    for name, expected in manifest['outputs'].items():
        assert hash_file(path / name) == expected, name
    for name, expected in manifest['inputs'].items():
        assert hash_file(ROOT / name.replace('\\', '/')) == expected, name
    return len(manifest['outputs']), len(manifest['inputs'])


def support_summary(actions):
    rows = []
    filtered = actions.loc[actions.evaluation.eq('test_Q')]
    for (model, slope, percentile), group in filtered.groupby(['model', 'slope', 'percentile']):
        both = group.hard_count.gt(0) & group.natural_count.gt(0)
        different = group.hard_action.ne(group.natural_action)
        for name, condition in [('both_observed', both), ('different_both_observed', both & different)]:
            subset = group.loc[condition].assign(delta=lambda f: f.natural_win - f.hard_win)
            lo, hi = match_interval(subset, 'delta') if subset.match_id.nunique() > 1 else (np.nan, np.nan)
            rows.append(dict(model=model, slope=slope, percentile=percentile, support=name,
                             entries=len(subset), matches=subset.match_id.nunique(),
                             mean=subset.delta.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def movement_summary(actions):
    """Remove the per-hit shot charge from each expected cost before solving."""
    events = baseline_events(pd.read_csv(REPO / '01_data_16zone/results/splits/test.csv'), 'test')
    rows = []
    for model_id, group in actions.loc[actions.slope.eq('C0') & actions.evaluation.eq('test_Q')].groupby('model'):
        system, _, env, parts = build_environments(RUNTIME, model_id)
        kernel = env['C0']
        base = system.transition.baseline
        heldout = condition_markov(fit_baseline(events, base.order, base.alphas, base.tau, 'test').probability)
        model = as_stationary(heldout_environment(kernel, parts, heldout))
        train = as_stationary(kernel)
        policy = select(kernel, np.arange(4096), action_values(train, train.win))
        own_movement = model.a - np.repeat(kernel.costs.terminal_a, 16, axis=-1)
        other_movement = model.b - np.repeat(kernel.costs.terminal_b, 16, axis=-1)
        # Published float32 charges can differ by one rounding unit.
        if min(own_movement.min(), other_movement.min()) < -1e-5:
            raise ValueError('The continuing ledger charge was smaller than the terminal shot charge')
        scores = {'own': action_values(model, own_movement, policy),
                  'other': action_values(model, other_movement, policy)}
        for percentile, part in group.groupby('percentile'):
            ix = part.state_i.to_numpy(int)
            row = dict(model=model_id, percentile=percentile, entries=len(part))
            for label, score in scores.items():
                hard = score[ix, part.hard_action.to_numpy(int)]
                natural = score[ix, part.natural_action.to_numpy(int)]
                row[f'hard_{label}'] = hard.mean()
                row[f'natural_{label}'] = natural.mean()
                row[f'delta_{label}'] = (natural - hard).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def figure(summary, frontier, path):
    font = Path('C:/Windows/Fonts/malgun.ttf')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False, 'font.size': 11})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.8), layout='constrained')
    p = np.arange(3)
    colors = {'M0_v2': '#145c79', 'M3_v2': '#b45932'}
    chosen = summary.loc[summary.evaluation.eq('test_Q') & summary.stratum.eq('all')]
    for j, (model, color) in enumerate(colors.items()):
        for k, (slope, marker, label) in enumerate([('C0', 'o', '부하 계수 0'), ('C', 'D', '부하 계수 적용')]):
            data = chosen.loc[chosen.model.eq(model) & chosen.slope.eq(slope)].sort_values('percentile')
            diff = 100 * data.delta_win.to_numpy()
            bounds = 100 * np.vstack([data.win_lo, data.win_hi])
            left.errorbar(p + (2*j+k-1.5)*.13, diff, yerr=np.abs(bounds - diff),
                          fmt=marker, capsize=3, color=color, label=f'{model} · {label}')
        curve = frontier.loc[frontier.model.eq(model) & frontier.evaluation.eq('test_Q')]
        right.plot(curve.own_cost, 100 * curve.win, '-o', markersize=3.5, color=color, label=model)
        baseline = curve.loc[curve.weight.eq(0.)].iloc[0]
        right.scatter([baseline.own_cost], [100 * baseline.win], marker='s', s=52, color=color, zorder=4)
    left.set_xticks(p, ['p25', 'p50', 'p90'])
    left.axhline(0, color='#838b8e', linewidth=.8)
    left.set(xlabel='기존 모형의 동등 예산', ylabel='자연 승리확률 차이 (%p)',
             title='소진 규칙을 뺀 첫 타구의 가치')
    right.set(xlabel='랠리당 자기 추정 운동 비용 (J/kg)', ylabel='모형 자연 승리확률 (%)',
              title='자기 비용 가중치에 따른 고정 정책 평가')
    for ax in (left, right):
        ax.grid(axis='y', color='#e2e6e7', linewidth=.75)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle('ShuttleSet 보존 시험 15경기로 추정한 평가 환경', fontsize=14)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_summary(main, late, logged, out):
    hashed = {p.name: verify_run(p) for p in (main, late, logged)}
    actions = pd.read_parquet(main / 'first_actions.parquet')
    summary = pd.read_csv(main / 'summary.csv')
    frontier = pd.read_csv(main / 'cost_frontier.csv')
    for key, g in actions.groupby(['model', 'slope', 'percentile']):
        train, test = g.loc[g.evaluation.eq('train_Q')], g.loc[g.evaluation.eq('test_Q')]
        for col in ['match_id', 'set_id', 'rally_id', 'hard_action', 'natural_action']:
            np.testing.assert_array_equal(train[col], test[col], err_msg=str(key))
        identical = g.hard_action.eq(g.natural_action)
        for metric in ('win', 'own_cost', 'other_cost'):
            np.testing.assert_array_equal(g.loc[identical, f'hard_{metric}'], g.loc[identical, f'natural_{metric}'])
        for metric in ('win',):
            assert g[f'hard_{metric}'].between(0, 1).all() and g[f'natural_{metric}'].between(0, 1).all()
    for _, group in frontier.loc[frontier.evaluation.eq('train_Q')].groupby('model'):
        assert group.delta_win.le(1e-8).all(), 'Training win-only policy was not optimal'
    support_summary(actions).to_csv(out / 'support_sensitivity.csv', index=False)
    movement_summary(actions).to_csv(out / 'movement_only.csv', index=False)
    figure(summary, frontier, out / 'comparison.png')
    files = sorted(out.iterdir())
    (out / 'RUN.json').write_text(json.dumps(dict(status='completed', run_id=out.name, seed=SEED,
          verified_inputs_outputs=hashed, saved_action_pairs=len(actions),
          inputs={str(p.relative_to(ROOT)): hash_file(p)
                  for p in (main/'RUN.json', late/'RUN.json', logged/'RUN.json', Path(__file__))},
          outputs={p.name: hash_file(p) for p in files}), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('main', type=Path)
    parser.add_argument('late', type=Path)
    parser.add_argument('logged', type=Path)
    parser.add_argument('run_id')
    args = parser.parse_args()
    if not args.run_id.replace('-', '').replace('_', '').isalnum():
        parser.error('Provide a unique alphanumeric run ID, with optional dashes and underscores')
    out = ROOT / '14_stamina_policy_integration/results/runs' / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    write_summary(args.main.resolve(), args.late.resolve(), args.logged.resolve(), out)
