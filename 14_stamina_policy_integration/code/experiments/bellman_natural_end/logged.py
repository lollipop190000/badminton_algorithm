"""One-decision shot-only diagnostic using held-out natural rally winners."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd


def score_policy(winner, logged, recommended, propensity, q, clip=np.inf):
    row = np.arange(len(winner))
    direct = q[row, recommended]
    weight = np.minimum((logged == recommended) / propensity[row, logged], clip)
    return dict(direct=direct, weight=weight, dr=direct + weight * (winner - q[row, logged]))


def behavior_shot_values(model):
    expected_win = (model.joint * model.win).sum(axis=-1)
    continuation = (model.joint * model.cont).reshape(2, 4096, 8, 16).sum(axis=2)
    following = model.follow_zone
    a = np.zeros(4096)
    for _ in range(10000):
        b = expected_win[0] + (continuation[0] * a[following]).sum(axis=1)
        updated = expected_win[1] + (continuation[1] * b[following]).sum(axis=1)
        if np.max(np.abs(updated - a)) < 1e-11:
            break
        a = updated
    else:
        raise RuntimeError('Behavior value did not converge')
    q = (model.win[1] + model.cont[1] * b[model.follow]).reshape(4096, 8, 16)
    actions = model.joint[1].reshape(4096, 8, 16)
    return (q * actions).sum(axis=-1) / actions.sum(axis=-1)


def ess(weights):
    squared = (weights ** 2).sum()
    return weights.sum() ** 2 / squared if squared else 0.


def run_logged(main, out):
    from run import (FROZEN_DATASETS, MID_RALLY_ACTIONS, REPO, ROOT, RUNTIME, SEED,
                     as_stationary, build_environments, hash_file, load_ledger, match_interval, source_files)

    recommendations = main / 'first_actions.parquet'
    manifest = json.loads((main / 'RUN.json').read_text(encoding='utf-8'))
    outputs = manifest['outputs']
    if isinstance(outputs, list):
        outputs = {record['path']: record['sha256'] for record in outputs}
    if manifest['status'] != 'completed' or hash_file(recommendations) != outputs[recommendations.name]:
        raise ValueError('Input recommendations do not match the completed run')
    details = pd.read_parquet(recommendations).query('evaluation == "test_Q"')
    keys = ['match_id', 'set_id', 'rally_id', 'state_i', 'parity']
    output, audit = [], []
    inputs = {recommendations, main / 'RUN.json', Path(__file__), Path(__file__).with_name('run.py')}
    for model_id in FROZEN_DATASETS:
        _, _, env, components = build_environments(RUNTIME, model_id)
        kernel = env['C0']
        inputs.update(source_files(REPO, model_id).values())
        ledger = load_ledger(RUNTIME, model_id, kernel.costs)
        observed = ledger.events.query('split == "test" and stroke_no == 4').copy()
        observed['winner'] = observed.hitter.eq(observed.actual_rally_winner).astype(float)
        observed['logged'] = observed.shot_type_standardized.map(dict(zip(MID_RALLY_ACTIONS, range(8))))
        if observed.logged.isna().any() or not observed.actual_rally_winner.isin(['A', 'B']).all():
            raise ValueError('Missing logged shot or winner')
        # Outcome regression and propensity use the archived train Q. The
        # latter includes all eight shots and the former averages observed
        # continuation destinations conditional on the selected shot.
        stationary = as_stationary(replace(kernel, log_odds=components.log_odds))
        q_table = behavior_shot_values(stationary)
        joined = details.loc[details.model.eq(model_id)].merge(observed[keys + ['winner', 'logged']],
                                                               on=keys, validate='many_to_one')
        if len(joined) != details.model.eq(model_id).sum():
            raise ValueError('Could not link every evaluation opening to its logged action')
        for (slope, percentile), group in joined.groupby(['slope', 'percentile']):
            i = group.state_i.to_numpy(int)
            logged, winner = group.logged.to_numpy(int), group.winner.to_numpy()
            hard = group.hard_action.to_numpy(int) // 16
            natural = group.natural_action.to_numpy(int) // 16
            for clip in (np.inf, 20., 10.):
                clip_label = 'none' if np.isinf(clip) else str(int(clip))
                part = group[keys].assign(model=model_id, slope=slope, percentile=percentile,
                                          clip=clip_label,
                                          winner=winner, logged=logged, hard_shot=hard, natural_shot=natural,
                                          logged_propensity=components.pi[1, i, logged])
                for tag, recommended in [('hard', hard), ('natural', natural)]:
                    score = score_policy(winner, logged, recommended, components.pi[1, i], q_table[i], clip)
                    for metric, values in score.items():
                        part[f'{tag}_{metric}'] = values
                part['delta'] = part.natural_dr - part.hard_dr
                lo, hi = match_interval(part, 'delta')
                output.append(part)
                audit.append(dict(model=model_id, slope=slope, percentile=percentile, clip=clip_label,
                                  entries=len(part), matches=part.match_id.nunique(),
                                  changed=(hard != natural).sum(), hard_matches=(logged == hard).sum(),
                                  natural_matches=(logged == natural).sum(),
                                  changed_match_either=((hard != natural) & ((logged == hard) | (logged == natural))).sum(),
                                  hard_ess=ess(part.hard_weight), natural_ess=ess(part.natural_weight),
                                  difference_ess=ess(np.abs(part.natural_weight - part.hard_weight)),
                                  delta_direct=(part.natural_direct - part.hard_direct).mean(),
                                  delta_dr=part.delta.mean(), lo=lo, hi=hi))
    pd.concat(output, ignore_index=True).to_parquet(out / 'logged_scores.parquet', index=False)
    pd.DataFrame(audit).to_csv(out / 'logged_summary.csv', index=False)
    inputs.add(RUNTIME / 'outputs/fatigue_terminal/baseline_train.npz')
    (out / 'RUN.json').write_text(json.dumps(dict(status='completed', run_id=out.name, seed=SEED,
          inputs={str(p.relative_to(ROOT)): hash_file(p) for p in sorted(inputs)},
          outputs={p.name: hash_file(p) for p in sorted(out.iterdir())}), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    from run import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('main', type=Path)
    parser.add_argument('run_id')
    args = parser.parse_args()
    if not args.run_id.replace('-', '').replace('_', '').isalnum():
        parser.error('Provide a unique alphanumeric run ID, with optional dashes and underscores')
    out = ROOT / '14_stamina_policy_integration/results/runs' / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    run_logged(args.main.resolve(), out)
