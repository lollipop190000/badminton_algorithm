"""Audit the analysis populations and score observed shots in held-out matches."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fatigue_baseline import Baseline, baseline_events
from src.stamina_environment import REPO, REFIT, TOPIC, build_environments, condition_markov
from src.stamina_historical import finish_run, new_run, write_json


LEDGER = TOPIC / 'results/runs/20261125-opening-cost-ledger-codex'
COMPARISON = TOPIC / 'results/runs/20261125-stamina-domain-figures-codex'
DATA = REPO / '01_data_16zone/results'
SPLITS = ('train', 'validation', 'test')
KEY = ['match_id', 'set_id', 'rally_id', 'stroke_no']


def categorical_scores(p, observed):
    rows = np.arange(len(observed))
    np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-12, rtol=0)
    if not np.isfinite(p).all() or (p < 0).any() or (p[rows, observed] <= 0).any():
        raise ValueError('Observed outcomes must have positive, finite probabilities')
    error = p.copy()
    error[rows, observed] -= 1
    return -np.log(p[rows, observed]).mean(), np.square(error).sum(axis=1).mean()


def terminal_value(natural_win, other_exhausted, both_exhausted):
    return natural_win + other_exhausted + .5 * both_exhausted


def population_audit(frames, totals):
    raw = pd.read_csv(DATA / 'processed/merged_elite_QF_SF_F.csv', low_memory=False)
    split_rows = pd.concat(frames.values(), ignore_index=True)
    joined = raw[KEY + ['actual_rally_winner']].merge(split_rows[KEY + ['split']], on=KEY,
                                                    how='outer', validate='one_to_one', indicator=True)
    if joined._merge.eq('right_only').any() or split_rows.groupby('match_id').split.nunique().max() != 1:
        raise ValueError('Split rows failed to map to the raw population without match overlap')
    missing = joined[joined._merge.eq('left_only')].copy()
    missing['reason'] = np.where(missing.actual_rally_winner.isna(), 'missing_winner', 'inspect')
    excluded = missing.groupby(KEY[:3], dropna=False).agg(
        strokes=('stroke_no', 'size'), reason=('reason', 'first')).reset_index()
    populations = []
    for label, frame in [('raw', raw), *frames.items()]:
        populations.append(dict(stage='data', split=label, matches=frame.match_id.nunique(),
                                rallies=len(frame[KEY[:3]].drop_duplicates()), strokes=len(frame)))
    ledger_rows, ledger_extra = [], []
    for (model, split), group in totals.groupby(['model_id', 'split']):
        membership = group.merge(frames[split][KEY[:3]].drop_duplicates(), on=KEY[:3], how='left',
                                 validate='one_to_one', indicator=True)
        extra = membership.loc[membership._merge.eq('left_only'), KEY[:3] + ['strokes', 'entry_status']]
        ledger_extra.append(extra.assign(model=model, split=split))
        for (membership_status, status), rows in membership.groupby(['_merge', 'entry_status'], observed=True):
            ledger_rows.append(dict(model=model, split=split, split_membership=membership_status,
                                    entry_status=status, rallies=len(rows), strokes=int(rows.strokes.sum())))
    return pd.DataFrame(populations), excluded, pd.DataFrame(ledger_rows), pd.concat(ledger_extra)


def check_comparison():
    paired = pd.read_csv(COMPARISON / 'stamina_bellman_matched_summary.csv')
    reasons = ['natural_win', 'natural_loss', 'opponent_exhaustion', 'self_exhaustion', 'both_exhaustion']
    np.testing.assert_allclose(paired[reasons].sum(axis=1), 1., atol=1e-12, rtol=0)
    np.testing.assert_allclose(paired.model_win_value, terminal_value(
        paired.natural_win, paired.opponent_exhaustion, paired.both_exhaustion), atol=1e-12, rtol=0)
    results = []
    for model, group in paired.groupby('model'):
        original = group.set_index('policy')
        cql = original.loc[[f'cql53_seed{s}' for s in range(42, 47)], 'model_win_value'].mean()
        new = original.loc['bellman53', 'model_win_value']
        results.append(dict(model=model, new_bellman=new, old_bellman=original.loc['energy', 'model_win_value'],
                            cql_mean=cql, new_minus_cql=new-cql,
                            new_minus_old=new-original.loc['energy', 'model_win_value']))
    return pd.DataFrame(results)


def assess_observations(events, components, environments, train, loads, train_loads):
    scores, calibration = [], []

    def report(endpoint, estimator, p, outcome):
        loss, brier = categorical_scores(p, outcome)
        scores.append(dict(endpoint=endpoint, estimator=estimator, n=len(outcome), log_loss=loss, brier=brier))
        if p.shape[1] == 2:
            bins = np.minimum((p[:, 1] * 10).astype(int), 9)
            for number in np.unique(bins):
                mask = bins == number
                calibration.append(dict(endpoint=endpoint, estimator=estimator, bin=number, n=int(mask.sum()),
                                        predicted=p[mask, 1].mean(), observed=outcome[mask].mean()))

    def binary(endpoint, name, p, y):
        report(endpoint, name, np.column_stack([1-p, p]), y)

    idx, side, shot = [events[c].to_numpy(int) for c in ('state_i', 'parity', 'action_index')]
    end = events.terminal.to_numpy(int)
    rates = (train.groupby('action_index').terminal.sum() + .5) / (train.groupby('action_index').size() + 1)
    binary('rally_ends', 'Shot frequency', rates.to_numpy()[shot], end)
    binary('rally_ends', 'Markov model', components.terminal_mass[side, idx, shot], end)

    # Next-shot forecasts are made in the observed state after the preceding shot continued.
    next_rows = events[KEY + ['state_i', 'parity', 'action_index', 'next_zone', 'terminal']].copy()
    next_rows.stroke_no -= 1
    links = events.loc[events.terminal.eq(0), KEY + ['state_j', 'next_parity']].merge(
        next_rows, on=KEY, validate='one_to_one')
    if not (links.state_j.eq(links.state_i) & links.next_parity.eq(links.parity)).all():
        raise ValueError('Observed responses do not align with the model state')
    s, r, u = [links[c].to_numpy(int) for c in ('state_i', 'parity', 'action_index')]
    shot_frequency = train.action_index.value_counts(sort=False).reindex(range(8), fill_value=0).to_numpy() + .5
    report('next_shot', 'Shot frequency', np.broadcast_to(shot_frequency/shot_frequency.sum(), (len(u), 8)), u)
    report('next_shot', 'Markov model', components.pi[r, s], u)
    observed = links.terminal.eq(0).to_numpy()
    q = components.q[r[observed], s[observed], u[observed]]
    locations = links.loc[observed, 'next_zone'].to_numpy(int) - 1
    zone_counts = pd.crosstab(train.action_index, train.next_zone).reindex(
        index=range(8), columns=range(1, 17), fill_value=0).to_numpy() + .5
    zone_prior = zone_counts / zone_counts.sum(axis=1, keepdims=True)
    report('next_zone_given_shot_and_continuation', 'Shot frequency', zone_prior[u[observed]], locations)
    report('next_zone_given_shot_and_continuation', 'Markov model', q/q.sum(axis=1, keepdims=True), locations)

    i, r, u = [loads[c].to_numpy(int) for c in ('state_id', 'parity', 'action_index')]
    h, o = loads[['load_h', 'load_o']].to_numpy(float).T
    da, db = np.where(r == 1, h, o), np.where(r == 1, o, h)
    by_shot = (train_loads.groupby('action_index').y.sum() + .5) / (train_loads.groupby('action_index').size() + 1)
    y = loads.y.to_numpy(int)
    binary('hitter_win_given_end', 'Shot frequency', by_shot.to_numpy()[u], y)
    for code, name in [('B', 'Shot intercept'), ('C', 'Shot intercept and load')]:
        hazard = environments[code].hazards_at(i, r, u, da, db)
        binary('hitter_win_given_end', name, hazard[:, 1]/hazard[:, :2].sum(axis=1), y)
    return scores, calibration


def verify_load_rows(events, archive, keys, split):
    known = archive.loc[archive.split.eq(split)].merge(keys, on=['source_stroke_key', 'match_id'], validate='one_to_one')
    observed = events.loc[events.terminal.eq(1)].merge(known, on=KEY, suffixes=('_observed', ''), validate='one_to_one')
    if len(observed) != len(known) or len(known) != events.loc[events.terminal.eq(1) & ~events.frame_chronology_uncertain].shape[0]:
        raise ValueError(f'{split}: terminal rows and observed events failed to align')
    y = observed.hitter_observed.eq(np.where(observed.focal_player_win, 'A', 'B'))
    if (not observed.action_index_observed.eq(observed.action_index).all() or
            not observed.parity_observed.eq(observed.parity).all() or not observed.state_i.eq(observed.state_id).all()
            or not observed.y.eq(y).all() or observed.frame_chronology_uncertain.any()):
        raise ValueError(f'{split}: archived terminal labels, states or chronology differ')
    return known


def run(run_id):
    out = new_run(run_id)
    inputs = [DATA / 'processed/merged_elite_QF_SF_F.csv', LEDGER / 'ledger_totals.parquet',
              COMPARISON / 'stamina_bellman_matched_summary.csv', REFIT / 'conditional_predictions.parquet',
              REFIT / 'config.json', REFIT / 'coefficients.csv', REFIT / 'pre_shot_load.parquet']
    split_files = {s: DATA / f'splits/{s}.csv' for s in SPLITS}
    inputs.extend(split_files.values())
    frames = {s: pd.read_csv(p, low_memory=False) for s, p in split_files.items()}
    totals = pd.read_parquet(inputs[1])
    populations, excluded, ledger, extra = population_audit(frames, totals)
    for sub, table in [('populations', populations), ('split_excluded_rallies', excluded),
                       ('ledger_membership', ledger), ('ledger_only_rallies', extra),
                       ('comparison_recheck', check_comparison())]:
        table.to_csv(out / f'{sub}.csv', index=False)

    train, test = [baseline_events(frames[s], s) for s in ('train', 'test')]
    archive = pd.read_parquet(REFIT / 'conditional_predictions.parquet')
    keys = pd.read_parquet(REFIT / 'pre_shot_load.parquet', columns=['source_stroke_key', *KEY])
    training_loads = verify_load_rows(train, archive, keys, 'train')
    hold = verify_load_rows(test, archive, keys, 'test')
    metrics, calibration = [], []
    for model in ('M0_v2', 'M3_v2'):
        _, _, environments, components = build_environments(Path.cwd(), model)
        tag = model[:2]
        loads = hold.rename(columns={f'{tag}_D_H': 'load_h', f'{tag}_D_R': 'load_o'})
        scores, bins = assess_observations(test, components, environments, train, loads, training_loads)
        metrics.extend(dict(model=model, **row) for row in scores)
        calibration.extend(dict(model=model, **row) for row in bins)
    pd.DataFrame(metrics).to_csv(out / 'heldout_scores.csv', index=False)
    pd.DataFrame(calibration).to_csv(out / 'calibration.csv', index=False)
    base_path = Path.cwd() / 'outputs/fatigue_terminal/baseline_train.npz'
    inputs.append(base_path)
    base = Baseline.load(base_path)
    condition_markov(base.probability)  # validate the archived probability contract
    write_json(out / 'config.json', dict(order=base.order, alphas=list(base.alphas), split='test', bins=10))
    finish_run(out, f'python run.py exec -m src.research_validation --run-id {out.name}', 0,
               inputs, [TOPIC / 'code/src/research_validation.py'],
               dict(test_events=len(test), excluded_split_rallies=len(excluded)),
               'Scores are conditional on eligible recorded shots, using a previously examined test split. '
               'Next-zone scores condition on the observed next shot and its continuation.')
    meta = json.loads((out / 'RUN.json').read_text(encoding='utf-8'))
    meta['split'] = 'Match-level split. Probability models and frequency priors use train; held-out scores use test.'
    write_json(out / 'RUN.json', meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    run(parser.parse_args().run_id)
