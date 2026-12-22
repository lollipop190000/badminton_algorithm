"""Verify complete M0 stroke/rally files and recompute paired condition summaries."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.budget_cql_contract import digest
from src.estimate_markov_q import MID_RALLY_ACTIONS

POLICIES = ('baseline', 'zone', 'incoming')
METRICS = ('payoff', 'opponent_exhaustion', 'self_exhaustion', 'both_exhaustion', 'natural_win', 'natural_loss')
PAIR_KEYS = ['trial', 'match_id', 'set_id', 'rally_id', 'opening_incoming', 'opening_state', 'opening_A', 'opening_B',
             'qa', 'qb', 'total_A', 'total_B', 'focal', 'sampling_seed', 'path_seed']
RESP = ['previous_shot', 'receiving_zone', 'selected_shot']


def audit_baseline(raw_dir, results_dir, archive):
    """Compare all common historical metrics and every recommended shot/zone count."""
    names = ['policy_metrics.csv', 'evaluation_domain.csv', 'recommendations.csv']
    record = json.loads((archive / 'RUN.json').read_text())
    bound = {r['path']: r['sha256'] for r in record['outputs']}
    tables = []
    for name in names:
        p = archive / 'M0_v2' / name
        if digest(p) != bound['M0_v2/' + name]:
            raise ValueError(f'Archive table differs from its RUN.json: {name}')
        tables.append(pd.read_csv(p, float_precision='round_trip'))
    metrics, domains, actions = tables
    metrics, domains = metrics.set_index('condition'), domains.set_index('condition')
    for table in (metrics, domains):
        if sorted(table.index) != list(range(32)):
            raise ValueError('Expected exactly one archived row per condition')
    encoded = {s: k for k, s in enumerate(MID_RALLY_ACTIONS)}
    rows = []
    for cond in range(32):
        label = f'condition_{cond:02}'
        meta = json.loads((results_dir / 'rollout/baseline' / (label + '.json')).read_text())
        row = metrics.loc[cond]
        numeric = [k for k in row.index if k in meta and pd.api.types.is_number(row[k])]
        delta = max(abs(meta[k]-row[k]) for k in numeric)
        if delta > 1e-10:
            raise ValueError(f'Historical aggregate discrepancy: {label} {delta}')
        domain = domains.loc[cond]
        for key in ['candidates', 'eligible', 'sampled_population', 'above_frozen_scale']:
            if meta[key] != domain[key]:
                raise ValueError(f'Historical domain mismatch: {label} {key}')
        hits = pd.read_parquet(raw_dir / 'baseline' / label / 'hits.parquet',
                               columns=['selected_shot', 'target_zone', 'controlled'])
        hits = hits[hits.controlled]
        choices = hits.selected_shot.map(encoded).to_numpy(dtype=int) * 16 + hits.target_zone.to_numpy() - 1
        freq = np.bincount(choices, minlength=128)
        part = actions.loc[actions.condition.eq(cond)]
        expected = np.zeros(128, dtype=int)
        expected[part.shot * 16 + part.zone - 1] = part.recommendations
        np.testing.assert_array_equal(freq, expected)
        rows.append(dict(condition=cond, trials=meta['samples'], simulated_hits=meta['hits'],
                         controlled_hits=int(freq.sum()), compared_numeric_fields=len(numeric),
                         max_absolute_aggregate_discrepancy=delta, different_action_counts=int((freq != expected).sum())))
    return pd.DataFrame(rows)


def causes(rallies):
    reason, focal = rallies.reason, rallies.focal
    a = focal.eq('A')
    vals = pd.DataFrame({'payoff': rallies.payoff})
    vals['opponent_exhaustion'] = (reason.eq('exhaust_B') & a) | (reason.eq('exhaust_A') & ~a)
    vals['self_exhaustion'] = (reason.eq('exhaust_A') & a) | (reason.eq('exhaust_B') & ~a)
    vals['both_exhaustion'] = reason.eq('exhaust_both')
    vals['natural_win'] = (reason.eq('natural_win_A') & a) | (reason.eq('natural_loss_A') & ~a)
    vals['natural_loss'] = (reason.eq('natural_loss_A') & a) | (reason.eq('natural_win_A') & ~a)
    np.testing.assert_array_equal(vals.iloc[:, 1:].sum(axis=1), np.ones(len(vals)))
    np.testing.assert_array_equal(vals.payoff, vals.natural_win.astype(float) + vals.opponent_exhaustion
                                  + .5 * vals.both_exhaustion)
    return vals.astype(float)


def verify_condition(raw_dir, results_dir, name, cond):
    label = f'condition_{cond:02}'
    source = raw_dir / name / label
    meta = json.loads((results_dir / 'rollout' / name / (label + '.json')).read_text())
    for filename, record in meta['files'].items():
        path = source / filename
        if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
            raise ValueError(f'Corrupt raw shard: {path}')
    hits = pq.read_table(source / 'hits.parquet').to_pandas().sort_values(['trial', 'stroke_no']).reset_index(drop=True)
    rallies = pq.read_table(source / 'rallies.parquet').to_pandas().sort_values('trial').reset_index(drop=True)
    n = len(rallies)
    if n != 20000 or len(hits) != meta['hits'] or not all(
            frame.policy.eq(name).all() and frame.condition.eq(cond).all() for frame in (hits, rallies)):
        raise ValueError('Policy, condition, or required trial count differs')
    np.testing.assert_array_equal(rallies.trial, np.arange(n))
    group = hits.groupby('trial', sort=True)
    np.testing.assert_array_equal(group.size().to_numpy(), rallies.simulated_strokes)
    np.testing.assert_array_equal(hits.stroke_no.to_numpy(), 4 + group.cumcount().to_numpy())
    first = hits.stroke_no.eq(4)
    last = hits.reason.ne('continue')
    np.testing.assert_array_equal(group.tail(1).index, hits.index[last])
    for col, source_col in [('previous_shot', 'opening_incoming'), ('state_i', 'opening_state'), ('hitter', 'focal')]:
        np.testing.assert_array_equal(hits.loc[first, col], rallies[source_col])
    np.testing.assert_array_equal(hits.loc[last, 'reason'], rallies.reason)
    np.testing.assert_array_equal(hits.receiving_zone, hits.state_i.astype(int) % 16 + 1)
    # Each later receiver sees the previous actor's shot and the selected landing zone.
    np.testing.assert_array_equal(hits.loc[~first, 'previous_shot'], hits.loc[~last, 'selected_shot'])
    np.testing.assert_array_equal(hits.loc[~first, 'receiving_zone'], hits.loc[~last, 'target_zone'])
    np.testing.assert_array_equal(hits.loc[~first, 'state_i'],
                                  hits.loc[~last, 'state_i'].to_numpy().astype(int) % 256 * 16
                                  + hits.loc[~last, 'target_zone'].to_numpy() - 1)
    np.testing.assert_array_equal(hits.controlled, hits.stroke_no.mod(2).eq(0))
    np.testing.assert_array_equal(hits.hitter.eq('A'), hits.controlled.eq(cond % 2 == 1))
    for player in ('A', 'B'):
        before, after = f'remaining_{player}_before', f'remaining_{player}_after'
        np.testing.assert_allclose(hits.loc[first, before], rallies['total_' + player] - rallies['opening_' + player],
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(hits.loc[~first, before], hits.loc[~last, after], rtol=0, atol=1e-10)
        np.testing.assert_allclose(hits[before] - hits[after], hits['cost_' + player], rtol=0, atol=1e-10)
        np.testing.assert_allclose(hits.loc[last, after], rallies['remaining_' + player], rtol=0, atol=1e-10)
    np.testing.assert_allclose(group.penalty.sum(), rallies.penalty_total, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rallies.payoff_minus_penalty, rallies.payoff-rallies.penalty_total)
    if (hits.penalty.lt(0).any() or hits.loc[~hits.controlled, 'penalty'].ne(0).any()
            or (name == 'baseline' and hits.penalty.ne(0).any())):
        raise ValueError('Invalid recorded regularization charge')
    values = causes(rallies)
    for metric, col in [('model_win_value', 'payoff'), *[(c, c) for c in METRICS[1:]]]:
        np.testing.assert_allclose(values[col].mean(), meta[metric], rtol=0, atol=1e-12)
    counts = hits[hits.controlled].groupby(RESP, observed=True).size()
    return rallies, values, counts, len(hits)


def summarize_all(raw_dir, results_dir):
    rows, paired, counts = [], [], {}
    for cond in range(32):
        outcomes = {}
        reference = None
        for name in POLICIES:
            rallies, values, tally, size = verify_condition(raw_dir, results_dir, name, cond)
            if reference is None:
                reference = rallies[PAIR_KEYS]
            else:
                pd.testing.assert_frame_equal(rallies[PAIR_KEYS], reference, check_exact=True)
            outcomes[name] = values
            counts[name] = tally.add(counts[name], fill_value=0) if name in counts else tally
            rows.append(dict(condition=cond, policy=name, qa=rallies.qa[0], qb=rallies.qb[0], focal=rallies.focal[0],
                             rallies=len(rallies), strokes=size, mean_penalty=rallies.penalty_total.mean(),
                             regularized_value=rallies.payoff_minus_penalty.mean(), **values.mean().to_dict()))
        for earlier, later in combinations(POLICIES, 2):
            diff = outcomes[later] - outcomes[earlier]
            for metric in METRICS:
                mean, se = diff[metric].mean(), diff[metric].sem()
                paired.append(dict(condition=cond, policy=later, comparator=earlier, metric=metric,
                                   difference=mean, mc_se=se, low=mean-1.96*se, high=mean+1.96*se))
    case_rows, pair_rows = pd.DataFrame(rows), pd.DataFrame(paired)
    all_rows = case_rows.groupby('policy')[['regularized_value', 'mean_penalty', *METRICS]].mean()
    all_rows[['rallies', 'strokes']] = case_rows.groupby('policy')[['rallies', 'strokes']].sum()
    strata = pair_rows.groupby(['policy', 'comparator', 'metric'])
    paired_all = strata.difference.mean().to_frame()
    paired_all['mc_se'] = strata.mc_se.agg(lambda s: np.sqrt(np.square(s).sum()) / len(s))
    paired_all['low'] = paired_all.difference - 1.96 * paired_all.mc_se
    paired_all['high'] = paired_all.difference + 1.96 * paired_all.mc_se
    index = pd.MultiIndex.from_product([MID_RALLY_ACTIONS, range(1,17), MID_RALLY_ACTIONS], names=RESP)
    freqs = []
    for name, record in counts.items():
        table = record.reindex(index, fill_value=0).astype(int).rename('recommendations').reset_index()
        table['total_in_cell'] = table.groupby(RESP[:2]).recommendations.transform('sum')
        table['rate'] = table.recommendations / table.total_in_cell.replace(0, np.nan)
        freqs.append(table.assign(policy=name))
    return dict(rollout_conditions=case_rows, rollout_paired_conditions=pair_rows,
                rollout_summary=all_rows.reset_index(), rollout_paired=paired_all.reset_index(),
                rollout_response_all=pd.concat(freqs, ignore_index=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--results-dir', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--baseline-archive', type=Path,
                        help='Audit baseline only against the archived Table 16 Bellman run directory.')
    args = parser.parse_args()
    if args.baseline_archive:
        tables = {'rollout_baseline_reproduction': audit_baseline(args.raw_dir, args.results_dir, args.baseline_archive)}
    else:
        tables = summarize_all(args.raw_dir, args.results_dir)
    dest = args.output_dir or args.results_dir
    dest.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        with (dest / (filename + '.csv')).open('x', encoding='utf-8', newline='') as f:
            table.to_csv(f, index=False)

