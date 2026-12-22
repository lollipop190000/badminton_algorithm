"""Compare PR #43 simulated and illustrated responses with observed shot pairs."""

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.prepare_axelsen_profile import DATASETS, unpack_data
from src.estimate_markov_q import ORDER_COLUMNS
from src.estimate_parity_markov import build_parity_events
from src.incoming_observed import SHOTS, link_receipts
from src.merge_datasets import canonicalize_dataset


def observed_tables(archive, published_profile):
    """Recover actual Axelsen responses on the opponent profile's eligible shots."""
    frames = []
    with TemporaryDirectory(prefix='axelsen-audit-') as directory:
        root = Path(directory)
        manifest = unpack_data(archive, root)
        for dataset in DATASETS:
            frame, _ = canonicalize_dataset(dataset, root / dataset)
            missing = frame.loc[~frame.actual_rally_winner.isin(['A', 'B']), 'rally_id'].unique()
            frames.append(frame.loc[~frame.rally_id.isin(missing)])
    raw = pd.concat(frames, ignore_index=True).assign(split='axelsen')
    wanted = set(manifest.dataset + ':' + manifest.source_match_id.astype(str))
    if set(raw.match_id) != wanted:
        raise ValueError('Canonical Axelsen match set differs from the source manifest')
    events = build_parity_events(raw, 'axelsen').events
    shots = raw.merge(events[ORDER_COLUMNS], on=ORDER_COLUMNS, validate='one_to_one')
    player_a = shots.player_A.str.contains('axelsen', case=False, regex=False)
    player_b = shots.player_B.str.contains('axelsen', case=False, regex=False)
    if not (player_a ^ player_b).all():
        raise ValueError('Could not identify one Axelsen side in every source match')
    selected = shots.loc[(player_a & shots.hitter.eq('A')) | (player_b & shots.hitter.eq('B'))]
    if len(selected) != published_profile['eligible_archival_axelsen_shots']:
        raise ValueError('Axelsen shot count differs from the opponent profile')
    raw['shot_target_zone'] = pd.to_numeric(raw.shot_target_zone, errors='raise')
    linked = link_receipts(raw).merge(selected[ORDER_COLUMNS], on=ORDER_COLUMNS, validate='one_to_one')
    linked = linked.loc[linked.incoming.between(0, len(SHOTS) - 1)]
    if len(linked) != len(selected):
        raise ValueError(f'Only {len(linked)} of {len(selected)} Axelsen events have an eligible receipt')

    counts = np.zeros((len(SHOTS), len(SHOTS), 16), dtype=int)
    np.add.at(counts, (linked.incoming, linked.actual, linked.receive_zone - 1), 1)
    pairs = []
    zones = []
    for i, j in product(range(len(SHOTS)), repeat=2):
        pair = dict(incoming=SHOTS[i], response=SHOTS[j],
                    observed_count=int(counts[i, j].sum()), denominator=int(counts[i].sum()))
        pairs.append(pair)
        for zone in range(16):
            zones.append(dict(**pair, receive_zone=zone + 1,
                              zone_observed_count=int(counts[i, j, zone]),
                              zone_denominator=int(counts[i, :, zone].sum())))
    return pd.DataFrame(pairs), pd.DataFrame(zones)


def audit_simulation(responses, generic, axelsen):
    group = ['model', 'strategy', 'controlled']
    pair = ['incoming', 'response']
    responses = responses.rename(columns={'previous_shot': 'incoming', 'selected_shot': 'response'})
    expected = pd.MultiIndex.from_tuples(
        [(*key, a, b) for key in responses[group].drop_duplicates().itertuples(index=False, name=None)
         for a, b in product(SHOTS, repeat=2)], names=[*group, *pair])
    observed = pd.concat([generic.assign(controlled=True), axelsen.assign(controlled=False)])
    counts = responses.set_index([*group, *pair])['count'].reindex(expected, fill_value=0)
    counts = counts.rename('simulation_count').reset_index()
    counts['simulation_denominator'] = counts.groupby([*group, 'incoming']).simulation_count.transform('sum')
    counts['simulation_rate'] = counts.simulation_count.div(counts.simulation_denominator.replace(0, np.nan))
    check = counts.merge(responses[[*group, *pair, 'response_fraction']], on=[*group, *pair])
    np.testing.assert_allclose(check.simulation_rate, check.response_fraction, rtol=0., atol=1e-12)
    return add_observed_rates(counts.merge(observed, on=['controlled', *pair], validate='many_to_one'))


def add_observed_rates(frame):
    frame['observed_rate'] = frame.observed_count.div(frame.denominator.replace(0, np.nan))
    frame['observed_rare'] = (frame.denominator.gt(0) & frame.observed_count.mul(1000).le(frame.denominator))
    return frame


def audit_figure(examples, generic, axelsen):
    rows = []
    for number, entry in enumerate(examples['entries'], start=1):
        start, reply = entry['row'], entry['returns'][0]
        phases = (
            ('first', True, start['incoming_shot'], start['shot'], start['history'][-1], None),
            ('reply', False, start['shot'], reply['reply_shot'], start['target'], reply['probability']),
            ('follow_up', True, reply['reply_shot'], reply['next_shot'], reply['reply_target'], None),
        )
        for phase, controlled, incoming, response, zone, probability in phases:
            rows.append(dict(row=number, history='-'.join(map(str, start['history'])), phase=phase,
                             controlled=controlled, incoming=incoming, response=response,
                             receive_zone=zone, figure_joint_probability=probability))
    refs = pd.concat([generic.assign(controlled=True), axelsen.assign(controlled=False)])
    result = pd.DataFrame(rows).merge(refs, on=['controlled', 'incoming', 'response', 'receive_zone'],
                                      validate='many_to_one', how='left')
    if result.zone_denominator.isna().any():
        raise ValueError('A figure transition could not be joined to a receiving zone')
    result['zone_rate'] = result.zone_observed_count.div(result.zone_denominator.replace(0, np.nan))
    return add_observed_rates(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = args.repo / '14_stamina_policy_integration/results/runs'
    model_run = results / '20261222-axelsen-high-p50'
    generic_run = results / '20261209-cql-response-comparison-v1'
    profile = (args.repo / '03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison'
               / 'profile_provenance.json')
    pairs, zones = observed_tables(args.archive, json.loads(profile.read_bytes()))
    columns = ['incoming', 'response', 'observed_count', 'denominator']
    generic_pairs = pd.read_csv(generic_run / 'train_response_pairs.csv')[columns]
    generic_zones = pd.read_csv(generic_run / 'train_response_zones.csv')[
        [*columns, 'receive_zone', 'zone_observed_count', 'zone_denominator']]
    simulations = audit_simulation(pd.read_csv(model_run / 'responses.csv'), generic_pairs, pairs)
    figure = audit_figure(json.loads((args.output / 'sequences.json').read_bytes()), generic_zones, zones)
    for name, table in [('simulation_response_audit', simulations), ('figure_response_audit', figure)]:
        table.to_csv(args.output / f'{name}.csv', index=False, lineterminator='\n')


if __name__ == '__main__':
    main()
