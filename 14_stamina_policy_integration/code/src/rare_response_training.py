"""Label rare shot responses from the historical training split, before policy comparison."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from src.budget_cql_contract import digest
from src.estimate_markov_q import ORDER_COLUMNS
from src.incoming_observed import SHOTS, link_receipts


# These pairs motivated the comparison before reading its policy predictions.
EXAMPLES = (('smash', 'smash'), ('drop', 'high_clear'), ('hairpin', 'high_clear'))
RATE_DENOMINATOR = 1000
LEGACY_RUN = '20261209-m0-incoming-v1'


def response_tables(receipts):
    if (not receipts.split.eq('train').all() or receipts.duplicated(ORDER_COLUMNS).any()
            or not receipts.stroke_no.ge(4).all()
            or not receipts.incoming.between(0, len(SHOTS)-1).all()
            or not receipts.actual.between(0, len(SHOTS)-1).all()
            or not receipts.receive_zone.between(1, 16).all()):
        raise ValueError('Expected unique linked training receipts at or after the fourth stroke')
    counts = np.zeros((len(SHOTS), 16, len(SHOTS)), dtype=np.int64)
    np.add.at(counts, (receipts.incoming, receipts.receive_zone-1, receipts.actual), 1)
    pair_counts = counts.sum(axis=1)
    denominators = pair_counts.sum(axis=-1)
    if (denominators <= 0).any():
        raise ValueError('An incoming shot type has no training receipts')
    zone_denominators = counts.sum(axis=-1)
    pair_rows = []
    zone_rows = []
    for incoming, response in np.ndindex(pair_counts.shape):
        count = int(pair_counts[incoming, response])
        denominator = int(denominators[incoming])
        row = dict(incoming=SHOTS[incoming], response=SHOTS[response], incoming_index=incoming,
                   response_index=response, observed_count=count, denominator=denominator,
                   rate=count/denominator, rare=RATE_DENOMINATOR*count <= denominator, unobserved=count == 0)
        pair_rows.append(row)
        for zone in range(16):
            local_count = int(counts[incoming, zone, response])
            local_total = int(zone_denominators[incoming, zone])
            zone_rows.append(dict(**row, receive_zone=zone+1, zone_observed_count=local_count,
                                  zone_denominator=local_total, zone_rate=local_count/local_total if local_total else np.nan))
    return pd.DataFrame(pair_rows), pd.DataFrame(zone_rows)


def prepare(repo, output):
    legacy = repo / '14_stamina_policy_integration/results/runs' / LEGACY_RUN
    manifest = json.loads((legacy/'RUN.json').read_text(encoding='utf-8'))
    relative = 'calibration/calibration.json'
    entries = [entry for entry in manifest['outputs'] if entry['path'] == relative]
    calibration_path = legacy / relative
    if (manifest['status'] != 'completed' or manifest['run_id'] != LEGACY_RUN or len(entries) != 1
            or calibration_path.stat().st_size != entries[0]['bytes'] or digest(calibration_path) != entries[0]['sha256']):
        raise ValueError('Calibration file differs from the published completed run')
    calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
    train = repo / '01_data_16zone/results/splits/train.csv'
    train_hash = digest(train)
    if train_hash != calibration['input_hashes']['train'] or tuple(calibration['shot_order']) != SHOTS:
        raise ValueError('Training split or shot order differs from the verified M0 calibration')
    raw = pd.read_csv(train)
    if not raw.split.eq('train').all() or raw.match_id.nunique() != 62:
        raise ValueError('Expected exactly 62 training matches')
    linked = link_receipts(raw)
    receipts = linked.loc[linked.stroke_no.ge(4) & linked.incoming.between(0, len(SHOTS)-1)]
    pairs, zones = response_tables(receipts)
    by_pair = pairs.set_index(['incoming', 'response'])
    examples = by_pair.loc[list(EXAMPLES)].reset_index()
    rare = pairs.loc[pairs.rare]
    if (len(receipts) != pairs.observed_count.sum() or len(receipts) != zones.zone_observed_count.sum()
            or (pairs.groupby('incoming').denominator.first() < RATE_DENOMINATOR).any()):
        raise ValueError('Training denominator checks failed')
    metadata = dict(
        calibration_run=LEGACY_RUN, calibration_sha256=digest(calibration_path),
        train_path=train.relative_to(repo).as_posix(), train_sha256=train_hash,
        matches=int(receipts.match_id.nunique()), eligible_receipts=len(receipts),
        cohort='Linked opposite-hitter strokes in the same training rally, stroke_no >= 4, '
               'previous shot nonterminal and nonservice, previous target in zones 1..16, '
               'response among eight types. Terminal responses included.',
        threshold='rare if 1000 * observed_count <= denominator, summed over the 16 receiving zones',
        unobserved='observed_count == 0 among eligible training receipts for this incoming type',
        denominator_by_incoming={name: int(by_pair.loc[name].denominator.iloc[0]) for name in SHOTS},
        zone_table='Global labels and counts are repeated in every zone; zone_* columns are local. '
                   'Empty zone_rate means there were no receipts in that incoming-by-zone cell.',
        examples='Three motivating pairs identified by the research question, in fixed order.',
        pair_rows=len(pairs), zone_rows=len(zones), rare_pairs=len(rare), unobserved_pairs=int(pairs.unobserved.sum()),
        qualifying_pairs=rare[['incoming','response','observed_count','denominator']].to_dict('records'))
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        staged = Path(directory)
        for name, frame in (('pairs', pairs), ('zones', zones), ('examples', examples)):
            frame.to_csv(staged/f'train_response_{name}.csv', index=False, lineterminator='\n')
        (staged/'train_response_definition.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        for file in sorted(staged.iterdir()):
            target = output/file.name
            if target.is_file():
                if digest(target) != digest(file):
                    raise ValueError(f'Existing training evidence differs: {target}')
            else:
                file.replace(target)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.repo.resolve(), args.output.resolve()), ensure_ascii=False))


if __name__ == '__main__':
    main()
