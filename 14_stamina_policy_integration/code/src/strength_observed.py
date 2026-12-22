"""Fixed response penalties and cost-specific observed states for M0 and M3."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.budget_cql_contract import digest
from src.estimate_markov_q import ORDER_COLUMNS
from src.incoming_experiment import publish_shard
from src.incoming_observed import SHOTS, link_receipts
from src.ledger import load_ledger


MODELS = ('M0_v2', 'M3_v2')
FACTORS = {'low': .5, 'middle': 1., 'high': 2.}
LEGACY_RUN = '20261209-m0-incoming-v1'
TOPIC = '14_stamina_policy_integration'


def archived_file(legacy, relative):
    record = json.loads((legacy/'RUN.json').read_text(encoding='utf-8'))
    matches = [entry for entry in record['outputs'] if entry['path'] == relative]
    source = legacy / relative
    if (record['status'] != 'completed' or record['run_id'] != LEGACY_RUN or
            len(matches) != 1 or source.stat().st_size != matches[0]['bytes'] or
            digest(source) != matches[0]['sha256']):
        raise ValueError(f'Published M0 input changed: {relative}')
    return source


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')


def prepare(repo, output):
    repo, output = Path(repo), Path(output)
    legacy = repo/TOPIC/'results/runs'/LEGACY_RUN
    output.mkdir(parents=True, exist_ok=True)
    cal = json.loads(archived_file(legacy, 'calibration/calibration.json').read_text(encoding='utf-8'))
    if tuple(cal['shot_order']) != SHOTS or cal['strength'] <= 0 or cal['validation_matches'] != 14:
        raise ValueError('Invalid validation calibration')
    mid = float(cal['strength'])
    observed0 = archived_file(legacy, 'calibration/observed.parquet')
    publish_shard(observed0, output/'M0_v2/observed.parquet')
    penalty_path = archived_file(legacy, 'calibration/penalties.npz')
    with tempfile.TemporaryDirectory(dir=output) as work:
        tmp = Path(work)
        with np.load(penalty_path,allow_pickle=False) as priors:
            zone, context = priors['zone'], priors['context']
            if (zone.shape != (16,1,8) or context.shape != (16,8,8) or
                    any(not np.isfinite(x).all() or x.min()<0 for x in (zone,context))):
                raise ValueError('Invalid frozen empirical response penalties')
            for name, factor in FACTORS.items():
                if factor == 1:
                    source = penalty_path
                else:
                    source = tmp/f'{name}.npz'
                    np.savez(source, zone=factor*zone, context=factor*context)
                publish_shard(source, output/name/'penalties.npz')
        frames = []
        for split, expected in cal['input_hashes'].items():
            path = repo/'01_data_16zone/results/splits'/f'{split}.csv'
            if digest(path) != expected:
                raise ValueError(f'Changed match split: {split}')
            if split in ('validation','test'):
                frames.append(link_receipts(pd.read_csv(path)))
        linked = pd.concat(frames, ignore_index=True)
        if linked.duplicated(ORDER_COLUMNS).any() or linked.groupby('match_id').split.nunique().max() != 1:
            raise ValueError('Overlapping match splits')
        audits = []
        for model in MODELS:
            ledger = load_ledger(repo, model)
            event = ledger.events.loc[ledger.events.split.isin(('validation','test')),
                                      [*ORDER_COLUMNS,'state_i','parity','state_D_A','state_D_B','action_index','split']]
            frame = event.merge(linked,on=[*ORDER_COLUMNS,'split'],how='left',validate='one_to_one')
            if (not frame.incoming.between(0,7).all() or not frame.actual.eq(frame.action_index).all()
                    or not frame.receive_zone.eq(frame.state_i%16+1).all()):
                raise ValueError(f'{model}: invalid actual consecutive-stroke join')
            frame['own_load'] = np.where(frame.parity.eq(1),frame.state_D_A,frame.state_D_B)
            frame['other_load'] = np.where(frame.parity.eq(1),frame.state_D_B,frame.state_D_A)
            if model == MODELS[0]:
                pd.testing.assert_frame_equal(frame, pd.read_parquet(observed0), check_exact=True)
            else:
                f = tmp/'observed_M3.parquet'
                frame.to_parquet(f,index=False)
                publish_shard(f,output/model/'observed.parquet')
            for split, events in frame.groupby('split'):
                for idx, percentile in enumerate((25,50,75,90)):
                    subset = events.loc[(events.own_load<ledger.budgets[idx]) & (events.other_load<ledger.budgets[idx])]
                    sm = subset[subset.incoming.eq(SHOTS.index('smash'))]
                    audits.append(dict(model=model,split=split,percentile=percentile,
                        total_each=float(ledger.budgets[idx]),matches=subset.match_id.nunique(),
                        receipts=len(subset),after_smash=len(sm),counter_smash=int(sm.actual.eq(SHOTS.index('smash')).sum())))
        audit = tmp/'logged_cohorts.csv'
        pd.DataFrame(audits).to_csv(audit,index=False)
        publish_shard(audit,output/audit.name)
        schedule = tmp/'strengths.json'
        _write_json(schedule,dict(source_run=LEGACY_RUN,middle_lambda=mid,
            lambda_by_level={k:mid*f for k,f in FACTORS.items()},source_penalty_sha256=digest(penalty_path),
            source_observed_m0_sha256=digest(observed0),models=MODELS,
            calibration_split='M0 historical 14-match validation, p50/p50; no new fit',
            training_receipts=cal['unique_training_receipts'],observed_splits=cal['input_hashes']))
        publish_shard(schedule,output/schedule.name)
    return {k:mid*f for k,f in FACTORS.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    print(prepare(args.repo,args.output))
