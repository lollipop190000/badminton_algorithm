"""Check the original split labels, reproduce the frozen MLP in NumPy and compare archived opening actions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.budget_cql_contract import digest
from src.strength_cql_observed import KEYS, MODELS, SEEDS, SHOTS, TOPIC, checked, record


ARCHIVE = '20261125-updated-stamina-cql-paired-codex'
RALLY = KEYS[:3]


def manual_actions(metadata, frame, mask):
    h = frame.state_i.to_numpy(dtype=int)
    zones = np.column_stack((h // 256, (h // 16) % 16, h % 16))
    x = np.column_stack([*(np.eye(16)[zones[:, i]] for i in range(3)), frame.parity,
        frame[['remaining_A', 'remaining_B']].to_numpy()/metadata['budget_scale'],
        frame[['spent_A', 'spent_B']].to_numpy()/metadata['spent_scale']]).astype(np.float32)
    x, first, inverse = np.unique(x, axis=0, return_index=True, return_inverse=True)
    weights = metadata['model_state_dict']
    layers = len(metadata['hidden_layers']) + 1
    for i in range(layers):
        x = x @ weights[f'network.{2*i}.weight'].numpy().T + weights[f'network.{2*i}.bias'].numpy()
        if i < layers - 1:
            x = np.maximum(x, 0)
    return np.where(mask[h[first]], x, -np.inf).argmax(axis=1)[inverse]


def verified_labels(frame, test):
    current = test[[*KEYS, 'shot_type_standardized']]
    previous = test[[*KEYS, 'shot_type_standardized','shot_target_zone']].copy()
    previous.stroke_no += 1
    both = (frame.merge(current, on=KEYS, how='left', validate='one_to_one')
            .merge(previous, on=KEYS, how='left', suffixes=('_current','_previous'), validate='one_to_one'))
    np.testing.assert_array_equal(both.shot_type_standardized_current, np.array(SHOTS)[both.actual])
    np.testing.assert_array_equal(both.shot_type_standardized_previous, np.array(SHOTS)[both.incoming])
    np.testing.assert_array_equal(both.shot_target_zone, both.receive_zone)


def audit(repo, run):
    import torch
    topic = repo / TOPIC / 'results/runs'
    training_third = pd.read_csv(repo/'01_data_16zone/results/splits/train.csv', usecols=[*KEYS,'shot_type_standardized'])
    training_third = training_third.loc[training_third.stroke_no.eq(3), [*RALLY,'shot_type_standardized']]
    test = pd.read_csv(repo/'01_data_16zone/results/splits/test.csv', usecols=[*KEYS,'shot_type_standardized','shot_target_zone'])
    evidence = json.loads((run/'cql_observed_audit.json').read_bytes())
    data = pd.read_parquet(run/'cql_observed_predictions.parquet')
    archived = topic / ARCHIVE
    manifest = record(archived)
    inputs = {p.relative_to(repo).as_posix():digest(p) for p in (archived/'RUN.json',
        repo/'01_data_16zone/results/splits/train.csv', repo/'01_data_16zone/results/splits/test.csv')}
    checks,examples = [], []
    for model in MODELS:
        frame = data.loc[data.model.eq(model)].reset_index(drop=True)
        verified_labels(frame, test)
        state = next(a for a in evidence['models'] if a['model']==model)
        train = topic / state['training_run']
        rec = record(train)
        mask = np.load(checked(repo, rec['inputs'],
              f'03_cql_v2_policy/results/budget_cql/runs/20261104-budget-cql-integrated-{model[:2]}-codex/common_mask.npy',
              inputs, repo)).reshape(4096,128)
        opening = {}
        for condition in (10,11):
            path = checked(archived, manifest['outputs'],f'{model}/condition_{condition:02}.npz',inputs,repo)
            with np.load(path, allow_pickle=False) as a:
                starts = pd.DataFrame({**{k:a[k] for k in RALLY}, 'state_i':a['state'].astype(int),
                    'parity':condition%2, 'spent_A':a['opening_a'], 'spent_B':a['opening_b']})
                starts['set_id'] = starts.set_id.astype(int)
                starts['remaining_A'] = state['total_budget_per_player'] - starts.spent_A
                starts['remaining_B'] = state['total_budget_per_player'] - starts.spent_B
                starts = starts.merge(training_third, how='left', on=RALLY, validate='many_to_one', sort=False)
                if starts.shot_type_standardized.isna().any() or len(starts)!=20000:
                    raise ValueError('Cannot identify incoming shots for archived openings')
                opening[condition] = starts, {s:a[f'C__cql53_seed{s}__first_action'] for s in SEEDS}
        for seed in SEEDS:
            checkpoint = checked(train,rec['outputs'],f'stamina_cql_policy_seed{seed}.pt',inputs,repo)
            meta = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if (tuple(meta['shots']) != SHOTS or meta['action_encoding'] != 'shot_index*16+zone-1; MID_RALLY_ACTIONS order'
                    or meta['cost_model'] != model or meta['seed']!=seed):
                raise ValueError('Checkpoint labels disagree with evaluation')
            predicted = manual_actions(meta, frame, mask)
            production = frame[f'cql53_seed{seed}_action'].to_numpy()
            np.testing.assert_array_equal(predicted,production)
            if seed==SEEDS[0]:
                # One example per physical decision role; preserve observed order.
                for parity in (0,1):
                    idxs=np.flatnonzero((frame.incoming==SHOTS.index('smash')) & (frame.parity==parity))
                    i=idxs[0]
                    examples.append(dict(**frame.loc[i,KEYS].to_dict(),model=model,parity=parity,seed=seed,
                        incoming='smash',observed=SHOTS[frame.actual[i]],chosen_action=int(predicted[i]),
                        chosen_shot=SHOTS[predicted[i]//16],target_zone=int(predicted[i]%16+1)))
            for cond,(starts, original) in opening.items():
                actions=manual_actions(meta,starts,mask)
                np.testing.assert_array_equal(actions,original[seed])
                after_smash=starts.shot_type_standardized.eq('smash').to_numpy()
                checks.append(dict(model=model,seed=seed,condition=cond,observed_rows=len(frame),
                    observed_numpy_disagreements=0,archive_rows=len(starts),archive_numpy_disagreements=0,
                    archived_received_smash=int(after_smash.sum()),
                    archived_return_smash=int(np.sum(after_smash & (actions//16==SHOTS.index('smash'))))))
    return dict(archived_run=ARCHIVE,conditions='p50/p50, focal B and A, environment C',
                action_order=SHOTS,checks=checks,examples=examples,source_sha256=inputs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.repo.resolve(),args.run.resolve())
    with (args.run/'cql_observed_independent_audit.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
