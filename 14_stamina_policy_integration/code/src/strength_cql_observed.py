"""Evaluate archived 53-feature CQL checkpoints and Bellman choices on identical observed receipts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.budget_cql_contract import digest
from src.estimate_markov_q import ORDER_COLUMNS
from src.incoming_observed import SHOTS
from src.stamina_cql import StaminaCQLPolicy
from src.strength_logged_summary import POLICIES, action_field, ci, weights_and_bootstrap


TOPIC = '14_stamina_policy_integration'
REFERENCE = '20261209-response-strengths-v1'
SEEDS = tuple(range(42, 47))
MODELS = ('M0_v2', 'M3_v2')
SEED_ACTIONS = [f'cql53_seed{s}_action' for s in SEEDS]
PREDICTIONS = {('cql53', 'none'): SEED_ACTIONS, **{p: [action_field(p)] for p in POLICIES}}
KEYS = list(ORDER_COLUMNS)


def record(path):
    data = json.loads((path / 'RUN.json').read_bytes())
    if data['status'] != 'completed' or data['run_id'] != path.name:
        raise ValueError(f'Expected a completed source run at {path}')
    return data


def checked(base, entries, relative, inputs, repo):
    path = base / relative
    matches = [r for r in entries if r['path'] == relative]
    if len(matches) != 1 or not path.is_file() or digest(path) != matches[0]['sha256']:
        raise ValueError(f'Source file disagrees with its archived SHA-256: {path}')
    inputs[path.relative_to(repo).as_posix()] = matches[0]['sha256']
    return path


def load_cases(held, observed, total):
    """Restore the physical A/B roles; load and remaining balance precede the reply."""
    test = observed.loc[observed.split.eq('test')]
    test = test.loc[(test.state_D_A < total) & (test.state_D_B < total)].copy()
    result = held.query("split == 'test' and p_focal == 50 and p_other == 50").copy()
    if test.duplicated(KEYS).any() or result.duplicated(KEYS).any():
        raise ValueError('Duplicate test receipt')
    result = result.set_index(KEYS).sort_index()
    test = test.set_index(KEYS).sort_index()
    cols = ['state_i', 'parity', 'incoming', 'receive_zone', 'actual']
    pd.testing.assert_frame_equal(result[cols], test[cols], check_exact=True)
    if test.index.get_level_values('stroke_no').min() < 4 or not result.incoming.between(0, 7).all():
        raise ValueError('Expected fourth-or-later non-service reception')
    result['spent_A'] = test.state_D_A
    result['spent_B'] = test.state_D_B
    result['remaining_A'] = np.where(result.parity.eq(1), result.own_remaining, result.other_remaining)
    result['remaining_B'] = np.where(result.parity.eq(0), result.own_remaining, result.other_remaining)
    for role in ('A', 'B'):
        np.testing.assert_allclose(result[f'remaining_{role}'] + result[f'spent_{role}'], total,
                                   atol=1e-10, rtol=0)
    return result.reset_index()


def check_replay(rows, replay, total):
    """Compare pre-action features with the CQL pipeline's original held-out replay where available."""
    state_cols = ['state_i', 'parity', 'remaining_A', 'remaining_B', 'spent_A', 'spent_B']
    selects = replay.initial_A.eq(total) & replay.initial_B.eq(total)
    once = replay.loc[selects, [*KEYS, *state_cols]].drop_duplicates()
    if once.duplicated(KEYS).any():
        raise ValueError('The archived replay has incompatible features for one observed stroke')
    both = rows.merge(once, on=KEYS, validate='one_to_one', suffixes=('', '_replay'))
    if both.empty:
        raise ValueError('No comparable held-out CQL replay rows')
    diffs = {}
    for col in state_cols:
        delta = (both[col] - both[col + '_replay']).abs()
        diffs[col] = float(delta.max())
        np.testing.assert_allclose(both[col], both[col + '_replay'], rtol=0, atol=1e-9)
    return dict(archived_unique_p50_receipts=len(once), matching_replay_receipts=len(both),
                maximum_input_difference=diffs)


def predict_model(repo, model):
    runs = repo / TOPIC / 'results/runs'
    held_run = runs / REFERENCE
    cql_name = f'20261125-stamina-cql-{model[:2].lower()}'
    training, replay = runs / (cql_name + '-training'), runs / (cql_name + '-replay')
    h, tr, re = (record(x) for x in (held_run, training, replay))
    inputs = {(p / 'RUN.json').relative_to(repo).as_posix(): digest(p / 'RUN.json') for p in (held_run, training, replay)}
    if tuple(tr['seed']) != SEEDS:
        raise ValueError('Unexpected CQL seed set')
    cfg_file = 'stamina_cql_dataset_contract.json'
    cfg = json.loads(checked(replay, re['outputs'], cfg_file, inputs, repo).read_bytes())
    checked(repo, tr['inputs'], (replay / cfg_file).relative_to(repo).as_posix(), inputs, repo)
    if cfg['cost_model'] != model or cfg['contract_version'] != 'stamina-cql-53-v1':
        raise ValueError('Unexpected CQL replay contract')
    total = float(cfg['budgets'][1])
    mask_rel = f'03_cql_v2_policy/results/budget_cql/runs/20261104-budget-cql-integrated-{model[:2]}-codex/common_mask.npy'
    masks = np.load(checked(repo, tr['inputs'], mask_rel, inputs, repo), allow_pickle=False).reshape(4096, 128)
    held = pd.read_parquet(checked(held_run, h['outputs'], f'strength_logged_predictions_{model}.parquet', inputs, repo))
    observed = pd.read_parquet(checked(held_run, h['outputs'], f'calibration/{model}/observed.parquet', inputs, repo))
    rows = load_cases(held, observed, total)
    original_replay = checked(replay, re['outputs'], 'stamina_cql_rows_test.parquet', inputs, repo)
    replay_cols = [*KEYS, 'initial_A', 'initial_B', 'state_i', 'parity', 'remaining_A', 'remaining_B', 'spent_A', 'spent_B']
    replay_audit = check_replay(rows, pd.read_parquet(original_replay, columns=replay_cols), total)
    features = [rows[c].to_numpy() for c in ['state_i', 'parity', 'remaining_A', 'remaining_B', 'spent_A', 'spent_B']]
    rows['model'] = model
    for seed, out_col in zip(SEEDS, SEED_ACTIONS):
        checkpoint = checked(training, tr['outputs'], f'stamina_cql_policy_seed{seed}.pt', inputs, repo)
        policy = StaminaCQLPolicy(checkpoint, masks, cfg['cost_fingerprint'], device='cpu')
        actions = policy(*features)
        if not masks[features[0], actions].all():
            raise ValueError(f'Unsupported CQL prediction for seed {seed}')
        rows[out_col] = actions.astype(np.uint8)
    audit = dict(model=model, total_budget_per_player=total, receipts=len(rows), matches=rows.match_id.nunique(),
                 distinct_rallies=rows[KEYS[:3]].drop_duplicates().shape[0],
                 percentiles=[50, 50], training_run=training.name, fingerprint=cfg['cost_fingerprint'],
                 supported_predictions=len(rows)*len(SEEDS), **replay_audit, source_sha256=inputs)
    return rows, audit


def pair_counts(rows, predictions, by_zone=False):
    """Count predicted and actual shot pairs, using one total weight per observed receipt."""
    zones = 16 if by_zone else 1
    z = rows.receive_zone.to_numpy(int) - 1 if by_zone else np.zeros(len(rows), dtype=int)
    context = (z * 8 + rows.incoming.to_numpy()) * 8
    size = zones * 8 * 8
    observed = np.bincount(context + rows.actual.to_numpy(), minlength=size)
    pred = sum(np.bincount(context + shot, minlength=size) for shot in predictions.T)
    zone, incoming, response = np.indices((zones, 8, 8)).reshape(3, -1)
    denom = np.repeat(observed.reshape(-1, 8).sum(axis=1), 8)
    seed_n = predictions.shape[1]
    out = pd.DataFrame(dict(incoming=np.array(SHOTS)[incoming], response=np.array(SHOTS)[response],
                            observed_count=observed, receipts_of_incoming=denom,
                            predicted_count_across_policies=pred, n_policies=seed_n,
                            predicted_count_per_policy=pred/seed_n))
    out['actual_rate'] = observed/np.where(denom > 0, denom, np.nan)
    out['predicted_rate'] = pred/(seed_n*np.where(denom > 0, denom, np.nan))
    if by_zone:
        out.insert(0, 'receive_zone', zone + 1)
    return out


def metrics(rows, cols, codes, draws):
    predictions = rows[cols].to_numpy() // 16
    correct = predictions == rows.actual.to_numpy()[:, None]
    den = np.bincount(codes)
    num = np.bincount(codes, weights=correct.mean(axis=1))
    samples = (draws @ num) / (draws @ den)
    lo, hi = ci(samples)
    pairs = pair_counts(rows, predictions)
    abs_error = (pairs.observed_count - pairs.predicted_count_per_policy).abs().sum()
    return (dict(receipts=len(rows), matches=rows.match_id.nunique(), n_policies=len(cols),
                 correct_across_policies=int(correct.sum()), correct_per_policy=correct.sum()/len(cols),
                 accuracy=correct.mean(), low=lo, high=hi,
                 weighted_conditional_tv=abs_error/(2*len(rows))),
            pairs, samples)


def summarize(frames):
    shared = frames[MODELS[0]].set_index(KEYS).index.intersection(frames[MODELS[1]].set_index(KEYS).index)
    common_cols = ['incoming', 'receive_zone', 'actual', 'parity', 'state_i']
    pd.testing.assert_frame_equal(frames[MODELS[0]].set_index(KEYS).loc[shared, common_cols],
                                  frames[MODELS[1]].set_index(KEYS).loc[shared, common_cols], check_exact=True)
    families, seeds, contrasts, pair_tables, zone_tables, seed_pairs = [], [], [], [], [], []
    for model, frame in frames.items():
        frame['common_cost_receipt'] = frame.set_index(KEYS).index.isin(shared)
        for cohort, rows in [('model_p50', frame), ('common_cost_p50', frame.loc[frame.common_cost_receipt])]:
            _, codes, draws = weights_and_bootstrap(rows)
            stats = {}
            for (policy, strength), cols in PREDICTIONS.items():
                tags = dict(model=model, cohort=cohort, policy=policy, strength=strength)
                row, pairs, uncertainty = metrics(rows, cols, codes, draws)
                stats[policy, strength] = (row['accuracy'], uncertainty)
                families.append(dict(**tags, **row))
                pair_tables.append(pairs.assign(**tags))
                zone_tables.append(pair_counts(rows, rows[cols].to_numpy()//16, True).assign(**tags))
            for seed, col in zip(SEEDS, SEED_ACTIONS):
                row, pairs, _ = metrics(rows, [col], codes, draws)
                tags = dict(model=model, cohort=cohort, seed=seed)
                seeds.append(dict(**tags, **row))
                seed_pairs.append(pairs.assign(**tags))
            right, rdraw = stats['cql53', 'none']
            for policy, strength in POLICIES:
                left, ldraw = stats[policy, strength]
                lo, hi = ci(ldraw - rdraw)
                contrasts.append(dict(model=model, cohort=cohort, policy=policy, strength=strength,
                                      comparator='cql53_seed_mean', receipts=len(rows), matches=rows.match_id.nunique(),
                                      accuracy_difference=left-right, low=lo, high=hi))
    return dict(family=pd.DataFrame(families), seeds=pd.DataFrame(seeds), contrasts=pd.DataFrame(contrasts),
                pairs=pd.concat(pair_tables, ignore_index=True), zone_pairs=pd.concat(zone_tables, ignore_index=True),
                seed_pairs=pd.concat(seed_pairs, ignore_index=True))


def run(repo, output):
    import torch
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True, parents=True)
    if list(output.glob('cql_observed_*')):
        raise FileExistsError('Choose an output directory without existing cql_observed_* results')
    frames, audits = {}, []
    for model in MODELS:
        frame, audit = predict_model(repo, model)
        frames[model] = frame
        audits.append(audit)
    tables = summarize(frames)
    for name, table in tables.items():
        table.to_csv(output / f'cql_observed_{name}.csv', index=False)
    pd.concat(frames.values(), ignore_index=True).to_parquet(output / 'cql_observed_predictions.parquet',
                                                             index=False, compression='zstd')
    (output / 'cql_observed_audit.json').write_text(json.dumps(dict(models=audits, torch_version=str(torch.__version__),
        device='cpu', threads=1, seed_ids=SEEDS, interval='2000 paired whole-match resamples, fixed training seeds',
        bootstrap_seed=20261209, shot_order=SHOTS), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.repo.resolve(), args.output.resolve())
