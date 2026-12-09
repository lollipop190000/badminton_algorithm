"""Estimate response priors and audit them against observed single-stroke decisions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.estimate_markov_q import ACTION_TO_INDEX, MID_RALLY_ACTIONS, ORDER_COLUMNS, RALLY_COLUMNS


SHOTS = tuple(MID_RALLY_ACTIONS)
INCOMING = SHOTS + ('short_service', 'long_service')
PRIOR_MASS = 8.


def link_receipts(raw):
    """Link only consecutive strokes by opposite players, including terminal responses."""
    work = raw.sort_values(ORDER_COLUMNS).copy()
    if work.duplicated(ORDER_COLUMNS).any():
        raise ValueError('Duplicate observed stroke key')
    grouped = work.groupby(RALLY_COLUMNS, sort=False)
    work['incoming'] = grouped.shot_type_standardized.shift().map(dict(zip(INCOMING, range(len(INCOMING)))))
    work['receive_zone'] = grouped.shot_target_zone.shift()
    work['actual'] = work.shot_type_standardized.map(ACTION_TO_INDEX)
    valid = (grouped.stroke_no.diff().eq(1) & grouped.terminal.shift().eq(0)
             & grouped.hitter.shift().ne(work.hitter) & work.hitter.isin(['A', 'B'])
             & work.incoming.notna() & work.actual.notna() & work.receive_zone.isin(range(1, 17)))
    linked = work.loc[valid, [*ORDER_COLUMNS, 'split', 'incoming', 'receive_zone', 'actual']].copy()
    for col in ('incoming', 'receive_zone', 'actual'):
        linked[col] = linked[col].astype(int)
    return linked


def fit_priors(training):
    if not training.split.eq('train').all() or training.duplicated(ORDER_COLUMNS).any():
        raise ValueError('Training requires unique strokes from the training split')
    counts = np.zeros((16, len(INCOMING), len(SHOTS)), dtype=np.int64)
    np.add.at(counts, (training.receive_zone.to_numpy()-1, training.incoming, training.actual), 1)
    global_counts = counts.sum(axis=(0, 1))
    global_p = (global_counts + .5) / (global_counts.sum() + .5 * len(SHOTS))
    def shrink(x, prior):
        return (x + PRIOR_MASS * prior) / (x.sum(axis=-1, keepdims=True) + PRIOR_MASS)
    # Adjacent groups of four zones in the published 4 x 4 labeling.
    grouped = counts.reshape(4, 4, len(INCOMING), len(SHOTS)).sum(axis=1)
    strip = shrink(grouped.sum(axis=1), global_p)
    zone = shrink(counts.sum(axis=1), np.repeat(strip, 4, axis=0))
    strip_by_shot = shrink(grouped, strip[:, None, :])
    context = shrink(counts, (zone[:, None, :] + np.repeat(strip_by_shot, 4, axis=0)) / 2)
    return counts, zone, context


def receipt_audit(linked, frame, median_budget):
    rows=[]
    for split, receipts in linked.groupby('split'):
        cohorts={'consecutive_in_bounds':receipts}
        if split in ('validation','test'):
            decisions=frame.loc[frame.split.eq(split)]
            cohorts['ledger_suffix']=decisions
            cohorts['ledger_p50_p50']=feasible(decisions,median_budget,median_budget)
        for name, group in cohorts.items():
            smash=group.loc[group.incoming.eq(ACTION_TO_INDEX['smash'])]
            rows.append(dict(split=split,cohort=name,matches=group.match_id.nunique(),
                             unique_receipts=len(group),after_smash=len(smash),
                             actual_counter_smash=int(smash.actual.eq(ACTION_TO_INDEX['smash']).sum())))
    return pd.DataFrame(rows)


def score_frequencies(linked, zone, context):
    """Compare the two training distributions on exactly the same mid-rally receptions."""
    rows=[]
    mid=linked.loc[linked.split.isin(('validation','test')) & linked.incoming.lt(len(SHOTS))
                   & linked.stroke_no.ge(4)]
    for split, group in mid.groupby('split'):
        z=group.receive_zone.to_numpy()-1
        previous=group.incoming.to_numpy()
        actual=group.actual.to_numpy()
        for method, probabilities in [('zone',zone[z]),('incoming',context[z,previous])]:
            rows.append(dict(split=split,method=method,matches=group.match_id.nunique(),receipts=len(group),
                             accuracy=np.mean(probabilities.argmax(axis=1)==actual),
                             mean_negative_log_probability=-np.log(probabilities[np.arange(len(z)),actual]).mean()))
    return pd.DataFrame(rows)


def nonservice_frequency_check(linked):
    eligible=linked.loc[linked.incoming.lt(len(SHOTS)) & linked.stroke_no.ge(4)]
    training=eligible.loc[eligible.split.eq('train')]
    _,zone,context=fit_priors(training)
    summary=score_frequencies(eligible,zone,context)
    summary['training_receipts']=len(training)
    summary['training_matches']=training.match_id.nunique()
    return summary


def _log_gap(prob):
    return np.log(prob.max(axis=-1, keepdims=True) / prob)


def calibration_thresholds(scores, penalty):
    """First lambda where a more frequent shot catches the unadjusted best shot."""
    # scores are already maximized across supported target zones within each shot.
    top = scores.argmax(axis=1)
    rows = np.arange(len(top))
    advantage = scores[rows, top, None] - scores
    saved_penalty = penalty[rows, top, None] - penalty
    candidates = np.isfinite(scores) & (saved_penalty > 1.e-12)
    thresholds = np.full(scores.shape, np.inf)
    np.divide(advantage, saved_penalty, where=candidates, out=thresholds)
    return thresholds.min(axis=1)


def feasible(frame, own_budget, other_budget):
    use = frame.loc[(frame.own_load < own_budget) & (frame.other_load < other_budget)].copy()
    use['own_remaining'] = own_budget - use.own_load
    use['other_remaining'] = other_budget - use.other_load
    return use


def decide_strength(frame, kernel, policy, budget, context_gap):
    sample = feasible(frame[frame.split.eq('validation')], budget, budget)
    ratios = []
    for start in range(0, len(sample), 128):
        part = sample.iloc[start:start + 128]
        h = part.state_i.to_numpy(int)
        q = policy.action_values(h, np.ones(len(h), int), part.own_remaining.to_numpy(),
                                 part.other_remaining.to_numpy())
        q = np.where(kernel.masks[h], q, -np.inf).reshape(len(h), len(SHOTS), 16).max(axis=-1)
        ratios.extend(calibration_thresholds(q, context_gap[part.receive_zone-1, part.incoming]))
    sample['one_step_switch_threshold'] = ratios
    usable = sample[np.isfinite(sample.one_step_switch_threshold)]
    medians = usable.groupby('match_id').one_step_switch_threshold.median()
    strength = float(medians.median())
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError('The prespecified rule did not produce a finite positive strength')
    return strength, sample, medians


def prepare_observed(repo, runtime, out, kernel, ledger):
    from src.stamina_bellman_validate import load_validated_grid, policy_for_grid
    from src.budget_cql_contract import digest
    repo, out = Path(repo), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = {s: repo/'01_data_16zone/results/splits'/f'{s}.csv' for s in ('train','validation','test')}
    linked = pd.concat([link_receipts(pd.read_csv(p)) for p in inputs.values()], ignore_index=True)
    if linked.duplicated(ORDER_COLUMNS).any() or linked.groupby('match_id').split.nunique().max()!=1:
        raise ValueError('Cross-split stroke or match leakage')
    counts, zone, ctx = fit_priors(linked[linked.split.eq('train')])
    table = []
    for z, incoming, actual in np.ndindex(counts.shape):
        table.append((z+1, INCOMING[incoming], SHOTS[actual], counts[z,incoming,actual],
                      counts[z,incoming].sum(), counts[z,:,actual].sum(), counts[z].sum(),
                      zone[z,actual], ctx[z,incoming,actual]))
    pd.DataFrame(table, columns=['receive_zone','incoming','response','count','denominator',
                 'zone_count','zone_denominator','zone_probability','context_probability']).to_csv(out/'response_counts.csv',index=False)
    event = ledger.events.loc[ledger.events.split.isin(['validation','test']),
              [*ORDER_COLUMNS,'state_i','parity','state_D_A','state_D_B','action_index','split']]
    frame = event.merge(linked, on=[*ORDER_COLUMNS,'split'], validate='one_to_one', how='left')
    if (frame.incoming.isna().any() or not frame.incoming.between(0,len(SHOTS)-1).all()
            or not frame.actual.eq(frame.action_index).all() or not frame.receive_zone.eq(frame.state_i%16+1).all()):
        raise ValueError('The observed receipt does not match its logged decision state')
    frame['own_load'] = np.where(frame.parity.eq(1),frame.state_D_A,frame.state_D_B)
    frame['other_load'] = np.where(frame.parity.eq(1),frame.state_D_B,frame.state_D_A)
    receipt_audit(linked,frame,ledger.budgets[1]).to_csv(out/'receipt_audit.csv',index=False)
    score_frequencies(linked,zone,ctx).to_csv(out/'observed_frequency_scoring.csv',index=False)
    nonservice_frequency_check(linked).to_csv(out/'nonservice_frequency_sensitivity.csv',index=False)
    gap_ctx = _log_gap(ctx[:,:len(SHOTS)])
    grid = load_validated_grid('20261125-stamina-bellman-tier1-codex','M0_v2',50,50,1)
    try:
        strength, sample, medians = decide_strength(frame,kernel,policy_for_grid(kernel,grid),
                                                    ledger.budgets[1],gap_ctx)
    finally:
        if getattr(grid.values, '_mmap', None) is not None:
            grid.values._mmap.close()
    gap_zone = strength*_log_gap(zone[:, None, :])
    gap_ctx = strength*gap_ctx
    np.savez(out/'penalties.npz',zone=gap_zone,context=gap_ctx)
    frame.to_parquet(out/'observed.parquet',index=False)
    sample.to_parquet(out/'calibration_thresholds.parquet',index=False)
    medians.to_csv(out/'calibration_match_medians.csv')
    record = dict(strength=strength, unique_training_receipts=int(counts.sum()), pseudocount_mass=PRIOR_MASS,
        validation_eligible=len(sample), validation_finite=int(np.isfinite(sample.one_step_switch_threshold).sum()),
        validation_matches=len(medians), baseline_run='20261125-stamina-bellman-tier1-codex',
        budget_pair=[50,50], formula='median across matches of within-match median finite first switch threshold; comparison uses best supported target for each shot and context log probability ratio at historical continuation values',
        input_hashes={s:digest(p) for s,p in inputs.items()}, shot_order=SHOTS)
    (out/'calibration.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    return frame,gap_zone,gap_ctx,strength


def evaluate_logged(frame,p_focal,p_other,budget_focal,budget_other,choose,policy,out):
    """Evaluate each held-out decision as focal, using the canonical A policy."""
    use = feasible(frame,budget_focal,budget_other)
    action = np.asarray(choose(use.state_i.to_numpy(int),use.own_remaining.to_numpy(),
                               use.other_remaining.to_numpy(),use.incoming.to_numpy(int)))
    if action.shape != (len(use),) or not np.issubdtype(action.dtype,np.integer) or not np.all((action>=0)&(action<128)):
        raise ValueError('Invalid predicted actions')
    use['action'] = action
    use['predicted'] = action//16
    use['target_zone'] = action%16+1
    use['policy'] = policy
    use['p_focal'],use['p_other'] = p_focal,p_other
    dest = Path(out)/'logged'
    dest.mkdir(parents=True, exist_ok=True)
    use.to_parquet(dest/f'{policy}_p{p_focal}_p{p_other}.parquet',index=False)
    return len(use)
