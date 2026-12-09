"""Recompute the M0/M3 strength comparison from full, trial-paired Release data."""
import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.estimate_markov_q import MID_RALLY_ACTIONS
from src.incoming_rollout_summary import METRICS, PAIR_KEYS, RESP, verify_condition
from src.strength_rollout import MODELS, POLICIES, STRENGTHS
from src.strength_rollout_assets import CONFIGS, source_dirs


def contrasts():
    rows = [(('baseline','baseline'), config) for config in CONFIGS[1:]]
    rows.extend(((s,'zone'),(s,'incoming')) for s in STRENGTHS)
    rows.extend(((s0,p),(s1,p)) for p in POLICIES for s0,s1 in pairwise(STRENGTHS))
    return rows


def first_recommendations(raw, policy, cond):
    frame = pq.read_table(raw/policy/f'condition_{cond:02}'/'hits.parquet',
        columns=['condition','trial','stroke_no','controlled','hitter','selected_shot','target_zone'],
        filters=[('stroke_no','=',4)]).to_pandas().sort_values('trial')
    if (len(frame) != 20000 or not frame.controlled.all() or not frame.condition.eq(cond).all()
            or not frame.hitter.eq(('B','A')[cond%2]).all()):
        raise ValueError('First-action table is not the controlled fourth shot')
    np.testing.assert_array_equal(frame.trial,np.arange(len(frame)))
    return frame[['selected_shot','target_zone']].reset_index(drop=True)


def first_change(first, second):
    a = first.selected_shot.ne(second.selected_shot)
    z = first.target_zone.ne(second.target_zone)
    return dict(trials=len(a), changed_action=int((a|z).sum()), changed_shot=int(a.sum()),
                changed_target=int(z.sum()), only_target=int((z&~a).sum()))


def grouped_outcomes(frame, keys):
    # The denominator of the natural-terminal rate is the number of such rallies.
    # All 32 conditions contain 20,000 sampled openings and carry equal weight.
    group = frame.groupby(keys,sort=False)
    means = group[[*METRICS,'mean_penalty','regularized_value']].mean()
    counts = group[['rallies','strokes','natural_wins','natural_ends']].sum()
    tab = means.join(counts)
    tab['natural_conditional_win'] = tab.natural_wins / tab.natural_ends
    return tab.reset_index()


def summarize(results, raw, prior_results, prior_raw):
    condition_rows, pair_rows, change_rows = [], [], []
    response_counts = {}
    for model in MODELS:
        for cond in range(32):
            reference_keys = None
            outcomes, opening = {}, {}
            for strength,policy in CONFIGS:
                src, folder = source_dirs(results,raw,prior_results,prior_raw,model,strength,policy)
                rallies, scores, counts, strokes = verify_condition(folder,src,policy,cond)
                if reference_keys is None:
                    reference_keys = rallies[PAIR_KEYS]
                else:
                    pd.testing.assert_frame_equal(rallies[PAIR_KEYS],reference_keys,check_exact=True)
                outcomes[strength,policy] = scores
                opening[strength,policy] = first_recommendations(folder,policy,cond)
                key = model,strength,policy
                response_counts[key] = counts if key not in response_counts else response_counts[key].add(counts,fill_value=0)
                qa,qb,focal = rallies.qa[0],rallies.qb[0],rallies.focal[0]
                own,other = (qa,qb) if focal=='A' else (qb,qa)
                group = 'equal' if qa==qb else ('higher' if own>other else 'lower')
                wins = int(scores.natural_win.sum())
                ended = wins+int(scores.natural_loss.sum())
                condition_rows.append(dict(model=model,strength=strength,policy=policy,condition=cond,
                    qa=qa,qb=qb,focal=focal,focal_total_budget_group=group,rallies=len(rallies),strokes=strokes,
                    mean_penalty=rallies.penalty_total.mean(),regularized_value=rallies.payoff_minus_penalty.mean(),
                    **scores.mean().to_dict(),natural_wins=wins,natural_ends=ended,natural_conditional_win=wins/ended))
            for first,second in contrasts():
                info = dict(model=model,condition=cond,reference_strength=first[0],reference_policy=first[1],
                            strength=second[0],policy=second[1])
                delta = outcomes[second]-outcomes[first]
                for metric in METRICS:
                    mean,se = delta[metric].mean(),delta[metric].sem()
                    pair_rows.append(dict(**info,metric=metric,difference=mean,mc_se=se,low=mean-1.96*se,high=mean+1.96*se))
                change_rows.append(dict(**info,**first_change(opening[first],opening[second])))
            print(f'Verified {model} case {cond:02}', flush=True)
    conds = pd.DataFrame(condition_rows)
    pairs = pd.DataFrame(pair_rows)
    comparison_keys = ['model','reference_strength','reference_policy','strength','policy']
    stratified = pairs.groupby(comparison_keys+['metric'],sort=False)
    aggregate = stratified.difference.mean().to_frame()
    aggregate['mc_se'] = stratified.mc_se.agg(lambda s: np.sqrt(np.square(s).sum())/len(s))
    aggregate['low'] = aggregate.difference-1.96*aggregate.mc_se
    aggregate['high'] = aggregate.difference+1.96*aggregate.mc_se
    changes = pd.DataFrame(change_rows)
    first_counts = changes.groupby(comparison_keys,sort=False)[['trials','changed_action','changed_shot','changed_target','only_target']].sum()
    for label in ('changed_action','changed_shot','changed_target','only_target'):
        first_counts[label+'_rate'] = first_counts[label]/first_counts.trials
    freq=[]
    idx = pd.MultiIndex.from_product([MID_RALLY_ACTIONS,range(1,17),MID_RALLY_ACTIONS],names=RESP)
    for (model,strength,policy),counts in response_counts.items():
        frame=counts.reindex(idx,fill_value=0).astype(int).rename('recommendations').reset_index()
        frame['total_in_cell']=frame.groupby(RESP[:2]).recommendations.transform('sum')
        frame['rate']=frame.recommendations/frame.total_in_cell.replace(0,np.nan)
        freq.append(frame.assign(model=model,strength=strength,policy=policy))
    total=grouped_outcomes(conds,['model','strength','policy'])
    if len(total)!=14 or int(total.rallies.sum())!=8960000:
        raise ValueError('Expected 14 configurations with 640,000 trials each')
    return dict(strength_rollout_conditions=conds,strength_rollout_summary=total,
                strength_rollout_budget_groups=grouped_outcomes(conds,['model','strength','policy','focal_total_budget_group']),
                strength_rollout_paired_conditions=pairs,strength_rollout_paired=aggregate.reset_index(),
                strength_rollout_first_changes=first_counts.reset_index(),strength_rollout_first_conditions=changes,
                strength_rollout_response_all=pd.concat(freq,ignore_index=True))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('results','raw','prior-results','prior-raw','out'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    tables=summarize(args.results,args.raw,args.prior_results,args.prior_raw)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items():
        with (args.out/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
            frame.to_csv(f, index=False, lineterminator='\r\n')
