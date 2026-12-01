"""Verify frozen coefficients/predictions and add descriptive uncertainty; never refit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from natural_policy import f0_events
from natural_transition import ROOT,TOPIC,record,write_json


def verify(out):
    pred=pd.read_parquet(out/'predictions.parquet')
    features=pd.read_parquet(out/'audited_features.parquet')
    f=features[features.analysis_eligible].reset_index(drop=True)
    selected=json.loads((out/'selection_frozen.json').read_text())
    coef=json.loads((out/'fitted_coefficients.json').read_text())
    protocol=json.loads((TOPIC/'code/configs/natural_protocol.json').read_text())
    shots=sorted(f.shot_type_standardized.unique())
    mapped=f.shot_type_standardized.map({s:i for i,s in enumerate(shots)}).to_numpy(int)
    expected=f0_events(coef,shots)[f.state.to_numpy(int),mapped]
    actual=pred[pred.model.eq('F0')][['p_L','p_W','p_C']].to_numpy()
    difference=float(abs(expected-actual).max())
    if difference>1e-12:raise AssertionError('Frozen F0 coefficient reload mismatch')
    mass=float(abs(pred[['p_L','p_W','p_C']].sum(axis=1)-1).max())
    if mass>1e-12 or pred[['p_L','p_W','p_C']].min().min()<0:raise AssertionError('Probability mass')
    split=pd.read_csv(out/'split_manifest.csv')
    if split.match_id.duplicated().any() or split.video.duplicated().any():raise AssertionError('split overlap')
    row_counts=pred.groupby('model').size()
    if not row_counts.eq(len(f)).all():raise AssertionError('Unequal model row sets')
    classification=[]
    for (model,cohort),p in pred.groupby(['model','split']):
        precision,recall,f1,support=precision_recall_fscore_support(p.event,p[['p_L','p_W','p_C']].to_numpy().argmax(axis=1),labels=[0,1,2],zero_division=0)
        for j,label in enumerate(['L','W','C']):classification.append(dict(model=model,split=cohort,event=label,n=int(support[j]),precision=precision[j],recall=recall[j],f1=f1[j]))
    pd.DataFrame(classification).to_csv(out/'classification_diagnostics.csv',index=False)
    # Whole-match bootstrap of calibration bin frequencies; no model or bin tuning.
    p=pred[(pred.model==selected['selected'])&(pred.split=='test')].copy()
    matches=sorted(p.match_id.unique());index={m:i for i,m in enumerate(matches)}
    mi=p.match_id.map(index).to_numpy();rng=np.random.default_rng(protocol['seed'])
    draw=rng.integers(len(matches),size=(protocol['bootstrap_matches'],len(matches)))
    cal=[];ece=[]
    for j,label in enumerate(['L','W','C']):
        prob=p['p_'+label].to_numpy();bins=np.minimum((prob*10).astype(int),9);observed=p.event.eq(j).to_numpy()
        weighted_error=0.
        for b in range(10):
            mask=bins==b
            if not mask.any():continue
            n=np.bincount(mi[mask],minlength=len(matches));yes=np.bincount(mi[mask],weights=observed[mask],minlength=len(matches))
            denom=n[draw].sum(axis=1);num=yes[draw].sum(axis=1);valid=denom>0
            lo,hi=np.quantile(num[valid]/denom[valid],[.025,.975])
            predicted=float(prob[mask].mean());rate=float(observed[mask].mean())
            weighted_error+=int(mask.sum())*abs(predicted-rate)/len(p)
            cal.append(dict(event=label,bin=b,n=int(mask.sum()),predicted=predicted,observed=rate,low95=lo,high95=hi,valid_bootstrap=int(valid.sum())))
        ece.append(dict(event=label,ECE=weighted_error))
    pd.DataFrame(cal).to_csv(out/'calibration_match_uncertainty.csv',index=False)
    pd.DataFrame(ece).to_csv(out/'calibration_ece.csv',index=False)
    # Preserve all pre-existing topic files by checking their main inventory, not trusting git status alone.
    base='ba8ee6c5429f1fa45ca5d107865196bdb08e086d'
    manifest=json.loads(subprocess.check_output(['git','show',base+':PUBLICATION_MANIFEST.json'],cwd=ROOT,text=True))
    preserved=[]
    for item in manifest['file_inventory']:
        name=item['path']
        if len(name.split('/'))>1 and name[:2].isdigit():
            path=ROOT/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise AssertionError('Existing artifact changed: '+name)
            preserved.append(item)
    write_json(out/'existing_research_integrity.json',dict(base_main=base,verified_files=len(preserved),verified_bytes=sum(x['bytes'] for x in preserved),all_original_topic_hashes_match=True))
    # Only identified axes are present in the policy; no pretend continuous-grid sensitivity.
    mc=pd.read_csv(out/'policy_mc.csv');validmc=bool((mc.error<=4*mc.standard_error+1e-5).all())
    diagnostics=json.loads((out/'policy_validation.json').read_text())
    checks=dict(coefficient_reload_max_abs_error=difference,probability_mass_max_abs_error=mass,
                match_and_video_split_overlap=0,equal_model_row_sets=True,monte_carlo_within_4SE=validmc,
                censored_count=int(mc.censored.sum()),policy_no_exhaustion=diagnostics['no_exhaustion'],
                existing_research_preserved=True,new_independent_transition_test=False,
                fit_selection='F0 chosen on validation before reused-test metrics',
                primary_fatigue_effect_verified=False)
    if not validmc:raise AssertionError('Monte Carlo tolerance')
    write_json(out/'verification.json',checks)
    return checks


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    out=TOPIC/'results/runs'/args.run_id
    print(json.dumps(verify(out),indent=2))
