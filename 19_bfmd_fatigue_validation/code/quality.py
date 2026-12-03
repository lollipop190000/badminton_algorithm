"""Supplementary data-quality audit independent of fitted outer-test outcomes."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from data import *
from engine import DEFAULT_RUN


def main():
    run=DEFAULT_RUN;out=run/'quality';out.mkdir(exist_ok=True)
    d=pd.read_parquet(run/'events.parquet');old=pd.read_parquet(OLD/'motion_features.parquet');r=pd.read_csv(run/'rally_audit.csv')
    old_summary=old.groupby('rally_id').agg(intervals=('stroke_no','max'),complete_both=('feature_valid','all'),match=('match_name','first'))
    old_summary.to_csv(out/'historical_complete_cases.csv')
    raw_schema=json.loads((OLD/'bfmd_schema_audit.json').read_text())
    raw_hits=sum(x['hit_events'] for x in raw_schema['matches'])
    meta_rallies=sum(x['metadata_rallies'] for x in raw_schema['matches'])
    summary=dict(raw_recorded_hits=raw_hits,accepted_hits=len(d),excluded_hits=raw_hits-len(d),metadata_rallies=meta_rallies,reconstructed_rallies=d.rally_id.nunique(),historical_retrospective_complete_rallies_4plus=int(((old_summary.intervals>=3)&old_summary.complete_both).sum()),historical_complete_matches=int(old_summary[(old_summary.intervals>=3)&old_summary.complete_both].match.nunique()),causal_complete_rallies_4plus=int(((r.n_hits>=4)&r.complete_pair).sum()),accepted_terminal_labels=int((d.terminal&(d.event>=0)).sum()),eligible_strokes=int((d.valid_event&(d.action<8)&((d.event!=2)|(d.next_action<8))).sum()),unavailable=['landing labels matching ShuttleSet','true failed movement demand','maximum physiological speed/capacity','physiological energy ground truth','online provenance of inferred release annotations'],common_state_limitation='ten standardized shot categories and three previous shot types; no spatial state equivalence claimed')
    dump(out/'counts.json',summary)
    r['length_group']=pd.cut(r.n_hits,[0,3,6,10,20,40,np.inf])
    by=r.groupby('length_group',observed=True).agg(n_rallies=('rally_id','size'),complete_pair=('complete_pair','mean'),mean_missing_intervals=('missing_transitions','mean'),mean_length=('n_hits','mean'))
    by.to_csv(out/'missing_by_rally_length.csv')
    q=old.copy();q['intensity_bin']=pd.qcut(q.speed_mean,5,duplicates='drop')
    q.groupby('intensity_bin',observed=True).agg(n=('feature_valid','size'),complete=('feature_valid','mean'),coverage=('tracking_coverage','mean'),mean_speed=('speed_mean','mean')).to_csv(out/'missing_by_partial_speed.csv')
    q.groupby(['shot_type','role'],observed=True).agg(n=('feature_valid','size'),complete=('feature_valid','mean'),coverage=('tracking_coverage','mean')).to_csv(out/'missing_by_task.csv')
    oldcost=[]
    swing=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg
    for p in (0,1):
        z=old[old.player==('A' if p==0 else 'B')].copy();z['match']=z.match_name
        z['old_cost']=KAPPA*(z.L_m+z[['Xv_m','Xplus_m','Xminus_m','Xcurve_m']].to_numpy()@BETA)+z.shot_type.map(swing).fillna(swing.mean())*z.role.eq('hitter')
        z=z.merge(d[['match','game','rally','stroke_no',f'cost{p}',f'd{p}']],on=['match','game','rally','stroke_no'],how='inner',validate='one_to_one')
        z['new_cost']=z[f'cost{p}'];z['raw_d']=z[f'd{p}'];z['player_id']=p
        oldcost.append(z[['match','rally_id','stroke_no','player_id','old_cost','new_cost','L_m','straight_displacement_m','raw_d','tracking_coverage','speed_mean','speed_peak']])
    pd.concat(oldcost,ignore_index=True).to_parquet(out/'filter_cost_comparison.parquet',index=False,compression='zstd')
    source=OLD/'filter_threshold_sensitivity.parquet'
    if source.exists():
        f=pd.read_parquet(source)
        cols=[c for c in ('L_m','T_move_s','Xcurve_m') if c in f]
        f.groupby(['method','threshold'],observed=True)[cols].agg(['count','mean','median']).to_csv(out/'historical_filter_sensitivity.csv')
    # Explicit independent measurement: preserve exact source SHA256 of all annotations.
    manifest=json.loads((ROOT/'08_bfmd_kinematics/results/source_audit/download_audit.json').read_text())
    wanted={'metadata','court','court_perframe','player_bbox','pose','hit_inferred','shot_type'}
    raw=[x for x in manifest['files'] if x['path'].replace('\\','/').split('/')[-2] in wanted]
    dump(out/'raw_inputs.json',dict(files=raw,n_files=len(raw),total_bytes=sum(x['bytes'] for x in raw),validation='download_raw.py verifies SHA256 before atomic rename; videos not required'))
    print(summary)


if __name__=='__main__':main()
