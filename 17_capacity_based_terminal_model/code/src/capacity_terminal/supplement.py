"""Frozen-parameter ancillary checks, with no test-driven re-selection."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
from . import TOPIC,PRIOR,write_json
from .fitting import load,score
from .model import Parameters,replay,probabilities,DemandCDF,classification,advance
from .demand import transfer

def run(out):
    if (out/'supplement_completed.json').exists():return
    f,k,d,dest,base=load(out);fr=json.loads((out/'C_selection_frozen.json').read_text());p=Parameters(**fr['choices']['long_short']['parameters']);E,S,m,aa=replay(f,p)
    cdf=DemandCDF(d['loads'],float(d['sigma']));pr,_=probabilities(f,base,dest,cdf,S)
    general=f.valid&f.stroke_no.ge(4)&f.state.between(0,4095)&f.action.ge(0)&f.split.eq('test')
    rows=[]
    for label,classes in [('C_L_U',['C','L','U']),('plus_M',['C','L','U','M']),('plus_M_X',['C','L','U','M','X'])]:
        use=(general&f['class'].isin(classes)).to_numpy()
        for name,pred in [('A',base),('C_replace_long_short',pr)]:rows.append(dict(model=name,inclusion=label,**score(f.event.to_numpy(int)[use],pred[use])))
    pd.DataFrame(rows).to_csv(out/'ambiguous_label_sensitivity.csv',index=False)
    legacy=np.load(PRIOR/'donor_kernel.npz')['loads'];oldcdf=DemandCDF(legacy,float(d['sigma']));oldpr,_=probabilities(f,base,dest,oldcdf,S);use=(general&f['class'].isin(['C','L','U'])).to_numpy()
    write_json(out/'legacy_three_donor_comparison.json',dict(model='frozen_new_long_short_with_PR29_three_donors',**score(f.event.to_numpy(int)[use],oldpr[use])))
    # Same total movement/time in opposite orders, derived from actual joint donors.
    joint=d['loads'].reshape(-1,11,5).mean(0);low=joint[1];high=joint[9];order=[]
    for name,seq in [('low_then_high',[low,high]),('high_then_low',[high,low])]:
        ee=p.E0;ss=p.S0
        for row in seq:ee,ss,ok=advance(ee,ss,row[1],row[3],row[4],p)
        order.append(dict(order=name,total_cL=sum(r[1] for r in seq),total_B=sum(r[3] for r in seq),total_dt=sum(r[4] for r in seq),final_E=float(ee),final_S=float(ss),scope='joint-donor order scenario; teacher-forced resource arithmetic, not real strategy evidence'))
    pd.DataFrame(order).to_csv(out/'equal_total_different_order.csv',index=False)
    # BFMD unknown shot sensitivity is bounded by the eight frozen shot coefficients.
    bf=pd.read_parquet(out/'bfmd_transfer_comparison.parquet');values=[]
    for shot in k['shots']:
        _,B=transfer(bf.demand_distance_proxy_m.to_numpy(),bf.bounce_dt_s.to_numpy(),np.repeat('receiver',len(bf)),np.repeat(shot,len(bf)));values.append(B)
    bf['B_unknown_shot_min']=np.min(values,axis=0);bf['B_unknown_shot_max']=np.max(values,axis=0)
    bf.to_parquet(out/'bfmd_transfer_comparison.parquet',index=False)
    f[f['class'].eq('U')&f.B_req.isna()].assign(detailed_reason=lambda g:np.where(g.action.lt(0),'unsupported_service_action','destination_zone_missing_or_invalid')).groupby('detailed_reason').size().rename('n').reset_index().to_csv(out/'failure_exclusion_detail.csv',index=False)
    write_json(out/'supplement_completed.json',dict(no_refitting=True,ambiguity_inclusion=3,legacy_donors=3,bfmd_unknown_shots=8))


def coordinate_extension(out):
    """Coordinate proxies for invalid zone keys, outside the primary frozen fit."""
    if (out/'coordinate_terminal_extension.parquet').exists():return
    f,k,d,dest,base=load(out);train=f[f.split.eq('train')&f.interval_valid]
    by_shot=train.groupby('shot_type_standardized').dt.mean()
    dt=f.dt_req.fillna(f.shot_type_standardized.map(by_shot))
    distance=np.maximum(0,f.landing_distance_m.to_numpy()-.5)
    L,B=transfer(distance,dt.to_numpy(),np.repeat('receiver',len(f)),f.shot_type_standardized)
    use=f['class'].eq('U');fr=json.loads((out/'C_selection_frozen.json').read_text())
    p=Parameters(**fr['choices']['long_short']['parameters']);E,S,m,ar=replay(f,p)
    h=f.hitter.eq('B').to_numpy(int);sr=S[np.arange(len(f)),1-h]
    q=f.loc[use,['match_id','set_id','rally_id','stroke_no','split','valid','state','next_zone','shot_type_standardized','B_req','landing_distance_m']].copy()
    q['coordinate_B_req']=B[use];q['coordinate_L_req']=L[use];q['estimated_dt']=dt[use]
    q['time_backoff']=np.where(f.loc[use,'dt_req'].notna(),'existing_z3_shot_zone_time','train_shot_mean')
    q['pattern_available']=q.B_req.notna();q['service_extrapolation']=q.shot_type_standardized.str.contains('service')
    q['valid_zone']=q.next_zone.between(1,16);q['available_receiver_S']=sr[use];q['coordinate_margin']=sr[use]-B[use]
    q['scope']='terminal coordinate proxy; prior common-pattern resource path; not refit; invalid-zone/service extrapolation flagged'
    q.to_parquet(out/'coordinate_terminal_extension.parquet',index=False,compression='zstd')
    write_json(out/'coordinate_extension_summary.json',dict(n=len(q),coordinate_estimated=int(q.coordinate_B_req.notna().sum()),additional_beyond_pattern=int((~q.pattern_available&q.coordinate_B_req.notna()).sum()),service_extrapolations=int(q.service_extrapolation.sum()),invalid_zone=int((~q.valid_zone).sum()),primary_fit_changed=False))


if __name__=='__main__':
    out=TOPIC/'results/runs/20261202-replace-v1';run(out);coordinate_extension(out)
