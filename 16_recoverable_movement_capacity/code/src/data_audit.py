"""Terminal labels, frozen clocks, ordered load reconstruction and train donors."""
from pathlib import Path
import json, sys, hashlib
import numpy as np
import pandas as pd

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'PUBLICATION_MANIFEST.json').is_file())
TOPIC=ROOT/'16_recoverable_movement_capacity'
OLD=ROOT/'15_fatigue_natural_transition/results/runs/20261201-natural-v3'
ENERGY=ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon'
KEY=['match_id','set_id','rally_id','stroke_no']
RALLY=KEY[:3]


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def classify(f):
    """Only actual raw-label values can enter the mapping (filled below in audit)."""
    reason=f.lose_reason_category.fillna('').astype(str).str.lower()
    raw=f.lose_reason_raw.fillna('').astype(str)
    win=f.hitter.eq(f.actual_rally_winner)
    event=np.full(len(f),'X',dtype=object)
    event[f.terminal.eq(0)]='C'
    # Exact category names are audited and exported, not invented raw labels.
    natural=reason.str.contains('out|net|fault',regex=True)|raw.str.contains('出界|掛網|未過網|犯規',regex=True)
    mis=reason.str.contains('misjudg')|raw.str.contains('誤判|判斷失誤',regex=True)
    landing=reason.str.contains('land|winner')|raw.str.contains('落地')
    event[f.terminal.eq(1)&natural&~win]='L'
    event[f.terminal.eq(1)&landing&win]='U'
    event[f.terminal.eq(1)&mis]='M'
    return event


def audit(out,external_frame=None):
    out.mkdir(parents=True,exist_ok=False)
    f=(pd.read_csv(ROOT/'01_data_16zone/results/processed/merged_elite_QF_SF_F.csv') if external_frame is None else external_frame.copy()).sort_values(KEY).reset_index(drop=True)
    f['shot_target_zone']=pd.to_numeric(f.shot_target_zone,errors='coerce').fillna(0).astype(int)
    splits=(pd.read_csv(ROOT/'01_data_16zone/results/splits/match_split_manifest.csv') if external_frame is None else f[['match_id','video']].drop_duplicates().assign(split='external_group_stage'))
    if splits.match_id.duplicated().any() or splits.video.duplicated().any():raise ValueError('Split video duplication')
    f=f.merge(splits[['match_id','split']],on='match_id',validate='many_to_one')
    if external_frame is None:clocks=pd.read_csv(OLD/'clock_audit.csv')
    else:
        rows=[]
        for name,g in f.groupby('match_id'):
            slope,intercept=np.polyfit(g.frame_num.astype(float),g.time_s.astype(float),1)
            estimated=1/slope;rates=np.array([25.,30000/1001,30.]);fps=rates[np.argmin(abs(rates-estimated))]
            err=float(np.median(abs(g.time_s-(slope*g.frame_num+intercept))))
            rows.append(dict(match_id=name,fps=fps,clock_valid=bool(abs(estimated-fps)<.02 and err<.6),estimated_fps=estimated,timestamp_median_error_s=err))
        clocks=pd.DataFrame(rows)
    f=f.merge(clocks[['match_id','fps','clock_valid']],on='match_id',validate='many_to_one')
    f['class']=classify(f)
    t=f[f.terminal.eq(1)].copy()
    t['reason']=t.lose_reason_raw.fillna('<MISSING>')
    t.groupby(['dataset','split','reason','lose_reason_category','class'],dropna=False).size().rename('n').reset_index().to_csv(out/'terminal_reason_audit.csv',index=False)
    for name,cols in [('player',['player_A','player_B']),('shot',['shot_type_standardized']),('length',['rally_local'])]:
        q=t.copy()
        if name=='length':
            lens=f.groupby(RALLY).size().rename('length');q=q.merge(lens,on=RALLY);cols=['length']
        q.groupby(['split','reason','class']+cols,dropna=False).size().rename('n').reset_index().to_csv(out/f'terminal_by_{name}.csv',index=False)
    mapping=t[['reason','lose_reason_category','class']].fillna('<MISSING>').drop_duplicates().to_dict('records')
    write_json(out/'terminal_label_mapping.json',mapping)
    if external_frame is None:excluded=pd.read_csv(OLD/'excluded_rallies.csv')
    else:
        bad=[]
        for key,r in f.groupby(RALLY,sort=False):
            ok=(np.array_equal(r.stroke_no,np.arange(1,len(r)+1)) and r.actual_rally_winner.isin(['A','B']).all()
                and r.actual_rally_winner.nunique()==1 and not r.hitter.eq(r.hitter.shift()).any()
                and r.terminal.sum()==1 and r.terminal.iloc[-1]==1 and r.clock_valid.all()
                and r.frame_num.diff().iloc[1:].gt(0).all()
                and np.isfinite(r[['player_x','player_y','opponent_x','opponent_y']].to_numpy(float)).all())
            if not ok:bad.append(dict(zip(RALLY,key)))
        excluded=pd.DataFrame(bad,columns=RALLY)
    invalid=pd.MultiIndex.from_frame(excluded[RALLY])
    f['valid']=~pd.MultiIndex.from_frame(f[RALLY]).isin(invalid)
    g=f.groupby(RALLY,sort=False)
    f['dt']=(g.frame_num.shift(-1)-f.frame_num)/f.fps
    f['next_zone']=g.shot_target_zone.shift(-1) # diagnostic only; outgoing reception is CURRENT target
    f['next_zone']=f.shot_target_zone
    for k in (1,2,3): f[f'z{4-k}']=g.shot_target_zone.shift(k).fillna(0).astype(int)
    f['state']=(f.z1-1)*256+(f.z2-1)*16+f.z3-1
    f['actor']=np.where(f.hitter.eq('A'),f.player_A,f.player_B)
    f['receiver']=np.where(f.hitter.eq('A'),f.player_B,f.player_A)
    f['event']=np.where(f.terminal.eq(0),2,np.where(f.hitter.eq(f.actual_rally_winner),1,0))
    # Only archived source classes are modeled; M/X stay in audit and out of main fit.
    f['eligible']=f.valid&f.stroke_no.ge(4)&f[['z1','z2','z3']].ge(1).all(axis=1)&f['class'].isin(['C','L','U'])
    sys.path.insert(0,str(ROOT/'11_integrated_transition_energy/code'))
    sys.path.insert(0,str(ROOT/'04_markov_parity/code'))
    from src.integrated_energy.models import portable,predict_distance,predict_kinematics
    model=json.loads((ENERGY/'transfer_models.json').read_text())
    denom=model['normalization']['denominator']
    shots=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg
    for p,prefix in [('A','player'),('B','opponent')]:
        xy=f[[prefix+'_x',prefix+'_y']].to_numpy()
        nxt=g[[prefix+'_x',prefix+'_y']].shift(-1).to_numpy()
        q=pd.DataFrame(dict(d=np.linalg.norm(nxt-xy,axis=1),dt=f.dt,
            role=np.where(f.hitter.eq(p),'hitter','receiver'),shot_type=f.shot_type_standardized))
        qp=portable(q,model['distance']['contract'])
        L=predict_distance(model['distance'],qp)
        eq,comp=predict_kinematics(model['kinematic'],qp,L,model['beta'],denom)
        # Original numerator identity, NOT difference of normalized total costs.
        if 'correction_m' in comp:B=comp['correction_m']
        elif all(k in comp for k in ['Xv_m','Xplus_m','Xminus_m','Xcurve_m']):
            B=np.column_stack([comp[k] for k in ['Xv_m','Xplus_m','Xminus_m','Xcurve_m']])@np.asarray(model['beta'])
        else:raise ValueError('Selected model does not identify B separately from length')
        observed=f.terminal.eq(0)&np.isfinite(f.dt)&f.dt.gt(0)&np.isfinite(q.d)
        f['cL_'+p]=np.where(observed,19.985*L,np.nan)
        f['B_'+p]=np.where(observed,B,np.nan)
        f['cshot_'+p]=np.where(f.hitter.eq(p),f.shot_type_standardized.map(shots).fillna(0),0.)
        f['fallback_'+p]=qp.feature_fallback
        if np.any(B<0):raise ValueError('Negative kinematic correction')
        f['M3_'+p]=np.where(observed,19.985*eq,np.nan)
    for role,a,b in [('H','A','B'),('R','B','A')]:
        for c in ['B','cL','cshot']:
            f[f'{c}_{role}']=np.where(f.hitter.eq('A'),f[f'{c}_{a}'],f[f'{c}_{b}'])
    f['next_zone_valid']=f.next_zone.between(1,16)
    f['interval_valid']=f['class'].eq('C')&f.valid&f.next_zone_valid&np.isfinite(f[['cL_A','cL_B','B_A','B_B','dt']]).all(axis=1)
    # Full per-stroke ledger: no derived data presented as raw trajectories.
    cols=KEY+['dataset','split','video','hitter','actor','receiver','class','event','eligible','valid','interval_valid','terminal','state','z1','z2','z3','next_zone','shot_type_standardized','fps','dt','player_x','player_y','opponent_x','opponent_y','target_landing_x_center_m','target_landing_y_center_m']+[c for c in f if c.startswith(('B_','cL_','cshot_','M3_','fallback_'))]
    f[cols].to_parquet(out/'stroke_loads.parquet',index=False,compression='zstd')
    f.loc[f['class'].eq('C'),cols].to_parquet(out/'return_success_events.parquet',index=False,compression='zstd')
    f.loc[f['class'].eq('U'),cols].to_parquet(out/'return_failure_candidates.parquet',index=False,compression='zstd')
    a=t[KEY+['video','frame_num','shot_type_standardized','hitter','class']].copy()
    a['contact_verified']=False;a['trajectory_available_locally']=False;a['landing_frame_observed']=False
    a['subclass']='UNREVIEWED';a['fatigue_cause']='UNIDENTIFIED'
    a.to_parquet(out/'terminal_trajectory_audit.parquet',index=False)
    audit_info=dict(n_strokes=len(f),n_matches=f.match_id.nunique(),n_rallies=f.groupby(RALLY).ngroups,
        classes=f['class'].value_counts().to_dict(),terminal_reason_raw=t.reason.value_counts().to_dict(),
        eligible=int(f.eligible.sum()),valid_intervals=int(f.interval_valid.sum()),
        high_confidence_capacity_failure_labels=0,verified_terminal_landing_times=0,
        unknown_terminal_class=int(t['class'].eq('X').sum()),fps=clocks.fps.value_counts().to_dict(),
        normalization_denominator=denom,beta=model['beta'],B_source=model['kinematic_model_id'],
        primary_scope='existing elite QF/SF/F subset; not entire upstream dataset',
        historical_test_reused=True,
        preserved_cost_tables=[dict(file=x.name,bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in [ENERGY/'C_M0_v2.parquet',ENERGY/'C_M3_v2.parquet']])
    write_json(out/'data_audit.json',audit_info)
    clocks.to_csv(out/'clock_audit.csv',index=False)
    return f


def donors(f,out):
    """Joint per-zone conditional quantiles from successful TRAIN intervals only.

    These are performed-load donor distributions. They do not identify the
    missing flight time or minimum movement of a terminal failed reception.
    """
    train=f[f.split.eq('train')&f.interval_valid&f.stroke_no.ge(4)&f.z3.ge(1)].copy()
    shots=sorted(s for s in train.shot_type_standardized.unique() if 'service' not in s)
    cols=['cL_H','cL_R','B_H','B_R','dt']
    records=[];arrays=np.empty((16,len(shots),16,3,5));support=np.zeros((16,len(shots),16),int)
    for z in range(16):
        for a,s in enumerate(shots):
            for j in range(16):
                part=train[(train.z3==z+1)&(train.shot_type_standardized==s)&(train.next_zone==j+1)]
                n=len(part);support[z,a,j]=n
                level='last_zone_shot_next_zone'
                if n<5:
                    part=train[(train.shot_type_standardized==s)&(train.next_zone==j+1)];level='shot_next_zone'
                if len(part)<5:part=train[train.shot_type_standardized==s];level='shot'
                # Rank rows by receiver demand and choose actual joint donors, preserving dt/load correlation.
                part=part.sort_values('B_R')
                ix=np.minimum((np.array([.1,.5,.9])*(len(part)-1)).astype(int),len(part)-1)
                picked=part.iloc[ix]
                arrays[z,a,j]=picked[cols].to_numpy()
                for q,(_,row) in zip([.1,.5,.9],picked.iterrows()):
                    records.append(dict(last_zone=z+1,shot=s,next_zone=j+1,donor_quantile=q,
                        support_exact=n,backoff=level,donor_match=row.match_id,donor_rally=row.rally_id,
                        **{c:row[c] for c in cols}))
    pd.DataFrame(records).to_parquet(out/'latent_demand_donors.parquet',index=False,compression='zstd')
    np.savez_compressed(out/'donor_kernel.npz',shots=np.array(shots),loads=arrays,support=support)
    terminal=f[f['class'].eq('U')][KEY+['split','state','z3','shot_type_standardized']].copy()
    for c in ['B_req_lower_physical','B_req_upper_physical','landing_dt_observed']:terminal[c]=np.nan
    terminal['method']='latent successful-train donors; conditional scenario, not measured terminal demand'
    terminal['physical_bounds_identified']=False
    terminal.to_parquet(out/'terminal_demand_estimates.parquet',index=False,compression='zstd')
    return shots,arrays
