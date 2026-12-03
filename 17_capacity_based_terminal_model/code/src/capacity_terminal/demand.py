"""Outcome-blind frozen table mapping; train-only joint demand distributions."""
import json
import numpy as np
import pandas as pd
from scipy.special import ndtri
from . import ROOT,PRIOR,ENERGY,NATURAL,KEY,RALLY,write_json,digest

LOADS=['cL_H','cL_R','B_H','B_R','dt']

def transfer(d,dt,role,shots):
    """Exact frozen study11 Gamma links, including bounded regression features."""
    model=json.loads((ENERGY/'transfer_models.json').read_text())
    def design(m):
        con=m['contract'];dd=np.clip(d,con['d']['low'],con['d']['high'])
        tt=np.clip(dt,con['dt']['low'],con['dt']['high'])
        names=m['feature_names'];col={'intercept':np.ones(len(d)),
          'log_d_plus_0.1':np.log(dd+.1),'log_interval_seconds':np.log(tt),
          'hitter':np.asarray(role)=='hitter'}
        return np.column_stack([col[n] if n in col else np.asarray(shots)==n[5:] for n in names])
    L=np.asarray(d)+np.exp(design(model['distance'])@model['distance']['coef'])
    B=np.exp(design(model['kinematic'])@model['kinematic']['coef']['correction_m'])
    return L,B

def context_parts(train,shots):
    """Existing z3/a/j -> a/j -> a hierarchy; joint rows stay intact."""
    exact={k:g for k,g in train.groupby(['z3','shot_type_standardized','next_zone'])}
    aj={k:g for k,g in train.groupby(['shot_type_standardized','next_zone'])}
    aa={k:g for k,g in train.groupby('shot_type_standardized')}
    def part(z,s,j):
        p=exact.get((z,s,j));n=0 if p is None else len(p);level='z3_shot_zone'
        if n<5:p=aj.get((s,j));level='shot_zone'
        if p is None or len(p)<5:p=aa.get(s);level='shot'
        return p,n,level
    return part

def map_table(f):
    """Archive parity r=1 means A hits; receiver is B (reverse for r=0)."""
    cols=['i','j','r','s','player','next_zone','C_movement_J_per_kg','estimated_L_m','conditioning_distance_m','support_n','n_exact','fallback_level']
    t=pd.read_parquet(ENERGY/'C_M3_v2.parquet',columns=cols)
    den=json.loads((ENERGY/'transfer_models.json').read_text())['normalization']['denominator']
    t['B_table']=den*t.C_movement_J_per_kg/19.985-t.estimated_L_m
    if t.B_table.min() < -1e-10:raise ValueError('Negative B recovered from numerator')
    t['B_table']=t.B_table.clip(lower=0)
    q=f[['state','hitter','shot_type_standardized','next_zone']].copy()
    q['i']=q.state;q['j']=(q.state*16+q.next_zone-1)%4096
    q['r']=np.where(q.hitter.eq('A'),1,0);q['s']=q.shot_type_standardized
    out={}
    for role in ['H','R']:
        q['player']=np.where(q.hitter.eq('A'),'A','B') if role=='H' else np.where(q.hitter.eq('A'),'B','A')
        m=q.merge(t,on=['i','j','r','s','player','next_zone'],how='left',validate='many_to_one')
        for src,dst in [('B_table','B'),('estimated_L_m','L'),('conditioning_distance_m','d'),('support_n','support'),('n_exact','exact'),('fallback_level','level')]:out[f'table_{dst}_{role}']=m[src].to_numpy()
    return out

def estimate(out):
    f=pd.read_parquet(PRIOR/'stroke_loads.parquet').sort_values(KEY).reset_index(drop=True)
    # Observed columns retained verbatim; no terminal cost is written into B_A/B_B.
    for name,values in map_table(f).items():f[name]=values
    k=np.load(NATURAL/'natural_kernel.npz');shots=list(k['shots'])
    f['action']=pd.Categorical(f.shot_type_standardized,categories=shots).codes
    train=f[f.split.eq('train')&f.interval_valid&f.action.ge(0)].copy()
    part=context_parts(train,shots);stats={};nodes=np.empty((16,8,16,11,5));support=np.zeros((16,8,16),int)
    rows=[]
    for z in range(1,17):
        for a,s in enumerate(shots):
            for j in range(1,17):
                p,n,level=part(z,s,j);v=p.sort_values('B_R');ix=np.rint((np.arange(11)+.5)/11*(len(v)-1)).astype(int)
                nodes[z-1,a,j-1]=v.iloc[ix][LOADS].to_numpy();support[z-1,a,j-1]=n
                vals=p.B_R.to_numpy();stats[z,a,j]=(p[LOADS].mean().to_numpy(),np.quantile(vals,[.1,.25,.5,.75,.9,.95]),n,len(p),level)
                rows.append(dict(z3=z,shot=s,j=j,support_exact=n,support_used=len(p),backoff=level,
                  B_mean=vals.mean(),B_median=np.median(vals),B_q10=np.quantile(vals,.1),B_q25=np.quantile(vals,.25),B_q75=np.quantile(vals,.75),B_q90=np.quantile(vals,.9),B_q95=np.quantile(vals,.95)))
    pd.DataFrame(rows).to_csv(out/'donor_contexts.csv',index=False)
    for name in ['donor_B_mean','donor_B_q10','donor_B_q25','donor_B_median','donor_B_q75','donor_B_q90','donor_B_q95','donor_dt','donor_L_R','donor_cL_H','donor_B_H','support_exact','support_used']:
        f[name]=np.nan
    f['backoff']='unavailable'
    # Partial histories during opening strokes use z3 when available, else a/j pooled.
    for (z,a,j),ids in f[f.action.ge(0)&f.next_zone.between(1,16)].groupby(['z3','action','next_zone']).groups.items():
        zz=max(1,int(z));v,qs,n,used,lev=stats[zz,int(a),int(j)]
        if z==0:
            p,_,_=part(0,shots[int(a)],int(j));v=p[LOADS].mean().to_numpy();qs=np.quantile(p.B_R,[.1,.25,.5,.75,.9,.95]);n=0;used=len(p);lev='opening_shot_zone_or_shot'
        f.loc[ids,['donor_B_mean','donor_B_q10','donor_B_q25','donor_B_median','donor_B_q75','donor_B_q90','donor_B_q95','donor_dt','donor_L_R','donor_cL_H','donor_B_H','support_exact','support_used']]=[v[3],*qs,v[4],v[1]/19.985,v[0],v[2],n,used]
        f.loc[ids,'backoff']=lev
    f['B_req']=f.table_B_R.fillna(f.donor_B_mean)
    f['L_req']=f.table_L_R.fillna(f.donor_L_R)
    f['B_req_H']=f.table_B_H.fillna(f.donor_B_H)
    f['cL_req_H']=f.table_L_H.mul(19.985).fillna(f.donor_cL_H)
    f['dt_req']=f.donor_dt
    f['estimate_method']=np.where(f.table_B_R.notna(),'frozen_full_history_table',np.where(f.donor_B_mean.notna(),'train_conditional_donor','unavailable'))
    # Coordinates: archived players are fixed-A top; landing is receiver-centred.
    ha=f.hitter.eq('A').to_numpy();xr=np.where(ha,-f.opponent_x,f.player_x)
    yr=np.where(ha,10.05-f.opponent_y,f.player_y-3.35)
    distance=np.hypot(f.target_landing_x_center_m-xr,f.target_landing_y_center_m-yr)
    f['receiver_x_center_m']=xr;f['receiver_y_center_m']=yr;f['landing_distance_m']=distance
    for reach in [0.,.5,1.]:
        d=np.maximum(0,distance.to_numpy()-reach);L,B=transfer(d,f.dt_req.to_numpy(),np.repeat('receiver',len(f)),f.shot_type_standardized)
        ok=np.isfinite(d)&f.dt_req.gt(0).to_numpy()
        f[f'coordinate_B_reach_{reach:g}']=np.where(ok,B,np.nan)
        if reach==.5:f['coordinate_L']=np.where(ok,L,np.nan)
    f['exclusion_reason']=np.where(f.B_req.notna(),'','pattern_or_action_or_zone_unavailable')
    f.to_parquet(out/'estimated_stroke_demands.parquet',index=False,compression='zstd')
    f[f['class'].eq('U')].to_parquet(out/'failed_return_demands.parquet',index=False,compression='zstd')
    # Train-only residual uncertainty: no outcome-based B inflation.
    mask=f.split.eq('train')&f.interval_valid&f.table_B_R.gt(0)
    logratio=np.log(f.loc[mask,'B_R']/f.loc[mask,'table_B_R'])
    sigma=float(np.std(logratio,ddof=1));bias=float(logratio.mean())
    write_json(out/'demand_uncertainty.json',dict(log_residual_sigma=sigma,log_residual_mean=bias,
      n=int(mask.sum()),fit='train masked-endpoint log(B_observation_assisted/B_table); mean-preserving lognormal uncertainty',
      caveat='proxy residuals; not measured minimum-demand error; table itself trained on historical train data'))
    metrics=[]
    for split in ['train','validation','test']:
        for method,col in [('table','table_B_R'),('mean','donor_B_mean'),('median','donor_B_median'),('coordinate','coordinate_B_reach_0.5')]:
            use=f.split.eq(split)&f.interval_valid&f[col].notna();e=f.loc[use,col]-f.loc[use,'B_R']
            metrics.append(dict(split=split,method=method,n=len(e),mae=float(abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),bias=float(e.mean())))
    pd.DataFrame(metrics).to_csv(out/'masked_endpoint_metrics.csv',index=False)
    availability=[]
    for cls,g in f.groupby('class'):
        for c in ['z1','z2','z3','next_zone','table_B_R','donor_B_mean','landing_distance_m','dt','B_req']:
            good=g[c].notna() if c not in ['z1','z2','z3','next_zone'] else g[c].between(1,16)
            availability.append(dict(event=cls,field=c,n=len(g),available=int(good.sum()),fraction=float(good.mean())))
    pd.DataFrame(availability).to_csv(out/'data_availability.csv',index=False)
    np.savez_compressed(out/'observed_success_donor_kernel.npz',shots=shots,loads=nodes,support=support)
    # Joint valid-shot rows use the SAME pattern table for successful and failed events.
    common=f[f.split.eq('train')&f.valid&f['class'].isin(['C','U'])&f.action.ge(0)&f.B_req.notna()].copy()
    common['cL_H']=common.cL_req_H;common['cL_R']=19.985*common.L_req
    common['B_H']=common.B_req_H;common['B_R']=common.B_req;common['dt']=common.dt_req
    get=context_parts(common,shots)
    joint=np.empty_like(nodes);coord=np.empty_like(nodes);contexts=[];donors=[]
    for z in range(1,17):
        for a,s in enumerate(shots):
            for j in range(1,17):
                p,n,lev=get(z,s,j);p=p.sort_values('B_R');ix=np.rint((np.arange(11)+.5)/11*(len(p)-1)).astype(int)
                selected=p.iloc[ix];joint[z-1,a,j-1]=selected[LOADS].to_numpy()
                coord[z-1,a,j-1]=joint[z-1,a,j-1]
                coord[z-1,a,j-1,:,3]=selected['coordinate_B_reach_0.5'].fillna(selected.B_R)
                contexts.append(dict(z3=z,shot=s,j=j,n_exact=n,n_used=len(p),backoff=lev,n_failure=int(p['class'].eq('U').sum())))
                for rank,(_,row) in enumerate(selected.iterrows()):donors.append(dict(z3=z,shot=s,j=j,rank=rank,source_match=row.match_id,source_rally=row.rally_id,source_stroke=row.stroke_no,source_split=row.split,source_class=row['class'],**{c:row[c] for c in LOADS}))
    pd.DataFrame(donors).to_parquet(out/'joint_demand_donors.parquet',index=False,compression='zstd')
    pd.DataFrame(contexts).to_csv(out/'joint_donor_support.csv',index=False)
    np.savez_compressed(out/'joint_demand_kernel.npz',shots=shots,loads=joint,coordinate_loads=coord,sigma=sigma)
    bfmd=pd.read_parquet(PRIOR/'bfmd_terminal_demand_proxies.parquet')
    for reach in [0.,.5,1.]:
        q=bfmd[bfmd.reach_assumed_m.eq(reach)];L,B=transfer(q.demand_distance_proxy_m.to_numpy(),q.bounce_dt_s.to_numpy(),np.repeat('receiver',len(q)),np.repeat('defensive_shot',len(q)))
        bfmd.loc[q.index,'B_frozen_transfer_unknown_shot']=B;bfmd.loc[q.index,'L_frozen_transfer']=L
    bfmd['shot_assumption']='defensive_shot; shot/state labels absent in preserved terminal proxy; not direct matched-pattern validation'
    bfmd.to_parquet(out/'bfmd_transfer_comparison.parquet',index=False)
    write_json(out/'stage0_audit.json',dict(base='b92d041a0809e6608c83b6a4ba76036d32759604',main='2ec5c059b3108a6a1e6992086fb2885a0efa04a7',
      previous_history='i=(z1-1)*256+(z2-1)*16+(z3-1); j=((i*16)+destination-1)%4096',
      parity='archive r=1 A hitter; local role 0 A hitter; r=1-role',
      endpoint='current shot_target_zone is next receiver destination; terminal landing used as airborne reception spatial proxy',
      B_identity='denominator*C_M3_movement/19.985-estimated_L_m; not M3-M0',
      player_coordinates='fixed A top: A (x,y); B (-x,13.4-y); receiver-centred y subtract3.35',
      table_rows=2097152,source_files=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in [PRIOR/'stroke_loads.parquet',ENERGY/'C_M0_v2.parquet',ENERGY/'C_M3_v2.parquet',ENERGY/'transfer_models.json']],
      n_failure=int(f['class'].eq('U').sum()),n_failure_estimated=int((f['class'].eq('U')&f.B_req.notna()).sum()),sigma=sigma))
    return f
