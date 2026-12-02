"""Frozen prediction on source-release group-stage matches excluded from elite model development."""
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from data_audit import audit,OLD,KEY,RALLY,write_json
from fitting import load_baseline,replay_frame,integrated_probs,score
from capacity import Parameters


def serialized_predict(c,f):
    logits=np.tile(np.asarray(c['intercept']),(len(f),1));beta=np.asarray(c['coefficients']);offset=0
    for col,levels in zip(['shot_type_standardized','z1','z2','z3'],c['categories']):
        mapping={str(v):i for i,v in enumerate(levels)};idx=f[col].astype(str).map(mapping).fillna(-1).to_numpy(int);ok=idx>=0
        logits[ok]+=beta[:,offset+idx[ok]].T;offset+=len(levels)
    if c['numeric']:
        x=f[c['numeric']].to_numpy(float)
        x=(x-np.asarray(c['means']))/np.asarray(c['scales'])
        logits+=np.nan_to_num(x)@beta[:,offset:].T
    return softmax(logits,axis=1)


def evaluate(out,canonical_path):
    external=out/'external_group_stage'
    if external.exists():f=pd.read_parquet(external/'stroke_loads.parquet')
    else:f=audit(external,pd.read_parquet(canonical_path))
    f,base,K,k=load_baseline(f)
    d=np.load(out/'donor_kernel.npz');loads=d['loads']
    C=json.loads((out/'C_selection_frozen.json').read_text());D=json.loads((out/'D_selection_frozen.json').read_text())
    models={'A':base}
    for p in ['A','B']:
        prev=(f['cL_'+p].fillna(0)+f['cshot_'+p]).groupby([f[c] for c in RALLY]).shift().fillna(0)
        f['M0_D_'+p]=prev.groupby([f[c] for c in RALLY]).cumsum()
    f['M0_D_H']=np.where(f.hitter.eq('A'),f.M0_D_A,f.M0_D_B);f['M0_D_R']=np.where(f.hitter.eq('A'),f.M0_D_B,f.M0_D_A)
    coeff=json.loads((OLD/'fitted_coefficients.json').read_text());models['B_existing_F1_M0']=serialized_predict(coeff['F1_M0'],f)
    for name,q in C['choices'].items():
        p=Parameters(**q['parameters']);E,S,m=replay_frame(f,p)
        pr,_,_=integrated_probs(f,base,K,loads,S,E,p);models['C_'+name]=pr
    p=Parameters(**D['C_parameters']);E,S,m=replay_frame(f,p)
    pr,_,_=integrated_probs(f,base,K,loads,S,E,p,D['beta']);models['D1']=pr
    rows=[];pred=[]
    use=f.eligible.to_numpy();y=f.event.to_numpy(int)
    for name,pr in models.items():
        loss,br,nz=score(y[use],pr[use]);rows.append(dict(model=name,n=int(use.sum()),log_loss=loss,brier=br,zero_probabilities=nz,scope='three source-release group-stage matches, no coefficient tuning'))
        q=f.loc[use,KEY+['event']].copy();q['model']=name;q[['p_L','p_W','p_C']]=pr[use];pred.append(q)
    pd.DataFrame(rows).to_csv(out/'external_predictive_metrics.csv',index=False)
    pd.concat(pred).to_parquet(out/'external_predictions.parquet',index=False,compression='zstd')
    write_json(out/'external_scope.json',dict(matches=f.match_id.nunique(),strokes=len(f),eligible=int(use.sum()),
        sources='Pinned original release; group-stage matches excluded from all elite QF/SF/F model fitting',
        tuning=False,newly_acquired_match_dataset=False,failure_cause_ground_truth=False,
        conclusion='additional observational domain-shift validation; not new physiological or causal-strategy validation'))
    print('EXTERNAL EVALUATED',rows,flush=True)
