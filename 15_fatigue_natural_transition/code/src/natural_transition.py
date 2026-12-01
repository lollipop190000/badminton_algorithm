"""Audited observed-stroke W/L/C prediction, with frozen match splits and workload ablations."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from natural_physics import workload_update

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'PUBLICATION_MANIFEST.json').is_file())
TOPIC = ROOT / '15_fatigue_natural_transition'
MERGED = ROOT / '01_data_16zone/results/processed/merged_elite_QF_SF_F.csv'
SPLITS = ROOT / '01_data_16zone/results/splits/match_split_manifest.csv'
ARCHIVE = ROOT / '12_integrated_stamina_refit/results/runs/20261104-integrated-cost-fixed-q-refit'
ENERGY = ROOT / '11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon'
RALLY = ['match_id', 'set_id', 'rally_id']
KEYS = RALLY + ['stroke_no']
CAT = ['shot_type_standardized', 'z1', 'z2', 'z3']
CLASSES = ['L', 'W', 'C']


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def record(path, base=ROOT):
    return dict(path=path.relative_to(base).as_posix(), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def clock_table(frame):
    rows = []
    rates = np.array([25., 30000 / 1001, 30.])
    for match, g in frame.groupby('match_id'):
        x, y = g.frame_num.to_numpy(float), g.time_s.to_numpy(float)
        valid = np.isfinite(x) & np.isfinite(y)
        slope, intercept = np.polyfit(x[valid], y[valid], 1)
        estimated = 1 / slope
        fps = rates[np.argmin(abs(rates - estimated))]
        error = float(np.median(abs(y[valid] - (slope * x[valid] + intercept))))
        known = abs(estimated - fps) <= .02 and error < .6
        rows.append(dict(match_id=match, estimated_fps=estimated, fps=fps if known else None,
                         timestamp_median_error_s=error, clock_valid=known,
                         archived_interval_multiplier=30 / fps if known else None))
    return pd.DataFrame(rows)


def load_and_audit(out):
    raw = pd.read_csv(MERGED).sort_values(KEYS).reset_index(drop=True)
    split = pd.read_csv(SPLITS)
    if split.match_id.duplicated().any() or split.video.duplicated().any():
        raise ValueError('Match/video split duplication')
    clocks = clock_table(raw)
    clocks.to_csv(out / 'clock_audit.csv', index=False)
    raw = raw.merge(split[['match_id', 'split']], on='match_id', validate='many_to_one')
    raw = raw.merge(clocks[['match_id', 'fps', 'clock_valid']], on='match_id', validate='many_to_one')
    archived = pd.read_parquet(ARCHIVE / 'pre_shot_load.parquet')
    # Import frozen source implementations; never edit or fit their coefficients.
    for topic in ('04_markov_parity', '11_integrated_transition_energy', '12_integrated_stamina_refit'):
        sys.path.insert(0, str(ROOT / topic / 'code'))
    from src.integrated_energy.training import apply_transfer
    from src.integrated_stamina_refit import attach_costs
    model = json.loads((ENERGY / 'transfer_models.json').read_text())
    shot = pd.read_csv(ENERGY / 'shot_costs.csv').set_index('s').C_shot_J_per_kg
    transfer = lambda x: apply_transfer(x, model, {'beta': model['beta']})
    old, _ = attach_costs(raw, shot, transfer)
    cols = [f'{mode}_{kind}_{p}' for mode in ('M0', 'M3') for kind in ('D', 'incoming_move') for p in ('A', 'B')]
    aligned = old[KEYS + cols].merge(archived[KEYS + cols], on=KEYS, suffixes=('_new', '_old'), validate='one_to_one')
    err = {c: float(np.max(abs(aligned[c + '_new'] - aligned[c + '_old']))) for c in cols}
    if max(err.values()) > 1e-7:
        raise ValueError(f'Frozen baseline reproduction failed: {err}')
    write_json(out / 'baseline_reproduction.json', dict(n=len(aligned), max_abs_error=err,
               source='Frozen topic12 attach_costs and topic11 apply_transfer, original 30fps contract'))
    corrected = raw.copy()
    corrected['frame_num'] = corrected.frame_num * 30 / corrected.fps
    costs, _ = attach_costs(corrected, shot, transfer)
    f = raw.merge(costs[KEYS + cols], on=KEYS, validate='one_to_one').sort_values(KEYS).reset_index(drop=True)
    for mode in ('M0', 'M3'):
        for role, player in [('H', 'A'), ('R', 'B')]:
            f[f'{mode}_D_{role}'] = np.where(f.hitter.eq('A'), f[f'{mode}_D_{player}'],
                                            f[f'{mode}_D_{"B" if player == "A" else "A"}'])
    f[KEYS + cols].to_parquet(out / 'clock_corrected_pre_shot_load.parquet', index=False)
    g = f.groupby(RALLY, sort=False)
    f['dt_previous'] = g.frame_num.diff() / f.fps
    f['elapsed'] = (f.frame_num - g.frame_num.transform('first')) / f.fps
    f['event'] = np.where(f.terminal.eq(0), 2, np.where(f.hitter.eq(f.actual_rally_winner), 1, 0))
    for lag in (1, 2, 3):
        f[f'z{4-lag}'] = g.shot_target_zone.shift(lag).fillna(0).astype(int).astype(str)
    f['state'] = ((f.z1.astype(int) - 1) * 256 + (f.z2.astype(int) - 1) * 16 + f.z3.astype(int) - 1)
    f['actor'] = np.where(f.hitter.eq('A'), f.player_A, f.player_B)
    f['receiver'] = np.where(f.hitter.eq('A'), f.player_B, f.player_A)
    for label, first, second in [('actor','player','opponent'),('receiver','opponent','player')]:
        x=np.where(f.hitter.eq('A'),f[first+'_x'],f[second+'_x'])
        y=np.where(f.hitter.eq('A'),f[first+'_y'],f[second+'_y'])
        f[label+'_x']=np.where(f.hitter.eq('A'),x,-x)
        f[label+'_y']=np.where(f.hitter.eq('A'),y,13.4-y)
    for p, source in [('A', 'player'), ('B', 'opponent')]:
        xy = f[[source + '_x', source + '_y']].to_numpy()
        prev = g[[source + '_x', source + '_y']].shift().to_numpy()
        f[f'incoming_distance_{p}'] = np.linalg.norm(xy - prev, axis=1)
    for role in ('H', 'R'):
        a, b = ('A', 'B') if role == 'H' else ('B', 'A')
        f[f'incoming_distance_{role}'] = np.where(f.hitter.eq('A'), f[f'incoming_distance_{a}'], f[f'incoming_distance_{b}'])
        f[f'previous_speed_{role}'] = f[f'incoming_distance_{role}'] / f.dt_previous
    bad = []
    for key, r in f.groupby(RALLY, sort=False):
        reasons = []
        if not r.actual_rally_winner.isin(['A', 'B']).all() or r.actual_rally_winner.nunique() != 1:
            reasons.append('unknown_or_inconsistent_winner')
        if not np.array_equal(r.stroke_no, np.arange(1, len(r)+1)):
            reasons.append('missing_prefix_or_gap')
        if r.hitter.eq(r.hitter.shift()).any() or not r.hitter.isin(['A','B']).all():
            reasons.append('nonalternating')
        if r.terminal.sum() != 1 or r.terminal.iloc[-1] != 1:
            reasons.append('terminal_annotation')
        if not r.clock_valid.all() or not r.dt_previous.iloc[1:].gt(0).all():
            reasons.append('invalid_clock')
        if not np.isfinite(r[['player_x','player_y','opponent_x','opponent_y']]).all().all():
            reasons.append('missing_position')
        if reasons:
            bad.append(dict(zip(RALLY, key), reasons=';'.join(reasons), rows=len(r)))
    excluded = pd.DataFrame(bad, columns=RALLY + ['reasons','rows'])
    excluded.to_csv(out / 'excluded_rallies.csv', index=False)
    bad_index = pd.MultiIndex.from_frame(excluded[RALLY])
    valid = ~pd.MultiIndex.from_frame(f[RALLY]).isin(bad_index)
    f['valid_rally'] = valid
    # Restrict all candidates to exactly the same rows, preserving original n=1..3 in audit.
    f['analysis_eligible'] = valid & f.stroke_no.ge(4) & f[['z1','z2','z3']].astype(int).ge(1).all(axis=1)
    count = f.groupby(['split','analysis_eligible']).agg(strokes=('event','size'),rallies=('rally_id','nunique')).reset_index()
    count.to_csv(out / 'coverage.csv', index=False)
    f.groupby(['split','event']).size().rename('n').reset_index().to_csv(out / 'event_counts_all_strokes.csv', index=False)
    split.to_csv(out / 'split_manifest.csv', index=False)
    audit = dict(raw_strokes=len(f),raw_matches=f.match_id.nunique(),raw_rallies=f.rally_id.nunique(),
                 retained_strokes=int(f.analysis_eligible.sum()), excluded_rallies=len(excluded),
                 fps_matches=clocks.fps.value_counts().to_dict(),
                 future_features_excluded=['current landing/target','future time/coordinates','rally progress','winner','terminal','reasons'],
                 cost_contract='Reproduced archived inputs before clock correction; full 2,097,152-row cost tables unchanged',
                 independent_test=False)
    write_json(out / 'data_audit.json', audit)
    return f


def add_filters(f, taus):
    f = f.copy()
    for mode in ('M0', 'M3'):
        for tau in taus:
            for p in ('A', 'B'):
                values = np.zeros(len(f))
                for _, idx in f[f.valid_rally].groupby(RALLY, sort=False).groups.items():
                    prev = 0.
                    ix = list(idx)
                    for k in ix[1:]:
                        prev = workload_update(prev, float(f.at[k, f'{mode}_incoming_move_{p}'] +
                            # A swing is incurred during the preceding completed interval.
                            f.at[k, f'{mode}_D_{p}'] - f.at[k-1, f'{mode}_D_{p}'] - f.at[k, f'{mode}_incoming_move_{p}']),
                            float(f.at[k,'dt_previous']), tau)
                        values[k] = prev
                f[f'{mode}_F{tau}_{p}'] = values
            for role, a, b in [('H','A','B'),('R','B','A')]:
                f[f'{mode}_F{tau}_{role}'] = np.where(f.hitter.eq('A'),f[f'{mode}_F{tau}_{a}'],f[f'{mode}_F{tau}_{b}'])
    return f


def build_estimator(numeric, C, categories=CAT):
    components = [('cat', OneHotEncoder(handle_unknown='ignore'), categories)]
    if numeric:
        components.append(('num', Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric))
    return Pipeline([('features',ColumnTransformer(components)),
                     ('model',LogisticRegression(C=C, solver='lbfgs', max_iter=6000, tol=1e-7))])


def per_row_loss(y, p):
    return -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15))


def interval(difference, matches, seed, repetitions):
    frame = pd.DataFrame(dict(match=matches,d=difference))
    agg = frame.groupby('match').agg(total=('d','sum'),n=('d','size'))
    draw = np.random.default_rng(seed).integers(len(agg),size=(repetitions,len(agg)))
    means = agg.total.to_numpy()[draw].sum(axis=1)/agg.n.to_numpy()[draw].sum(axis=1)
    lo,hi = np.quantile(means,[.025,.975])
    return float(np.mean(difference)),float(lo),float(hi)


def calibration(y, p, split, model):
    rows=[]
    for j,label in enumerate(CLASSES):
        bins = np.minimum((p[:,j]*10).astype(int),9)
        for b in range(10):
            m=bins==b
            if m.any():
                rows.append(dict(split=split,model=model,event=label,bin=b,n=int(m.sum()),predicted=float(p[m,j].mean()),observed=float((y[m]==j).mean())))
    return rows


def serialize_estimator(est, numeric):
    features=est.named_steps['features']; m=est.named_steps['model']
    return dict(numeric=numeric,classes=m.classes_.tolist(),feature_names=features.get_feature_names_out().tolist(),
                coefficients=m.coef_.tolist(),intercept=m.intercept_.tolist(),
                categories=[x.tolist() for x in features.named_transformers_['cat'].categories_],
                means=features.named_transformers_['num'].named_steps['scale'].mean_.tolist() if numeric else [],
                scales=features.named_transformers_['num'].named_steps['scale'].scale_.tolist() if numeric else [])


def fit_candidates(frame, protocol, out):
    f=frame[frame.analysis_eligible].copy().reset_index(drop=True)
    train=f.split.eq('train').to_numpy(); dev=f.split.eq('validation').to_numpy(); test=f.split.eq('test').to_numpy()
    y=f.event.to_numpy(int)
    from natural_policy import hierarchical_kernel, event_probabilities
    all_predictions={}; grid=[]; coefficients={}; picked={}
    # Empirical and hierarchy are evaluated on the same observable history as logistic candidates.
    for name,alphas in [('shot_frequency',[1.]),('markov_backoff',protocol['backoff_alpha'])]:
        best=None
        for alpha in alphas:
            kernel,_,_,_=hierarchical_kernel(f[train], alpha, min_support=protocol['policy_support_minimum'])
            p=event_probabilities(f,kernel,shot_only=name=='shot_frequency')
            loss=log_loss(y[dev],p[dev],labels=[0,1,2])
            grid.append(dict(model=name,C=None,tau_fast=None,tau_slow=None,alpha=alpha,validation_log_loss=loss))
            if best is None or loss<best[0]:best=(loss,p,alpha)
        all_predictions[name]=best[1];picked[name]=dict(alpha=best[2])
    base_numeric=[]
    geometry=['actor_x','actor_y','receiver_x','receiver_y','incoming_distance_H','incoming_distance_R','previous_speed_H','previous_speed_R','dt_previous','elapsed']
    specs=[('F0',base_numeric,None,None),('F1_M0',['M0_D_H','M0_D_R'],None,None),('F1_M3',['M3_D_H','M3_D_R'],None,None),('F2',geometry,None,None)]
    for mode in ('M0','M3'):
        for fast in protocol['fast_tau_seconds']:
            specs.append((f'F3_{mode}',geometry+[f'{mode}_F{fast}_H',f'{mode}_F{fast}_R'],fast,None))
            for slow in protocol['slow_tau_seconds']:
                specs.append((f'F4_{mode}',geometry+[f'{mode}_F{fast}_H',f'{mode}_F{fast}_R',f'{mode}_F{slow}_H',f'{mode}_F{slow}_R'],fast,slow))
    models={}; best_losses={}
    for name,numeric,fast,slow in specs:
        for C in protocol['ridge_C']:
            est=build_estimator(numeric,C,categories=CAT+(['actor','receiver'] if name=='F2' or name.startswith(('F3','F4')) else []))
            with warnings.catch_warnings(record=True) as caught:
                est.fit(f.loc[train],y[train])
            if any('converge' in str(w.message).lower() for w in caught):
                raise RuntimeError(f'Optimizer convergence failed: {name}, {C}')
            pdev=est.predict_proba(f.loc[dev])
            loss=log_loss(y[dev],pdev,labels=[0,1,2])
            grid.append(dict(model=name,C=C,tau_fast=fast,tau_slow=slow,alpha=None,validation_log_loss=loss))
            if name not in best_losses or loss<best_losses[name]:
                best_losses[name]=loss;models[name]=est
                coefficients[name]=serialize_estimator(est,numeric)
                picked[name]=dict(C=C,numeric=numeric,tau_fast=fast,tau_slow=slow)
            # Preserve completed fits before the next candidate; predictions do not use test labels.
            pd.DataFrame(grid).to_csv(out/'development_grid.partial.csv',index=False)
            write_json(out/'fit_checkpoint.json',dict(last_candidate=dict(model=name,C=C,fast=fast,slow=slow),
                       choices=picked,coefficients=coefficients,best_losses=best_losses))
        print('fit',name,fast,slow,'best validation',round(best_losses[name],6),flush=True)
    for name,est in models.items():all_predictions[name]=est.predict_proba(f)
    # Competing-risk factorization; labels are mutually exclusive L/W/C, not duplicated next-shot faults.
    sequential=[]
    for C in protocol['ridge_C']:
        e=build_estimator([],C); r=build_estimator([],C)
        e.fit(f.loc[train],y[train]==0)
        valid=train&(y!=0);r.fit(f.loc[valid],y[valid]==2)
        pe=e.predict_proba(f.loc[dev])[:,1];pr=r.predict_proba(f.loc[dev])[:,1]
        p=np.c_[pe,(1-pe)*(1-pr),(1-pe)*pr]
        loss=log_loss(y[dev],p,labels=[0,1,2]);sequential.append((loss,e,r,C))
        grid.append(dict(model='sequential_F0',C=C,tau_fast=None,tau_slow=None,alpha=None,validation_log_loss=loss))
    _,e,r,C=min(sequential,key=lambda x:x[0]);pe=e.predict_proba(f)[:,1];pr=r.predict_proba(f)[:,1]
    all_predictions['sequential_F0']=np.c_[pe,(1-pe)*(1-pr),(1-pe)*pr];picked['sequential_F0']=dict(C=C)
    coefficients['sequential_F0']=dict(error=serialize_estimator(e,[]),receive=serialize_estimator(r,[]))
    # Freeze every choice before calculating any test metric.
    comparisons=[]; selected='F0'
    reference=all_predictions['F0']
    for name in all_predictions:
        diff=per_row_loss(y[dev],all_predictions[name][dev])-per_row_loss(y[dev],reference[dev])
        mean,lo,hi=interval(diff,f.loc[dev,'match_id'],protocol['seed'],protocol['bootstrap_matches'])
        supported=mean<=-.001 and hi<0
        comparisons.append(dict(model=name,reference='F0',split='validation',difference=mean,low95=lo,high95=hi,passes_increment=supported))
    eligible=[x['model'] for x in comparisons if x['passes_increment']]
    if eligible:selected=min(eligible,key=lambda n:log_loss(y[dev],all_predictions[n][dev],labels=[0,1,2]))
    # Additional physiological filters must beat geometry F2 as well, not just omit confounding.
    physiological_selected=False
    for name in [n for n in all_predictions if n.startswith(('F3','F4'))]:
        mean,lo,hi=interval(per_row_loss(y[dev],all_predictions[name][dev])-per_row_loss(y[dev],all_predictions['F2'][dev]),f.loc[dev,'match_id'],protocol['seed'],protocol['bootstrap_matches'])
        comparisons.append(dict(model=name,reference='F2',split='validation',difference=mean,low95=lo,high95=hi,passes_increment=mean<=-.001 and hi<0))
        if selected==name and not (mean<=-.001 and hi<0):selected='F2' if 'F2' in eligible else 'F0'
    write_json(out/'selection_frozen.json',dict(selected=selected,choices=picked,
               physiological_fatigue_identified=False,reason='Outcome-independent filters are workload proxies; no physiological measurements, target intent or failed-shot trajectories.'))
    pd.DataFrame(grid).to_csv(out/'development_grid.csv',index=False)
    write_json(out/'fitted_coefficients.json',coefficients)
    rows=[];cal=[];pred=[]
    for name,p in all_predictions.items():
        if p.min()<0 or abs(p.sum(axis=1)-1).max()>protocol['probability_tolerance']:
            raise ArithmeticError('Invalid probabilities')
        for split_name,mask in [('train',train),('validation',dev),('test',test)]:
            yy,pp=y[mask],p[mask]
            onehot=np.eye(3)[yy]
            rows.append(dict(model=name,split=split_name,n=int(mask.sum()),matches=f.loc[mask,'match_id'].nunique(),
                             log_loss=log_loss(yy,pp,labels=[0,1,2]),brier=float(np.mean(np.sum((pp-onehot)**2,axis=1))),
                             **{f'AP_{label}':average_precision_score(yy==j,pp[:,j]) for j,label in enumerate(CLASSES)}))
            cal.extend(calibration(yy,pp,split_name,name))
            if split_name!='train':
                mean,lo,hi=interval(per_row_loss(yy,pp)-per_row_loss(yy,reference[mask]),f.loc[mask,'match_id'],protocol['seed'],protocol['bootstrap_matches'])
                if split_name=='test':comparisons.append(dict(model=name,reference='F0',split='reused_test',difference=mean,low95=lo,high95=hi,passes_increment=None))
        part=f[KEYS+['split','event','shot_type_standardized']].copy();part['model']=name
        for j,label in enumerate(CLASSES):part['p_'+label]=p[:,j]
        pred.append(part)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_match_intervals.csv',index=False)
    pd.concat(pred,ignore_index=True).to_parquet(out/'predictions.parquet',index=False)
    # Per-player/shot heterogeneity and support; no new optimization on reused test.
    chosen=all_predictions[selected]; f['loss']=per_row_loss(y,chosen)
    f.groupby(['split','shot_type_standardized']).agg(n=('loss','size'),log_loss=('loss','mean')).reset_index().to_csv(out/'shot_metrics.csv',index=False)
    f.groupby(['split','actor']).agg(n=('loss','size'),log_loss=('loss','mean')).reset_index().to_csv(out/'player_metrics.csv',index=False)
    save_diagnostics(f,protocol,out)
    return f,selected


def save_diagnostics(frame,protocol,out):
    f=frame[frame.analysis_eligible].copy() if 'analysis_eligible' in frame else frame
    train=f.split.eq('train')
    filtered=[f'M0_F{float(tau)}_H' for tau in sorted(set(protocol['fast_tau_seconds']+protocol['slow_tau_seconds']))]
    diagnostic=f.loc[train,['M0_D_H','M0_D_R','M3_D_H','M3_D_R',*filtered]]
    diagnostic.corr().to_csv(out/'workload_correlations.csv')
    a=StandardScaler().fit_transform(diagnostic)
    write_json(out/'identifiability.json',dict(condition_number=float(np.linalg.cond(a)),
        interpretation='Collinearity diagnostic only; workload->physiology scale and intended-target/execution decomposition are structurally unidentified',
        physiological_parameter_recovery='BLOCKED: no observed fatigue response or calibrated independent measurement'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);parser.add_argument('--resume-from');parser.add_argument('--stage',choices=['audit','fit','diagnostics','policy','figures','all'],default='all')
    args=parser.parse_args()
    if not __import__('re').fullmatch('[A-Za-z0-9_-]{1,90}',args.run_id):raise ValueError('Invalid run ID')
    out=TOPIC/'results/runs'/args.run_id
    if args.resume_from:
        import shutil
        if out.exists():raise FileExistsError('Resume destination must be a new run ID')
        if not __import__('re').fullmatch('[A-Za-z0-9_-]{1,90}',args.resume_from):raise ValueError('Invalid checkpoint ID')
        prior=TOPIC/'results/runs'/args.resume_from
        out.mkdir(parents=True)
        allowed=['audited_features.parquet','clock_corrected_pre_shot_load.parquet','baseline_reproduction.json','clock_audit.csv','excluded_rallies.csv','coverage.csv','event_counts_all_strokes.csv','split_manifest.csv','data_audit.json','baseline_document_audit.json']
        for name in allowed:
            if (prior/name).is_file():shutil.copyfile(prior/name,out/name)
        if (prior/'external').exists():shutil.copytree(prior/'external',out/'external')
        write_json(out/'resumed_audit.json',dict(source_run=args.resume_from,input=record(prior/'audited_features.parquet'),
                   reason='Reuse audited clock/cost features after optimizer iteration-limit failure; no held-test selection occurred'))
    protocol_path=TOPIC/'code/configs/natural_protocol.json'; protocol=json.loads(protocol_path.read_text())
    if args.stage in ['audit','all']:
        out.mkdir(parents=True,exist_ok=False)
        f=load_and_audit(out)
        taus=sorted(set(protocol['fast_tau_seconds']+protocol['slow_tau_seconds']))
        f=add_filters(f,taus)
        f.to_parquet(out/'audited_features.parquet',index=False)
    else:f=pd.read_parquet(out/'audited_features.parquet')
    if args.stage in ['fit','all']:
        if (out/'selection_frozen.json').exists():raise FileExistsError('Fit is already frozen; use a new run ID')
        fit_candidates(f,protocol,out)
    if args.stage=='diagnostics':save_diagnostics(f,protocol,out)
    if args.stage in ['policy','all']:
        from natural_policy import run_policy
        run_policy(f,protocol,out)
    if args.stage in ['figures','all']:
        from natural_figures import make_figures
        make_figures(f,out)
    code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    sources=[p for p in (TOPIC/'code').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    run=dict(schema_version=1,run_id=args.run_id,status='completed',code_commit=code_commit,
       command=f'python 15_fatigue_natural_transition/code/src/natural_transition.py --run-id {args.run_id} --stage {args.stage}',
       seed=protocol['seed'],environment=dict(python=platform.python_version(),platform=platform.platform(),
       packages={m:importlib.metadata.version(m) for m in ['numpy','pandas','scipy','scikit-learn','pyarrow','matplotlib']}),
       inputs=[record(MERGED),record(SPLITS),record(ARCHIVE/'pre_shot_load.parquet'),record(ENERGY/'transfer_models.json'),*map(record,sources)],
       config=record(protocol_path),split=protocol['split'],metrics='metrics.csv; policy_summary.csv; data_audit.json; stage_status.csv',
       outputs=[record(p,out) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['RUN.json','audited_features.parquet']],
       omitted_outputs=[record(out/'audited_features.parquet',out)] if (out/'audited_features.parquet').exists() else [],
       limitations=['Repeatedly used historical test; no new locked final test','Workload proxy is not observed physiological fatigue',
        'Intended target and failed-shot available-time distributions are unidentified','Natural Markov shot policy is observational, not causal',
        'No forced exhaustion; simulation limit is censoring','Legacy CQL/exhaustion comparisons not claimed under incompatible state/action contracts'])
    write_json(out/'RUN.json',run)
    print('completed',args.stage,out,flush=True)


if __name__=='__main__':main()
