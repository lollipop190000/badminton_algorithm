"""Auditable annotation-causal BFMD reconstruction, preserving M3 coefficients.

Common state: three previous standardized shot types, current shot conditioned.
Spatial labels absent in BFMD are never manufactured as observed landings.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOPIC = ROOT / '19_bfmd_fatigue_validation'
OLD = ROOT / '08_bfmd_kinematics/results/bfmd_zago'
ENERGY = ROOT / '11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon'
SHOTS = ['defensive_shot','drive','drop','hairpin','high_clear','push','smash','under_clear','short_service','long_service']
SHOT_MAP = dict(clear='high_clear',lift='under_clear',net_shot='hairpin',block='defensive_shot',drop='drop',drive='drive',smash='smash',push='push',net_kill='push',serve='short_service',flick_serve='long_service')
N = len(SHOTS)
BETA = np.array([0.,1.,.25,.6234])
NORM = json.loads((ENERGY/'normalization.json').read_text())
DENOM = NORM['denominator']
V0 = NORM['v0_train_mps']
KAPPA = 19.985 / DENOM
for p in sorted(ROOT.glob('[0-9][0-9]_*/code')):
    sys.path.append(str(p))
from bfmd_zago.data_bfmd import Match, WORLD_CORNERS, own_half_coordinates, load_metadata


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def score_labels(d, raw):
    """Resolve null winner fields only from an unambiguous +1 score change."""
    d=d.copy();audit=[]
    for name in sorted(d.match.unique()):
        meta=load_metadata(raw/'annotations/metadata'/(name+'.json'))
        identities=dict(zip(sorted([meta['player1_name'],meta['player2_name']],key=lambda x:re.sub(r'[^a-z0-9]','',x.lower())),[0,1]))
        for game_key,game in meta['games'].items():
            gn=int(re.sub(r'\D','',game_key));previous=np.array([0,0])
            for ri,ral in enumerate(game['rallies']):
                rows=[s for s in game.get('score_events',[]) if s['rally_start']==ral['start'] and s['rally_end']==ral['end']]
                winner=None;method='unavailable'
                if len(rows)==1:
                    s=rows[0];current=np.array([s['score_after_rally']['player1'],s['score_after_rally']['player2']]);delta=current-previous
                    if s.get('winner') in ('player1','player2'):
                        winner=s['winner'];method='explicit'
                    elif np.array_equal(delta,[1,0]):winner='player1';method='score_increment'
                    elif np.array_equal(delta,[0,1]):winner='player2';method='score_increment'
                    previous=current
                mask=(d.match==name)&(d.game==gn)&(d.rally==ri)
                if winner is not None:
                    code=identities[meta[winner+'_name']];d.loc[mask,'winner']=code
                    terminal=mask&d.terminal;d.loc[terminal,'event']=np.where(d.loc[terminal,'hitter']==code,1,0)
                audit.append(dict(match=name,game=gn,rally=ri,method=method,winner=winner))
    return d,pd.DataFrame(audit)


def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item())+'\n');tmp.replace(p)


class PastMatch(Match):
    """Reuse research08 QC, with last-observed court geometry only."""
    def geometry_at(self, frame):
        if frame in self.geometry_cache:return self.geometry_cache[frame]
        pos=np.searchsorted(self.court_frames,frame,side='right')-1
        if pos<0:return None,'no_past_geometry',np.nan
        r=self.court_records[pos]
        if frame-r['frame_idx']>self.fps or r['flag'] not in ('valid','refit'):
            return None,r['flag'],float(r['fit_score'])
        if r['fit_score'] < (.65 if r['flag']=='refit' else self.cpf['valid_thr']):
            return None,'score_below_threshold',float(r['fit_score'])
        corners=np.float32(r['corners'])
        if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners))<10000:
            return None,'degenerate_court',float(r['fit_score'])
        answer=(cv2.getPerspectiveTransform(corners,WORLD_CORNERS),r['flag'],float(r['fit_score']))
        self.geometry_cache[frame]=answer
        return answer


def causal_kinematics(xy, cutoff=3.):
    """One-sided exponential filter and backward differences: prefix invariant."""
    x=np.full_like(xy,np.nan,dtype=float);alpha=1-np.exp(-2*np.pi*cutoff/30)
    for i in range(len(x)):
        if np.isfinite(xy[i]).all():
            x[i]=alpha*xy[i]+(1-alpha)*x[i-1] if i and np.isfinite(x[i-1]).all() else xy[i]
    v=np.vstack([np.full((1,2),np.nan),np.diff(x,axis=0)*30])
    a=np.vstack([np.full((1,2),np.nan),np.diff(v,axis=0)*30])
    speed=np.linalg.norm(v,axis=1)
    tang=np.divide(np.einsum('ij,ij->i',v,a),speed,out=np.zeros(len(x)),where=speed>.05)
    tang[~np.isfinite(a).all(1)]=np.nan
    normal=np.sqrt(np.maximum(np.einsum('ij,ij->i',a,a)-tang*tang,0))
    stopped=(speed<=.05)&np.isfinite(a).all(1)
    xp=np.maximum(tang,0)*speed/9.80665;xm=np.maximum(-tang,0)*speed/9.80665
    xc=(np.sqrt(1+(normal/9.80665)**2)-1)*speed
    xp[stopped]=0;xm[stopped]=0;xc[stopped]=0
    integrands=np.column_stack([speed,speed**2/V0,xp,xm,xc])
    power=KAPPA*(integrands[:,0]+integrands[:,1:]@BETA)
    return dict(x=x,speed=speed,tang=tang,normal=normal,power=power,integrands=integrands)


def reconstruct(raw,out):
    out.mkdir(parents=True,exist_ok=True);(out/'matches').mkdir(exist_ok=True)
    manifest=pd.read_csv(OLD/'match_split_manifest.csv')
    swing=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.to_dict()
    swing.update(short_service=float(np.mean(list(swing.values()))),long_service=float(np.mean(list(swing.values()))))
    paths=[]
    for match_name in sorted(manifest.match_name):
        target=out/'matches'/f'{match_name}.parquet'
        if target.exists() and target.with_suffix('.npz').exists() and target.with_suffix('.done.json').exists():
            print('reuse extraction',match_name,flush=True);paths.append(target);continue
        # Match expects the upstream annotations/ prefix.
        match=PastMatch(raw,match_name)
        rows=[];fc=[];offset=[0];rally_audit=[]
        for game_key,game in match.metadata['games'].items():
            gn=int(re.sub(r'\D','',game_key))
            score=game.get('score_events',[])
            for ri,ral in enumerate(game['rallies']):
                hits=sorted([h for h in match.hits if h['game']==gn and h['rally']==ri],key=lambda x:x['frame'])
                if not hits:continue
                players=[match.identities.get(h['player']) for h in hits]
                side_map={h['side']:h['player'] for h in hits}
                if len(side_map)==1:
                    side,name=next(iter(side_map.items()));side_map['bottom' if side=='top' else 'top']=next(p for p in match.players if p!=name)
                valid=(all(p is not None for p in players) and all(a!=b for a,b in zip(players[:-1],players[1:])) and set(side_map)=={'top','bottom'} and all(side_map[h['side']]==h['player'] for h in hits) and all(a['frame']<b['frame'] for a,b in zip(hits[:-1],hits[1:])) and ral['start']<=hits[0]['frame']<=hits[-1]['frame']<=ral['end'])
                se=[s for s in score if s['rally_start']==ral['start'] and s['rally_end']==ral['end']]
                winner=None
                if len(se)==1 and se[0]['winner'] in ('player1','player2'):
                    winner=match.identities[match.metadata[se[0]['winner']+'_name']]
                rally_id=f'{match_name}:{gn}:{ri}'
                rally_audit.append(dict(rally_id=rally_id,match=match_name,game=gn,rally=ri,n_hits=len(hits),identity_timing_valid=valid,winner_available=winner is not None))
                if not valid:continue
                frames=np.arange(max(0,int(ral['start'])-4),int(hits[-1]['frame'])+1)
                traces={};positions={}
                for side,name in side_map.items():
                    p=0 if match.identities[name]=='A' else 1
                    tr=match.trajectory(frames,side)
                    traces[p]=causal_kinematics(tr[['x_m','y_m']].to_numpy())
                    positions[p]=(tr,side)
                history=[]
                for i,h in enumerate(hits):
                    shot=SHOT_MAP.get(h['shot_type']);a=SHOTS.index(shot) if shot in SHOTS else -1
                    actor=0 if players[i]=='A' else 1
                    lo=int(h['frame']-frames[0]);terminal=i==len(hits)-1
                    hi=lo if terminal else int(hits[i+1]['frame']-frames[0])
                    state=sum(history[-3+j]*N**(2-j) for j in range(3)) if len(history)>=3 and min(history[-3:])>=0 else -1
                    event=(1 if players[i]==winner else 0) if terminal and winner else (2 if not terminal else -1)
                    rec=dict(match=match_name,game=gn,rally=ri,rally_id=rally_id,stroke_no=i+1,hit_frame=int(h['frame']),hitter=actor,hitter_name=h['player'],action=a,shot_type=shot,state=state,group=state*N+a if state>=0 and a>=0 else -1,event=event,winner=(0 if winner=='A' else 1) if winner else -1,terminal=terminal,dt=(hi-lo)/30 if not terminal else np.nan,elapsed=(h['frame']-hits[0]['frame'])/30,next_action=-1 if terminal else SHOTS.index(SHOT_MAP[hits[i+1]['shot_type']]) if SHOT_MAP.get(hits[i+1]['shot_type']) in SHOTS else -1,n_hits=len(hits),swing_proxy=shot in ('short_service','long_service'))
                    pair=[]
                    for p in (0,1):
                        k=traces[p];tr,side=positions[p]
                        x=own_half_coordinates(k['x'][lo],side)
                        for ax,xx in zip(('x','y'),x):rec[f'{ax}{p}']=xx
                        if terminal:
                            for name in ('cost','d','speed95','accel95','brake95','L','Xplus','Xminus','Xcurve','coverage'):rec[f'{name}{p}']=np.nan
                            continue
                        pp=k['power'][lo+1:hi+1].copy()/30
                        if shot in swing:
                            pp[:min(3,len(pp))]+=swing[shot]/min(3,len(pp)) if actor==p else 0
                        else:pp[:]=np.nan
                        pair.append(pp)
                        integ=k['integrands'][lo+1:hi+1]/30
                        good=np.isfinite(pp).all()
                        rec[f'cost{p}']=float(pp.sum()) if good else np.nan
                        rec[f'd{p}']=float(np.linalg.norm(k['x'][hi]-k['x'][lo]))
                        for name,ix in [('L',0),('Xplus',2),('Xminus',3),('Xcurve',4)]:rec[f'{name}{p}']=float(integ[:,ix].sum()) if np.isfinite(integ[:,ix]).all() else np.nan
                        for name,ar in [('speed95',k['speed']),('accel95',k['tang']),('brake95',-k['tang'])]:
                            v=ar[lo+1:hi+1];rec[f'{name}{p}']=float(np.quantile(v,.95)) if np.isfinite(v).all() else np.nan
                        rec[f'coverage{p}']=float(np.isfinite(pp).mean())
                    if terminal:offset.append(offset[-1])
                    else:
                        pp=np.column_stack(pair);fc.append(pp);offset.append(offset[-1]+len(pp))
                    rows.append(rec);history.append(a)
        d=pd.DataFrame(rows);d.to_parquet(target,index=False,compression='zstd')
        np.savez_compressed(target.with_suffix('.npz'),cost=np.concatenate(fc) if fc else np.empty((0,2)),offset=np.array(offset))
        pd.DataFrame(rally_audit).to_csv(target.with_suffix('.rallies.csv'),index=False)
        dump(target.with_suffix('.done.json'),dict(rows=len(d),sha256=digest(target),frames_sha256=digest(target.with_suffix('.npz'))))
        print('extracted',match_name,len(d),'rows',flush=True);paths.append(target)
    tables=[];traces=[];offset=[0]
    for p in paths:
        d=pd.read_parquet(p);tables.append(d)
        with np.load(p.with_suffix('.npz')) as f:
            traces.append(f['cost']);offset.extend((f['offset'][1:]+offset[-1]).tolist())
    d=pd.concat(tables,ignore_index=True)
    d,label_audit=score_labels(d,raw)
    label_audit.to_csv(out/'winner_label_audit.csv',index=False)
    d['observed_pair']=np.isfinite(d[['cost0','cost1']]).all(1)
    d['valid_event']=(d.group>=0)&(d.event>=0)&((d.event!=2)|(d.next_action>=0))
    audits=[]
    for rid,q in d.groupby('rally_id',sort=False):
        cont=q[~q.terminal];complete=bool(cont.observed_pair.all())
        audits.append(dict(rally_id=rid,match=q.match.iloc[0],n_hits=len(q),complete_pair=complete,complete_A=bool(np.isfinite(cont.cost0).all()),complete_B=bool(np.isfinite(cont.cost1).all()),missing_transitions=int((~cont.observed_pair).sum()),first3_complete=bool(q.iloc[:min(3,len(cont))].observed_pair.all()),terminal_observed=bool(q.terminal.iloc[-1]),terminal_label_available=bool(q.event.iloc[-1]>=0)))
    audit=pd.DataFrame(audits)
    d['complete_rally']=d.rally_id.map(audit.set_index('rally_id').complete_pair)
    d.to_parquet(out/'events.parquet',index=False,compression='zstd')
    np.savez_compressed(out/'frame_costs.npz',cost=np.concatenate(traces),offset=np.array(offset))
    audit.to_csv(out/'rally_audit.csv',index=False)
    archived=pd.read_parquet(OLD/'motion_features.parquet')
    summary=dict(matches=int(d.match.nunique()),recorded_hits=int(len(d)),archived_player_rows=len(archived),archived_mid_rows=int(archived.compatible_mid_rally_event.sum()),archived_complete_T=int((archived.compatible_mid_rally_event & archived.T_move_s.notna()).sum()),archived_complete_features=int((archived.compatible_mid_rally_event & archived.feature_valid).sum()),rallies=len(audit),complete_pair_rallies=int(audit.complete_pair.sum()),complete_rallies_4plus=int((audit.complete_pair & (audit.n_hits>=4)&audit.terminal_label_available).sum()),observed_pair_transitions=int(d.observed_pair.sum()),missing_pair_transitions=int(((~d.terminal)&(~d.observed_pair)).sum()),common_state='last three shot types; current type conditioned; Q next shot type; N=10; no synthetic landing labels',D_status='available_with_explicit_100ms_swing_allocation_assumption',causality='one-sided court sample; exponential position filter; backward derivatives; upstream bbox/hit annotations may be inferred offline',M3=dict(beta=BETA.tolist(),denominator=DENOM,v0=V0,kappa=KAPPA),normalization_limitation='frozen imported BFMD normalization uses historical 8 matches; preserved by instruction, not fold-estimated',swing_service_proxy='mean of frozen eight mid-rally swing costs, positive; not measured service cost')
    dump(out/'data_audit.json',summary)
    return d


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    reconstruct(a.raw,a.out)


if __name__=='__main__':main()
