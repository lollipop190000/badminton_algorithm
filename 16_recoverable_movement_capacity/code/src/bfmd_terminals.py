"""Read original BFMD terminal bounce/net labels and actual post-hit tracks.

These labels supply terminal time and a ground-contact proxy, not a fatigue
cause. Landing-directed required motion is explicitly a conditional proxy.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import hashlib,json,collections
import numpy as np
import pandas as pd
import cv2
from data_audit import ROOT,write_json

CATEGORIES=['metadata','shuttle','player_bbox','hit_inferred','shot_type','court_perframe']


def download(cache,out):
    cache=Path(cache);m=json.loads((ROOT/'08_bfmd_kinematics/results/source_audit/download_manifest.json').read_text())
    tasks=[(category,item) for category in CATEGORIES for item in m[category]]
    def get(task):
        category,item=task;p=cache/category/item['name'];p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            d=urlopen('https://drive.usercontent.google.com/download?id='+item['id']+'&export=download&confirm=t',timeout=60).read()
            json.loads(d);p.write_bytes(d)
        d=p.read_bytes()
        return dict(category=category,match_name=item['name'][:-5],bytes=len(d),sha256=hashlib.sha256(d).hexdigest(),drive_id=item['id'])
    rows=[]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for r in pool.map(get,tasks):rows.append(r)
    pd.DataFrame(rows).to_csv(out/'bfmd_terminal_source_manifest.csv',index=False)
    return cache


def read(path):
    j=json.loads(path.read_text());return j[0] if isinstance(j,list) else j


def audit(cache,out):
    cache=Path(cache);records=[];labels=[];trajectory=[];failures=[]
    split=pd.read_csv(ROOT/'08_bfmd_kinematics/results/bfmd_zago/match_split_manifest.csv').set_index('match_name').split
    for mp in sorted((cache/'metadata').glob('*.json')):
        name=mp.stem;meta=read(mp);hits=read(cache/'hit_inferred'/mp.name)['hits'];shots=read(cache/'shot_type'/mp.name)
        shuttle=read(cache/'shuttle'/mp.name)['predictions'][0]['result'][0]['value']['sequence']
        bbox=read(cache/'player_bbox'/mp.name)['annotations'][0]['result'];cpf=read(cache/'court_perframe'/mp.name)
        width,height=cpf['resolution']['width'],cpf['resolution']['height'];fps=cpf['fps']
        tracks={r['value']['labels'][0]:{int(v['frame']):v for v in r['value']['sequence'] if v.get('enabled',True)} for r in bbox}
        ball={int(v['frame']):v for v in shuttle if v.get('enabled',True)}
        perframe=sorted(cpf['frames'],key=lambda x:x['frame_idx']);cf=np.array([r['frame_idx'] for r in perframe])
        pointlabels=collections.defaultdict(list)
        for a in shots['annotations']:
            for r in a['result']:
                v=r['value']
                for label in v.get('timelinelabels',[]):
                    for rg in v.get('ranges',[]):pointlabels[label].append((int(rg['start']),int(rg['end'])))
        for label,v in pointlabels.items():labels.append(dict(match_name=name,label=label,n=len(v)))
        def ground(fr,x,y):
            ii=int(np.argmin(abs(cf-fr)));corners=np.asarray(perframe[ii]['corners'],np.float32)
            H=cv2.getPerspectiveTransform(corners,np.array([[0,0],[6.1,0],[6.1,13.4],[0,13.4]],np.float32))
            a=H@np.array([x,y,1.]);return a[:2]/a[2]
        def player(side,fr):
            label='Top_Player' if side=='top' else 'Bottom_Player';t=tracks[label]
            if fr not in t:return None
            r=t[fr];return ground(fr,(r['x']+r['width']/2)/100*width,(r['y']+r['height'])/100*height)
        def ballpoint(fr):
            near=[x for x in [fr,fr-1,fr+1] if x in ball]
            if not near:return None,None
            chosen=near[0];r=ball[chosen]
            # Release stores centre position in x/y (documented original schema).
            return ground(chosen,r['x']/100*width,r['y']/100*height),chosen
        for gn,game in meta['games'].items():
            game_number=int(gn.removeprefix('game'))
            events=game.get('score_events',[])
            for rally_index,r in enumerate(game['rallies']):
                start,end=int(r['start']),int(r['end'])
                hh=[h for h in hits if start<=h['frame']<=end]
                if not hh:continue
                last=hh[-1];fr=int(last['frame']);side=last['side'];recv='bottom' if side=='top' else 'top'
                bounces=[a for a,b in pointlabels['bounce'] if fr<a<=end+2]
                nets=[a for a,b in pointlabels['net_hit'] if fr<=a<=end+2]
                bounce=min(bounces) if bounces else None
                match_event=next((e for e in events if abs(e['rally_start']-start)<=1),None)
                winner=meta.get(match_event['winner']+'_name') if match_event and match_event.get('winner') else None
                hitwin=winner==last.get('player') if winner else None
                initial=player(recv,fr)
                terminal,ball_frame=ballpoint(bounce) if bounce is not None else (None,None)
                final=player(recv,bounce) if bounce is not None else None
                dt=(bounce-fr)/fps if bounce is not None else None
                inside=bool(0<=terminal[0]<=6.1 and 0<=terminal[1]<=13.4) if terminal is not None else None
                singles_inside=bool(.46<=terminal[0]<=5.64 and 0<=terminal[1]<=13.4) if terminal is not None else None
                on_receiver_half=bool(terminal[1]>6.7 if recv=='bottom' else terminal[1]<6.7) if terminal is not None else None
                candidate=bool(hitwin and singles_inside and on_receiver_half and bounce is not None)
                event_class='U_candidate' if candidate else 'net_actor_loss' if nets and hitwin is False else 'other_or_ambiguous'
                distance=float(np.linalg.norm(terminal-initial)) if initial is not None and terminal is not None else None
                performed=float(np.linalg.norm(final-initial)) if initial is not None and final is not None else None
                # Stroke-to-bounce displacement demand differs from what the receiver actually performed.
                records.append(dict(match_name=name,split=split[name],game=game_number,rally_index=rally_index,
                    rally_start=start,rally_end=end,last_hit_frame=fr,n_hits=len(hh),hitter=last.get('player'),receiver_side=recv,
                    winner=winner,last_hitter_won=hitwin,manual_bounce_frame=bounce,shuttle_sample_frame=ball_frame,net_label=bool(nets),
                    terminal_class=event_class,bounce_dt_s=dt,ground_x=terminal[0] if terminal is not None else None,ground_y=terminal[1] if terminal is not None else None,
                    receiver_start_x=initial[0] if initial is not None else None,receiver_start_y=initial[1] if initial is not None else None,
                    landing_directed_distance_m=distance,actual_net_displacement_m=performed,
                    fatigue_cause='UNIDENTIFIED',physical_minimum_over_all_interceptions=False,
                    confidence='manual timeline + inferred hit + automatic 2D track; no new expert/video confirmation'))
                if candidate and distance is not None:
                    for reach in [0.,.5,1.]:
                        target=max(0,distance-reach)
                        failures.append(dict(match_name=name,split=split[name],game=game_number,rally_index=rally_index,
                            reach_assumed_m=reach,demand_distance_proxy_m=target,bounce_dt_s=dt,
                            average_speed_proxy_mps=target/dt if dt>0 else None,
                            rest_start_constant_acceleration_proxy_mps2=2*target/dt**2 if dt>0 else None,
                            B_acceleration_proxy_m=2*target**2/(9.81*dt**2) if dt>0 else None,
                            interpretation='landing-directed rest-start constant-acceleration proxy; NOT a physical bound over all possible earlier interceptions'))
                if candidate:
                    for ff in range(fr,bounce+1):
                        pp=player(recv,ff);bb=ball.get(ff)
                        trajectory.append(dict(match_name=name,game=game_number,rally_index=rally_index,frame=ff,
                            receiver_x=pp[0] if pp is not None else None,receiver_y=pp[1] if pp is not None else None,
                            shuttle_image_x=bb['x'] if bb else None,shuttle_image_y=bb['y'] if bb else None,
                            shuttle_ground_projection_valid=(ff==bounce)))
    d=pd.DataFrame(records);d.to_parquet(out/'bfmd_terminal_event_audit.parquet',index=False,compression='zstd')
    pd.DataFrame(labels).to_csv(out/'bfmd_original_timeline_labels.csv',index=False)
    pd.DataFrame(failures).to_parquet(out/'bfmd_terminal_demand_proxies.parquet',index=False,compression='zstd')
    pd.DataFrame(trajectory).to_parquet(out/'bfmd_terminal_tracks.parquet',index=False,compression='zstd')
    summary=dict(matches=d.match_name.nunique(),rallies=len(d),manual_bounce_times=int(d.manual_bounce_frame.notna().sum()),
        landing_position_proxies=int(d.ground_x.notna().sum()),return_failure_candidates=int(d.terminal_class.eq('U_candidate').sum()),
        classes=d.terminal_class.value_counts().to_dict(),verified_fatigue_causes=0,
        demand_scope='landing-directed conditional proxies; earlier interception/initial velocity/reaction/reach not identified',
        independence='all BFMD matches previously used for cost transfer development/evaluation; not independent end-to-end validation')
    write_json(out/'bfmd_terminal_summary.json',summary);print('BFMD TERMINALS',summary,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);a=p.parse_args();download(a.cache,a.out);audit(a.cache,a.out)
