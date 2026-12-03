"""Public pinned ShuttleSet CSV field completeness, never an unknown/private host.

The GitHub repository was independently checked public before execution. Files
are restricted to its known data prefixes and verified against prior hashes.
This does not attempt the rejected private/unknown Google Drive access.
"""
import json,hashlib
from pathlib import Path,PurePosixPath
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from urllib.parse import quote
import numpy as np
import pandas as pd
from . import ROOT,TOPIC,PRIOR,KEY,write_json

REF='45517f7d4cb936b03f3eabf939cc7959d39226fe'
PUBLIC_BASE='https://raw.githubusercontent.com/wywyWang/CoachAI-Projects/'+REF+'/'
FIELDS=['landing_x','landing_y','landing_area','hit_x','hit_y','hit_height','type','opponent_location_x','opponent_location_y','lose_reason']

def run(out):
    if (out/'raw_field_audit_completed.json').exists():return
    f=pd.read_parquet(out/'estimated_stroke_demands.parquet');meta=pd.read_csv(ROOT/'01_data_16zone/results/processed/merged_elite_QF_SF_F.csv')
    source=pd.read_csv(PRIOR/'upstream_source_manifest.csv');videos=set(meta.video)
    cache=ROOT/'.runtime/capacity_terminal_public_csv';cache.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for row in source.to_dict('records'):
        path=PurePosixPath(row['path'])
        if path.parent.name not in videos or not path.name.startswith('set') or path.suffix!='.csv':continue
        if not (row['path'].startswith('ShuttleSet/') or row['path'].startswith('CoachAI-Challenge-IJCAI2023/ShuttleSet22/')):raise ValueError('Unexpected source prefix')
        tasks.append(row)
    def fetch(row):
        p=cache/row['git_blob_sha'];data=p.read_bytes() if p.exists() else urlopen(PUBLIC_BASE+quote(row['path'],safe='/'),timeout=45).read()
        if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Pinned public CSV hash mismatch')
        if not p.exists():p.write_bytes(data)
        import io
        raw=pd.read_csv(io.BytesIO(data));path=PurePosixPath(row['path']);raw['dataset']=row['dataset'];raw['video']=path.parent.name;raw['set_id']=int(path.stem[3:]);return raw
    with ThreadPoolExecutor(max_workers=8) as pool:tables=list(pool.map(fetch,tasks))
    raw=pd.concat(tables,ignore_index=True)
    raw['rally_local']=pd.to_numeric(raw.rally,errors='raise');raw['stroke_no']=pd.to_numeric(raw.ball_round,errors='raise')
    raw['raw_frame_num']=raw.frame_num
    join=['dataset','video','set_id','rally_local','stroke_no']
    duplicate=raw.duplicated(join,keep=False)
    raw.loc[duplicate,join].groupby(join,dropna=False).size().rename('source_rows').reset_index().to_csv(out/'raw_duplicate_source_keys.csv',index=False)
    # Ambiguous raw keys are never arbitrarily assigned to an archived stroke.
    raw=raw.loc[~duplicate].copy()
    q=meta[KEY+['dataset','video','rally_local','frame_num']].merge(raw[join+FIELDS+['raw_frame_num']],on=join,how='left',validate='one_to_one',indicator=True)
    matched=q['_merge'].eq('both')
    if not q.loc[matched,'frame_num'].eq(q.loc[matched,'raw_frame_num']).all():raise ValueError('Raw frame key mismatch')
    q=q.merge(f[KEY+['class','split']],on=KEY,validate='one_to_one')
    rows=[]
    for cls,g in q.groupby('class'):
        for field in FIELDS:rows.append(dict(event=cls,field=field,n=len(g),available=int(g[field].notna().sum()),fraction=float(g[field].notna().mean())))
    pd.DataFrame(rows).to_csv(out/'raw_field_availability.csv',index=False)
    q[q['class'].eq('U')].to_parquet(out/'raw_failure_fields.parquet',index=False,compression='zstd')
    source[source.path.isin([t['path'] for t in tasks])].to_csv(out/'raw_public_source_manifest.csv',index=False)
    write_json(out/'raw_field_audit_completed.json',dict(repository='wywyWang/CoachAI-Projects',public=True,ref=REF,files=len(tasks),ambiguous_source_rows=int(duplicate.sum()),rows_matched=int(q['_merge'].eq('both').sum()),rows=len(q),role='completeness audit only; no parameter refitting',failed_drive_source_reused=False))

if __name__=='__main__':run(TOPIC/'results/runs/20261202-replace-v1')
