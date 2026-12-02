"""Pinned original CSV audit; caches raw files outside the publication tree."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen,Request
from urllib.parse import quote
import hashlib,json,sys
import numpy as np
import pandas as pd
from data_audit import ROOT,write_json

REF='45517f7d4cb936b03f3eabf939cc7959d39226fe'
PREFIXES={'ShuttleSet':'ShuttleSet/','ShuttleSet22':'CoachAI-Challenge-IJCAI2023/ShuttleSet22/'}


def run(out,cache,tree_path=None):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    if tree_path:tree=json.loads(Path(tree_path).read_text())
    else:
        request=Request(f'https://api.github.com/repos/wywyWang/CoachAI-Projects/git/trees/{REF}?recursive=1',headers={'User-Agent':'RnE-research'})
        tree=json.load(urlopen(request,timeout=60))
    if tree.get('truncated'):raise ValueError('Truncated source tree')
    tasks=[]
    for dataset,prefix in PREFIXES.items():
        tasks.extend((dataset,prefix,x) for x in tree['tree'] if x['type']=='blob' and x['path'].startswith(prefix) and '/set/' in x['path'] and x['path'].endswith('.csv'))
    def fetch(task):
        dataset,prefix,x=task;p=cache/dataset/x['path'][len(prefix):];p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            p.write_bytes(urlopen('https://raw.githubusercontent.com/wywyWang/CoachAI-Projects/'+REF+'/'+quote(x['path'],safe='/'),timeout=60).read())
        data=p.read_bytes();sha=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if sha!=x['sha']:raise ValueError('Raw source mismatch')
        return dict(dataset=dataset,path=x['path'],bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),git_blob_sha=sha)
    with ThreadPoolExecutor(max_workers=16) as pool:manifest=list(pool.map(fetch,tasks))
    pd.DataFrame(manifest).to_csv(out/'upstream_source_manifest.csv',index=False)
    counts=[];schemas=[];matches=[];external_candidates=[]
    existing=pd.read_csv(ROOT/'01_data_16zone/results/processed/merged_elite_QF_SF_F.csv')
    for dataset in PREFIXES:
        base=cache/dataset/'set';meta=pd.read_csv(base/'match.csv');tables=[]
        for path in sorted(base.glob('*/set*.csv')):
            t=pd.read_csv(path);t['video']=path.parent.name;t['source_set']=path.name;tables.append(t)
            schemas.append(dict(dataset=dataset,path=path.relative_to(cache).as_posix(),rows=len(t),columns=';'.join(t.columns),
                landing_frame_column_present=any('landing' in c.lower() and ('time' in c.lower() or 'frame' in c.lower()) for c in t.columns)))
        raw=pd.concat(tables,ignore_index=True)
        # Both filled labels and last rows are audited; they need not coincide in flawed raw rallies.
        last=raw.sort_values(['video','source_set','rally','ball_round']).groupby(['video','source_set','rally'],sort=False).tail(1)
        for scope,q in [('all_rows',raw),('last_recorded_row',last),('nonmissing_lose_reason',raw[raw.lose_reason.notna()])]:
            for reason,n in q.lose_reason.fillna('<MISSING>').value_counts().items():counts.append(dict(dataset=dataset,scope=scope,reason=reason,n=n))
        old=set(existing.video)
        for video,g in raw.groupby('video'):
            overlap=video in old
            matches.append(dict(dataset=dataset,video=video,n_rows=len(g),existing_main_subset=overlap))
            if not overlap:external_candidates.append(dict(dataset=dataset,video=video,n_rows=len(g)))
    pd.DataFrame(counts).to_csv(out/'upstream_terminal_reason_counts.csv',index=False)
    pd.DataFrame(schemas).to_csv(out/'upstream_csv_schema_audit.csv',index=False)
    pd.DataFrame(matches).to_csv(out/'upstream_match_overlap.csv',index=False)
    pd.DataFrame(external_candidates,columns=['dataset','video','n_rows']).to_csv(out/'external_match_candidates.csv',index=False)
    write_json(out/'external_validation_availability.json',dict(candidate_match_files=len(external_candidates),
        scope='Raw matches absent from the retained elite subset; not automatically independent of historical development',
        no_new_verified_capacity_failure_or_landing_time_labels=True,
        causal_policy_validation='BLOCKED: observational source and missing cause labels'))
    print('UPSTREAM AUDIT',len(manifest),'files',len(external_candidates),'candidate matches',flush=True)
    return cache,external_candidates


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--tree',type=Path)
    a=p.parse_args();run(a.out,a.cache,a.tree)
