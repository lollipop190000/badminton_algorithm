"""Lossless binary splitting; reconstruct large arrays on demand, no recomputation."""
import json,shutil
from pathlib import Path
from . import ROOT,digest,write_json

def array_path(out,name):
    p=out/name
    if p.is_file():return p
    manifest=out/(name+'.parts.json')
    spec=json.loads(manifest.read_text());target=ROOT/'.runtime/capacity_terminal_arrays'/out.name/name
    if target.is_file() and target.stat().st_size==spec['bytes'] and digest(target)==spec['sha256']:return target
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('wb') as stream:
        for row in spec['parts']:
            source=out/row['path']
            if digest(source)!=row['sha256']:raise ValueError('Binary part hash mismatch')
            with source.open('rb') as s:shutil.copyfileobj(s,stream)
    if target.stat().st_size!=spec['bytes'] or digest(target)!=spec['sha256']:raise ValueError('Reconstructed array hash mismatch')
    return target

def package(out,threshold=12*1024*1024,part_size=8*1024*1024):
    """Only split newly generated own outputs; retain every original byte."""
    records=[]
    for p in sorted(out.glob('*.npz')):
        if 'checkpoint' in p.name or p.stat().st_size<=threshold:continue
        sha=digest(p);size=p.stat().st_size;parts=[]
        with p.open('rb') as stream:
            for number in range((size+part_size-1)//part_size):
                part=p.with_name(p.name+f'.part{number:03d}');part.write_bytes(stream.read(part_size));parts.append(dict(path=part.name,bytes=part.stat().st_size,sha256=digest(part)))
        write_json(p.with_name(p.name+'.parts.json'),dict(filename=p.name,bytes=size,sha256=sha,parts=parts))
        # Preserve existing local full file in ignored runtime, then verify exact reconstruction.
        target=ROOT/'.runtime/capacity_terminal_arrays'/out.name/p.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.move(p,target)
        if digest(array_path(out,p.name))!=sha:raise AssertionError('Lossless split validation')
        records.append(dict(filename=p.name,bytes=size,sha256=sha,parts=len(parts)))
    # A parquet directory remains readable by pandas.read_parquet at the same path.
    p=out/'resource_trajectories.parquet'
    if p.is_file() and p.stat().st_size>threshold:
        import pandas as pd,numpy as np
        table=pd.read_parquet(p);oldsha=digest(p);backup=ROOT/'.runtime/capacity_terminal_arrays'/out.name/p.name;backup.parent.mkdir(parents=True,exist_ok=True);shutil.move(p,backup);p.mkdir()
        for start in range(0,len(table),40000):table.iloc[start:start+40000].to_parquet(p/f'part_{start:07d}.parquet',index=False,compression='zstd')
        read=pd.read_parquet(p);pd.testing.assert_frame_equal(table.reset_index(drop=True),read.reset_index(drop=True),check_dtype=True)
        write_json(out/'resource_trajectory_partition.json',dict(rows=len(table),original_file_sha256=oldsha,values_verified_equal=True,files=[dict(path=str(x.relative_to(out)),sha256=digest(x)) for x in sorted(p.glob('*.parquet'))]))
    for m in out.glob('*.npz.parts.json'):
        spec=json.loads(m.read_text());array_path(out,spec['filename'])
    write_json(out/'binary_artifact_packaging.json',dict(lossless=True,newly_split=records,part_bytes=part_size,reconstruct_command='python run.py capacity-terminal --run-id '+out.name+' --stage unpack'))

def unpack(out):
    for m in sorted(out.glob('*.npz.parts.json')):
        spec=json.loads(m.read_text());print(array_path(out,spec['filename']))
