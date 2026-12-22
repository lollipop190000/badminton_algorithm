"""Pack and verify the complete M0 rally logs, one GitHub Release asset per policy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import pyarrow.parquet as pq

POLICIES = ('baseline', 'zone', 'incoming')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def member_records(results, policy):
    records = {}
    for cond in range(32):
        label = f'condition_{cond:02}'
        summary = json.loads((results / 'rollout' / policy / (label + '.json')).read_text(encoding='utf-8'))
        if summary['policy'] != policy or summary['condition'] != cond or summary['samples'] != 20000:
            raise ValueError(f'Run summary differs at {policy}/{label}')
        for filename, row_key in [('hits.parquet', 'hits'), ('rallies.parquet', 'samples')]:
            expected = summary['files'][filename]
            records[f'{policy}/{label}/{filename}'] = dict(rows=summary[row_key], **expected)
    return records


def check_file(path, record):
    if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
        raise ValueError(f'File content differs from the run summary: {path.name}')
    if pq.ParquetFile(path).metadata.num_rows != record['rows']:
        raise ValueError(f'Parquet row count differs from the run summary: {path.name}')


def manifest(results, policy):
    return dict(run_id=results.name, model='M0_v2', policy=policy, members=member_records(results, policy))


def pack(results, raw, assets, policy):
    payload = manifest(results, policy)
    asset = assets / f'{results.name}-{policy}-rollout.zip'
    catalog = results / 'raw_assets' / (policy + '.json')
    if asset.exists() or catalog.exists():
        raise FileExistsError(f'Asset already packaged: {asset}')
    assets.mkdir(parents=True, exist_ok=True)
    catalog.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=assets) as temp:
        staged = Path(temp) / asset.name
        with zipfile.ZipFile(staged, 'x', compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(zipfile.ZipInfo('manifest.json'), json_bytes(payload))
            for member, record in payload['members'].items():
                path = raw / member
                check_file(path, record)
                with path.open('rb') as src, archive.open(zipfile.ZipInfo(member), 'w') as dest:
                    shutil.copyfileobj(src, dest, 1024*1024)
        record = dict(filename=asset.name, bytes=staged.stat().st_size, sha256=digest(staged), **payload)
        staged.rename(asset)
    with catalog.open('xb') as dest:
        dest.write(json_bytes(record))
    return asset


def restore(results, asset, raw, policy):
    """Authenticate before extraction; only exact run-controlled member names may be created."""
    record = json.loads((results / 'raw_assets' / (policy + '.json')).read_text(encoding='utf-8'))
    payload = manifest(results, policy)
    if (asset.name != record['filename'] or asset.stat().st_size != record['bytes'] or digest(asset) != record['sha256']
            or payload != {key: record[key] for key in payload}):
        raise ValueError('Release asset or catalog differs from run results')
    target = raw / policy
    if target.exists():
        raise FileExistsError(f'Destination exists: {target}')
    raw.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        stage = Path(tmp)
        with zipfile.ZipFile(asset, 'r') as archive:
            allowed = ['manifest.json', *payload['members']]
            if sorted(archive.namelist()) != sorted(allowed) or archive.read('manifest.json') != json_bytes(payload):
                raise ValueError('Unexpected, duplicate, or missing archive members')
            for member, entry in payload['members'].items():
                path = stage / member
                path.parent.mkdir(parents=True, exist_ok=True)
                if archive.getinfo(member).file_size != entry['bytes']:
                    raise ValueError(f'Invalid declared member length: {member}')
                with archive.open(member) as source, path.open('xb') as out:
                    shutil.copyfileobj(source, out, 1024*1024)
                check_file(path, entry)
        (stage / policy).rename(target)
    return target


if __name__ == '__main__':
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('operation', choices=['pack', 'restore'])
    cmd.add_argument('--results-dir', type=Path, required=True)
    cmd.add_argument('--raw-dir', type=Path, required=True)
    cmd.add_argument('--assets-dir', type=Path, required=True)
    cmd.add_argument('--policy', choices=POLICIES, required=True)
    args = cmd.parse_args()
    if args.operation == 'pack':
        path = pack(args.results_dir, args.raw_dir, args.assets_dir, args.policy)
    else:
        asset = args.assets_dir / f'{args.results_dir.name}-{args.policy}-rollout.zip'
        path = restore(args.results_dir, asset, args.raw_dir, args.policy)
    print(path)

