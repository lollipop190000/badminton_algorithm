"""Retrieve hash-pinned public BFMD annotations without downloading videos.

Source IDs and hashes are the existing research08 audited download manifest.
Raw files stay outside published research results. Existing valid files resume.
"""
import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def download(item, dest):
    parts = item['path'].replace('\\', '/').split('/')
    p = dest / 'annotations' / parts[-2] / parts[-1]
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and sha256(p) == item['sha256']:
        return {'file': str(p), 'sha256': item['sha256'], 'status': 'reused'}
    error = None
    for attempt in range(3):
        try:
            url = 'https://drive.usercontent.google.com/download'
            with requests.get(url, params={'id': item['drive_id'], 'export': 'download', 'confirm': 't'}, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                tmp = p.with_suffix('.download')
                with tmp.open('wb') as f:
                    for b in r.iter_content(4 << 20):
                        f.write(b)
            if sha256(tmp) != item['sha256']:
                raise ValueError('Pinned source hash mismatch: ' + p.name)
            tmp.replace(p)
            return {'file': str(p), 'sha256': item['sha256'], 'status': 'downloaded'}
        except Exception as exc:
            error = repr(exc)
    return {'file': str(p), 'status': 'failed', 'error': error}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', type=Path, required=True)
    ap.add_argument('--categories', default='metadata,hit_inferred,court,court_perframe,player_bbox,pose,shot_type')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    source = ROOT / '08_bfmd_kinematics/results/source_audit/download_audit.json'
    items = json.loads(source.read_text())['files']
    wanted = a.categories.split(',')
    items = [x for x in items if x['path'].replace('\\', '/').split('/')[-2] in wanted]
    results = []
    a.dest.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        fs = [pool.submit(download, x, a.dest) for x in items]
        for f in concurrent.futures.as_completed(fs):
            r = f.result()
            results.append(r)
            (a.dest / 'download_status.json').write_text(json.dumps(results, indent=2))
            print(len(results), len(items), r, flush=True)
    if any(x['status'] == 'failed' for x in results):
        raise SystemExit('Some pinned annotations could not be retrieved')


if __name__ == '__main__':
    main()
