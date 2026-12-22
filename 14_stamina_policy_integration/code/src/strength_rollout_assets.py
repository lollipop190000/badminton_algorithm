"""Stream full per-policy strength-rollout archives and verify public round trips."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from src.incoming_rollout_assets import check_file, digest, json_bytes, member_records
from src.incoming_rollout_assets import restore as restore_reference
from src.strength_rollout import MODELS, STRENGTHS

REFERENCE_RUN = '20261209-m0-incoming-v1'
REFERENCE_COMMIT = '8c6af0c95bce6bb6ff89d539c84cf5ce81f9c407'
REFERENCE_RELEASE = 'm0-incoming-raw-20261209'
REFERENCE_CATALOG_SHA256 = {
    'baseline': '6fd8dbea1ba540fe512f2017d625fad1dca0d466b79b784be2c642955aacc2ae',
    'zone': '86d8747362d84f4422e10270e272f96056de87afc1991972f8400cddb1a50e58',
    'incoming': '55d3cd88a6d0fbeef418d5b4f97c94cfd2506f6e4236850b78b3f34e722379d9',
}
CONFIGS = [('baseline', 'baseline')] + [(s, p) for s in STRENGTHS for p in ('zone', 'incoming')]


def prior_source(model, strength, policy):
    if model not in MODELS or (strength, policy) not in CONFIGS:
        raise ValueError('Unsupported model, strength or policy')
    return model == 'M0_v2' and strength in ('baseline', 'middle')


def source_dirs(results, raw, prior_results, prior_raw, model, strength, policy):
    if prior_source(model, strength, policy):
        if prior_results.name != REFERENCE_RUN:
            raise ValueError('Expected the published M0 reference run')
        return prior_results, prior_raw
    return results/model/strength, raw/model/strength


def catalog_path(results, model, strength, policy):
    return results/'raw_assets'/f'{model}-{strength}-{policy}.json'


def reference_catalog(prior_results, policy):
    path = prior_results/'raw_assets'/f'{policy}.json'
    if digest(path) != REFERENCE_CATALOG_SHA256[policy]:
        raise ValueError(f'Prior archive catalog differs from commit {REFERENCE_COMMIT}: {policy}')
    return json.loads(path.read_text(encoding='utf-8'))


def prepare(results, raw, prior_results, prior_raw, assets, model, strength, policy):
    reference = prior_source(model, strength, policy)
    catalog = catalog_path(results, model, strength, policy)
    if catalog.exists():
        raise FileExistsError(catalog)
    local_results, local_raw = source_dirs(results, raw, prior_results, prior_raw, model, strength, policy)
    members = member_records(local_results, policy)
    for member, row in members.items():
        check_file(local_raw/member, row)
    if reference:
        previous = reference_catalog(prior_results, policy)
        if (previous['members'] != members or previous['model'] != model or previous['policy'] != policy
                or previous['run_id'] != REFERENCE_RUN):
            raise ValueError('M0 reference run manifest differs from archived results')
        record = dict(reused_from=REFERENCE_RUN, source_commit=REFERENCE_COMMIT, release_tag=REFERENCE_RELEASE,
                      **previous, strength=strength)
    else:
        payload = dict(run_id=results.name, model=model, strength=strength, policy=policy, members=members)
        assets.mkdir(parents=True, exist_ok=True)
        asset = assets / f'{results.name}-{model}-{strength}-{policy}-rollout.zip'
        if asset.exists():
            raise FileExistsError(asset)
        with tempfile.TemporaryDirectory(dir=assets) as tmp:
            staged = Path(tmp)/asset.name
            with zipfile.ZipFile(staged, 'x', compression=zipfile.ZIP_STORED) as archive:
                archive.writestr(zipfile.ZipInfo('manifest.json'), json_bytes(payload))
                for member in members:
                    with (local_raw/member).open('rb') as src, archive.open(zipfile.ZipInfo(member), 'w') as out:
                        shutil.copyfileobj(src, out, 1024*1024)
            record = dict(filename=asset.name, bytes=staged.stat().st_size, sha256=digest(staged), **payload)
            staged.rename(asset)
    catalog.parent.mkdir(parents=True, exist_ok=True)
    with catalog.open('xb') as out:
        out.write(json_bytes(record))
    return record


def restore(results, raw, prior_results, prior_raw, assets, model, strength, policy):
    catalog = catalog_path(results, model, strength, policy)
    rec = json.loads(catalog.read_text(encoding='utf-8'))
    src_results, target_raw = source_dirs(results, raw, prior_results, prior_raw, model, strength, policy)
    expected = member_records(src_results, policy)
    if rec['members'] != expected or (rec['model'],rec['strength'],rec['policy']) != (model,strength,policy):
        raise ValueError('Catalog differs from tracked run')
    asset = assets / rec['filename']
    if prior_source(model, strength, policy):
        old = reference_catalog(prior_results, policy)
        if rec != dict(reused_from=REFERENCE_RUN,source_commit=REFERENCE_COMMIT,release_tag=REFERENCE_RELEASE,
                       **old,strength=strength):
            raise ValueError('Reference archive catalog was modified')
        return restore_reference(prior_results, asset, target_raw, policy)
    payload = dict(run_id=results.name, model=model, strength=strength, policy=policy, members=expected)
    if (rec['run_id'] != results.name or rec['filename'] != f'{results.name}-{model}-{strength}-{policy}-rollout.zip'
            or asset.stat().st_size != rec['bytes'] or digest(asset) != rec['sha256']):
        raise ValueError('Downloaded ZIP does not match tracked catalog')
    dest = target_raw / policy
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)
        with zipfile.ZipFile(asset) as archive:
            if (sorted(archive.namelist()) != sorted(['manifest.json', *expected])
                    or archive.read('manifest.json') != json_bytes(payload)):
                raise ValueError('Internal catalog or member names differ')
            for member, row in expected.items():
                p = staging/member
                if archive.getinfo(member).file_size != row['bytes']:
                    raise ValueError(f'Unexpected member length: {member}')
                p.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, p.open('xb') as out:
                    shutil.copyfileobj(src,out,1024*1024)
                check_file(p,row)
        (staging/policy).rename(dest)
    return dest


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('pack','restore'))
    for flag in ('results','raw','prior-results','prior-raw','assets'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--strength', choices=['baseline',*STRENGTHS])
    parser.add_argument('--policy', choices=['baseline','zone','incoming'])
    args=parser.parse_args()
    fn = prepare if args.operation == 'pack' else restore
    for model in MODELS:
        for strength,policy in CONFIGS:
            if all(want is None or want == actual for want,actual in
                   [(args.model,model),(args.strength,strength),(args.policy,policy)]):
                fn(args.results,args.raw,args.prior_results,args.prior_raw,args.assets,model,strength,policy)
                print(args.operation,model,strength,policy,flush=True)
