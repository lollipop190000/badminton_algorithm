"""Pack, restore or recompute the 16 historical M0 Environment C baseline grids."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa


RUN = '20261125-updated-stamina-bellman-m0-all-codex'
PREFIX = 'm0-baseline'
BLOCK = 4 * 1024**2
PART_BYTES = 512 * 1024**2


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def expected(repo):
    runs = repo / '14_stamina_policy_integration/results/runs'
    cfg = json.loads((runs / RUN / 'config.json').read_bytes())
    files = {}
    for run_id in cfg['bellman_run']:
        artifact = runs / run_id / 'stamina_bellman_grid_artifacts.json'
        for row in json.loads(artifact.read_bytes()):
            if row['model_id'] != 'M0_v2':
                continue
            pair = f"p{row['p_A']}_p{row['p_B']}"
            if pair in files:
                raise ValueError(f'Ambiguous historical pair {pair}')
            records = {}
            for item in row['files']:
                path = Path(item['path'])
                required_parent = Path('.runtime/outputs/stamina_bellman_grids') / run_id
                if path.parent != required_parent or path.stem != f'M0_v2_C_{pair}_A':
                    raise ValueError(f'Unexpected historical path {path}')
                records[path.suffix] = dict(**item, relative=path.relative_to('.runtime').as_posix())
            if set(records) != {'.json', '.npy'}:
                raise ValueError(f'Missing archive record for {pair}')
            files[pair] = records
    if set(files) != {f'p{a}_p{b}' for a in (25, 50, 75, 90) for b in (25, 50, 75, 90)}:
        raise ValueError('Historical M0 baselines require all 16 pairings')
    return files


def output_path(root, relative):
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Grid target is outside runtime')
    return target


def check_file(path, spec):
    return path.is_file() and path.stat().st_size == spec['bytes'] and digest(path) == spec['sha256']


def install(source, destination, spec):
    """Atomically publish verified bytes without replacing an existing file."""
    try:
        if os.name == 'nt':
            source.rename(destination)
        else:
            destination.hardlink_to(source)
    except FileExistsError:
        if not check_file(destination, spec):
            raise


def pack(repo, runtime, directory):
    files = expected(repo)
    directory.mkdir(exist_ok=False, parents=True)
    manifest = {'schema': 1, 'encoding': 'independent zstd frames', 'source': RUN, 'grids': {}}
    for pair, records in files.items():
        model = records['.npy']
        path = output_path(runtime, model['relative'])
        meta = records['.json']
        meta_file = output_path(runtime, meta['relative'])
        if not check_file(meta_file, meta) or path.stat().st_size != model['bytes']:
            raise ValueError(f'Damaged source in {pair}')
        parts = []
        raw_digest = hashlib.sha256()
        with path.open('rb') as f:
            remaining = path.stat().st_size
            while remaining:
                size = min(PART_BYTES, remaining)
                name = f'{PREFIX}-{pair}-{len(parts):02d}.zst'
                archive = directory / name
                with pa.output_stream(str(archive), compression='zstd') as out:
                    left = size
                    while left:
                        data = f.read(min(BLOCK, left))
                        if not data:
                            raise EOFError(path)
                        raw_digest.update(data)
                        out.write(data)
                        left -= len(data)
                parts.append(dict(name=name, raw_bytes=size, bytes=archive.stat().st_size, sha256=digest(archive)))
                remaining -= size
        if raw_digest.hexdigest() != model['sha256']:
            raise ValueError(f'{pair} source differs from historical SHA256')
        with path.open('rb') as f:
            header = np.lib.format.read_magic(f)
            if header != (1, 0):
                raise ValueError(f'Unexpected historical npy format {header}')
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        if shape[2:] != (8192, 1) or dtype != np.dtype('<f8'):
            raise ValueError('Unexpected archived M0 layout')
        manifest['grids'][pair] = dict(metadata=meta_file.read_bytes().decode('utf-8'), parts=parts,
                                       intervals=[shape[0]-1, shape[1]-1], bytes=model['bytes'],
                                       sha256=model['sha256'])
        print(f'{pair} compressed and source verified', flush=True)
    (directory / f'{PREFIX}-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def restore_part(archive, part, out, cumulative):
    if not check_file(archive, part):
        raise ValueError(f'Damaged or missing part {archive.name}')
    count = 0
    with pa.input_stream(str(archive), compression='zstd') as src:
        while data := src.read(BLOCK):
            count += len(data)
            if count > part['raw_bytes']:
                raise ValueError('Decompressed part exceeds declared size')
            cumulative.update(data)
            out.write(data)
    if count != part['raw_bytes']:
        raise ValueError(f'Wrong decompressed length for {archive.name}')


def restore(repo, runtime, directory, rebuild=False, input_runtime=None, manifest_path=None):
    files = expected(repo)
    manifest = json.loads((manifest_path or (directory / f'{PREFIX}-manifest.json')).read_bytes())
    if manifest.get('schema') != 1 or set(manifest['grids']) != set(files) or manifest.get('source') != RUN:
        raise ValueError('Incompatible M0 baseline manifest')
    kernel = None
    if rebuild:
        from src.stamina_bellman import solve_value_grid
        from src.stamina_environment import build_environments
        kernel = build_environments(input_runtime or runtime, 'M0_v2')[2]['C']
    for pair, records in files.items():
        grid = manifest['grids'][pair]
        array, sidecar = records['.npy'], records['.json']
        target = output_path(runtime, array['relative'])
        meta_path = output_path(runtime, sidecar['relative'])
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = grid['metadata'].encode('utf-8')
        if (len(meta) != sidecar['bytes'] or hashlib.sha256(meta).hexdigest() != sidecar['sha256']
                or grid['sha256'] != array['sha256'] or grid['bytes'] != array['bytes']):
            raise ValueError(f'Manifest differs from repository for {pair}')
        if meta_path.exists() and not check_file(meta_path, sidecar):
            raise FileExistsError(f'Different local metadata already exists at {meta_path}')
        if target.exists():
            if not check_file(target, array):
                raise FileExistsError(f'Different local array already exists at {target}')
        else:
            with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
                path = Path(temporary) / target.name
                if rebuild:
                    totals = json.loads(meta)
                    fitted = solve_value_grid(kernel, totals['budget_a'], totals['budget_b'],
                                              intervals=grid['intervals'], storage_path=path)
                    fitted.values.flush()
                    fitted.values._mmap.close()
                    if not check_file(path, array):
                        raise ValueError(f'Recomputed {pair} did not reproduce the historical SHA256')
                else:
                    checksum = hashlib.sha256()
                    with path.open('xb') as out:
                        for i, part in enumerate(grid['parts']):
                            if (part['name'] != f'{PREFIX}-{pair}-{i:02d}.zst'
                                    or not 0 < part['raw_bytes'] <= PART_BYTES):
                                raise ValueError(f'Invalid archive part for {pair}')
                            restore_part(directory / part['name'], part, out, checksum)
                    if path.stat().st_size != array['bytes'] or checksum.hexdigest() != array['sha256']:
                        raise ValueError(f'Historical array hash mismatch for {pair}')
                install(path, target, array)
        if not meta_path.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
                path = Path(temporary) / meta_path.name
                path.write_bytes(meta)
                install(path, meta_path, sidecar)
        print(f'{pair} baseline ready', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('pack', 'restore', 'rebuild'))
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--runtime', type=Path)
    p.add_argument('--input-runtime', type=Path, help='Use a separate prepared input runtime for a clean rebuild')
    p.add_argument('--assets', type=Path, help='Directory of compressed parts and archive manifest')
    p.add_argument('--manifest', type=Path, help='Repository manifest for a numerical rebuild')
    p.add_argument('--threads', type=int, help='Numba threads for numerical rebuild; defaults to at most 10 available')
    args = p.parse_args()
    if args.assets is None and (args.mode != 'rebuild' or args.manifest is None):
        p.error('supply --assets, or use rebuild --manifest <manifest>')
    repo = args.repo.resolve()
    runtime = (args.runtime or repo / '.runtime').resolve()
    if args.mode == 'pack':
        pack(repo, runtime, args.assets)
    else:
        if args.mode == 'rebuild':
            import numba
            threads = min(10, numba.config.NUMBA_NUM_THREADS) if args.threads is None else args.threads
            numba.set_num_threads(threads)
        restore(repo, runtime, args.assets, args.mode == 'rebuild', args.input_runtime, args.manifest)


if __name__ == '__main__':
    main()
