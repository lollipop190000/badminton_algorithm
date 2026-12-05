"""Download released Bellman grid parts and verify reconstructed NumPy files."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import quote
from urllib.request import urlopen

import zstandard


GRIDS = ("m0-axelsen", "m3-axelsen")
RELEASE = "https://github.com/lollipop190000/badminton_algorithm/releases/download/axelsen-bellman-grids-20261204"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, spec):
    return (path.is_file() and path.stat().st_size == spec["bytes"]
            and sha256(path) == spec["sha256"])


def read_asset(spec, cache, release):
    filename = spec["name"]
    if Path(filename).name != filename or filename in (".", ".."):
        raise ValueError("Invalid asset name")
    path = cache / filename
    if check(path, spec):
        return path
    temporary = path.with_suffix(path.suffix + ".partial")
    with urlopen(f"{release}/{quote(filename, safe='')}", timeout=120) as source, temporary.open("wb") as out:
        shutil.copyfileobj(source, out, length=4 * 1024**2)
    if not check(temporary, spec):
        raise ValueError(f"Downloaded asset has the wrong size or SHA256: {filename}")
    temporary.replace(path)
    return path


def restore(name, grid, destination, cache, release):
    comparison = destination / name
    grid_dir = comparison / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("integrated_A.json", "grid_status.json", "config.json"):
        path = read_asset(grid["metadata"][filename], cache, release)
        directory = comparison if filename == "config.json" else grid_dir
        shutil.copyfile(path, directory / filename)
    spec = grid["array"]
    array = grid_dir / "integrated_A.npy"
    if not check(array, spec):
        temporary = array.with_suffix(".partial")
        restored_hash = hashlib.sha256()
        restored_bytes = 0
        decompressor = zstandard.ZstdDecompressor()
        with temporary.open("wb") as out:
            for part in spec["parts"]:
                path = read_asset(part, cache, release)
                before = restored_bytes
                with path.open("rb") as src, decompressor.stream_reader(src) as reader:
                    while chunk := reader.read(4 * 1024**2):
                        out.write(chunk)
                        restored_hash.update(chunk)
                        restored_bytes += len(chunk)
                if restored_bytes - before != part["grid_bytes"]:
                    raise ValueError(f"Incorrect decompressed length for {part['name']}")
        if restored_bytes != spec["bytes"] or restored_hash.hexdigest() != spec["sha256"]:
            raise ValueError(f"Incorrect reconstructed size or SHA256 for {name}")
        temporary.replace(array)
    print(f"{name}: {spec['bytes']} bytes, SHA256 {spec['sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--grid", choices=GRIDS, action="append")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    else:
        with urlopen(f"{RELEASE}/archive.json", timeout=120) as stream:
            manifest = json.load(stream)
    if manifest.get("schema_version") != 1 or set(manifest["grids"]) != set(GRIDS):
        raise ValueError("Unexpected release manifest")
    for name in args.grid or GRIDS:
        restore(name, manifest["grids"][name], args.output, args.cache, RELEASE)


if __name__ == "__main__":
    main()
