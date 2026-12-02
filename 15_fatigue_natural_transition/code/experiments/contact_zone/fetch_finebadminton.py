"""Fetch or verify the pinned FineBadminton annotation release using the standard library."""

import argparse
import hashlib
import json
import os
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


REPOSITORY = "iLearn-Lab/Finebadminton-20K"
REVISION = "72cae601e08c83ee8ec7e19f8fd7850e9158af7d"
ANNOTATION_DIR = "finebadminton-20K"
CHECKED_MANIFEST = Path(__file__).with_name("finebadminton_sources.json")
RAW_MANIFEST = "ANNOTATIONS_MANIFEST.json"
HUB = "https://huggingface.co"


def read_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "badminton-research/source-verification"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def source_url(relative):
    return f"{HUB}/datasets/{REPOSITORY}/resolve/{REVISION}/{urllib.parse.quote(relative)}"


def legal_relative(relative):
    parts = Path(relative).parts
    if len(parts) != 2 or parts[0] != ANNOTATION_DIR or not parts[1].endswith("_updated.json"):
        raise ValueError(f"Unexpected author annotation path: {relative}")
    number = parts[1].removesuffix("_updated.json")
    if len(number) != 4 or not number.isascii() or not number.isdigit():
        raise ValueError(f"Unexpected author annotation filename: {relative}")
    return Path(*parts)


def put_once(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing file differs from the pinned source: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".part", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"Concurrent file differs from the pinned source: {path}")
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def canonical_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def fetch_annotation(raw_root, entry, offline):
    relative = entry["path"]
    destination = raw_root / legal_relative(relative)
    if destination.is_file():
        blob = destination.read_bytes()
    elif offline:
        raise FileNotFoundError(destination)
    else:
        blob = read_url(source_url(relative))
    digest = hashlib.sha256(blob).hexdigest()
    git_oid = hashlib.sha1(f"blob {len(blob)}\0".encode("ascii") + blob).hexdigest()
    if len(blob) != entry["size"] or git_oid != entry["git_blob_oid"]:
        raise ValueError(f"Pinned author size or Git object differs: {relative}")
    if "sha256" in entry and digest != entry["sha256"]:
        raise ValueError(f"SHA256 differs: {relative}")
    if not offline:
        put_once(destination, blob)
    return {"path": relative, "size": len(blob), "git_blob_oid": git_oid, "sha256": digest}


def run(raw_root, offline=False, initialize=False):
    raw_root = Path(raw_root)
    if initialize:
        if offline:
            raise ValueError("Initializing the author inventory requires network access.")
        url = f"{HUB}/api/datasets/{REPOSITORY}/tree/{REVISION}/{ANNOTATION_DIR}?limit=100"
        tree = json.loads(read_url(url))
        registry = [{"path": e["path"], "size": e["size"], "git_blob_oid": e["oid"]} for e in tree]
    else:
        published = json.loads(CHECKED_MANIFEST.read_bytes())
        if published["repository"] != REPOSITORY or published["revision"] != REVISION:
            raise ValueError("Checked-in manifest has a different source revision.")
        registry = published["files"]
    if len(registry) != 70 or len({r["path"] for r in registry}) != 70:
        raise ValueError("Expected the 70 distinct annotation files in the author release.")
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(lambda row: fetch_annotation(raw_root, row, offline), registry))
    files.sort(key=lambda row: row["path"])
    manifest = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "data_card": f"{HUB}/datasets/{REPOSITORY}/blob/{REVISION}/README.md",
        "paper": "https://doi.org/10.1145/3746027.3758218",
        "license_from_data_card": "apache-2.0",
        "file_count": len(files),
        "total_bytes": sum(row["size"] for row in files),
        "files": files,
    }
    encoded = canonical_bytes(manifest)
    if initialize:
        put_once(CHECKED_MANIFEST, encoded)
    elif json.loads(CHECKED_MANIFEST.read_bytes()) != manifest:
        raise ValueError("Verified annotation inventory differs from checked-in manifest.")
    if offline:
        if json.loads((raw_root / RAW_MANIFEST).read_bytes()) != manifest:
            raise ValueError("Cached annotation inventory differs from checked-in manifest.")
    else:
        put_once(raw_root / RAW_MANIFEST, encoded)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Read the local cache without network access.")
    parser.add_argument("--initialize-inventory", action="store_true", help="Reproduce the manifest from the pinned author tree.")
    args = parser.parse_args()
    result = run(args.raw_root, args.verify_only, args.initialize_inventory)
    print(f'{result["file_count"]} annotations, {result["total_bytes"]} bytes, revision {result["revision"]}')
