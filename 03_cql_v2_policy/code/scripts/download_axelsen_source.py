"""Restore the Axelsen input archive from the run's public, pinned source manifest."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

PINNED_ROOT = "/wywyWang/CoachAI-Projects/45517f7d4cb936b03f3eabf939cc7959d39226fe/"
ENTRY = re.compile(r"LICENSE|ShuttleSet(?:22)?/set/(?:[^/\\:]+/set[1-9]\d*\.csv|(?:match|homography)\.csv)")

def retrieve(row):
    name = row["archive_path"]
    url = urlsplit(row["upstream_url"])
    if (
        ENTRY.fullmatch(name) is None
        or any(part in {".", ".."} for part in name.split("/"))
        or url.scheme != "https"
        or url.netloc != "raw.githubusercontent.com"
        or not url.path.startswith(PINNED_ROOT)
        or url.query
        or url.fragment
    ):
        raise ValueError(f"Unexpected upstream source: {name}")
    with urlopen(row["upstream_url"], timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Upstream file checksum differs: {name}")
    return name, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-directory", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    path = args.manifest_directory
    with (path / "file_checksums.csv").open(encoding="utf-8", newline="") as source:
        assets = list(csv.DictReader(source))
    if len(assets) != 50 or len({row["archive_path"] for row in assets}) != len(assets):
        raise ValueError("Expected the recorded 45 set CSVs, four metadata files and license")
    with ThreadPoolExecutor(max_workers=8) as pool:
        assets_bytes = dict(pool.map(retrieve, assets))
    prefix = "axelsen_raw_20_matches/"
    with ZipFile(args.archive, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in assets_bytes.items():
            archive.writestr(prefix + name, data)
        for name in ("matches.csv", "file_checksums.csv"):
            archive.writestr(prefix + name, (path / name).read_bytes())
    print(f"Restored {len(assets_bytes)} checksum-verified upstream assets.")


if __name__ == "__main__":
    main()
