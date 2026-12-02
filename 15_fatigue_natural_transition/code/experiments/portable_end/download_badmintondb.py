"""Retrieve the nine published BadmintonDB JSON annotations at a pinned revision."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


REVISION = "ddc0322610ef91226fe215afa841de28052b206d"
UPSTREAM = "kwban/badminton-db"


def fetch(url):
    request = Request(url, headers={"User-Agent": "badminton-research-data-reader"})
    with urlopen(request, timeout=50) as response:
        return response.read()


def download(out):
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads(Path(__file__).with_name("badmintondb_inventory.json").read_text(encoding="utf-8"))
    if len(records) != 9:
        raise ValueError("Unexpected inventory of the pinned dataset")
    for row in records:
        path = out / Path(row["path"]).name
        data = path.read_bytes() if path.exists() else fetch(
            f"https://raw.githubusercontent.com/{UPSTREAM}/{REVISION}/{quote(row['path'])}")
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if digest != row["sha"] or len(data) != row["size"]:
            raise ValueError(f"Git blob checksum mismatch: {path}")
        if not path.exists():
            path.write_bytes(data)
        print(row["path"].split("-MS")[0], len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    download(parser.parse_args().destination)
