"""Rebuild the score-blind video/dyad split from published player metadata."""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from fetch_finebadminton import CHECKED_MANIFEST, canonical_bytes, put_once, source_url


HERE = Path(__file__).resolve().parent
SPLIT_SEED = "r30-fine-v1|"
ALIAS_FILE = HERE / "finebadminton_aliases.json"
TRANSLITERATE = str.maketrans({"ø": "o", "æ": "ae", "œ": "oe", "ł": "l", "ð": "d"})


def name_key(text):
    text = re.sub(r"\s*\([A-Z]{3}\)\s*$", "", str(text).strip(), flags=re.I)
    text = unicodedata.normalize("NFKD", text.casefold().translate(TRANSLITERATE))
    ascii_name = "".join(ch for ch in text if not unicodedata.combining(ch))
    words = sorted(re.findall("[a-z]+", ascii_name))
    if not words:
        raise ValueError(f"Empty player name: {text!r}")
    return "-".join(words)


def aliases():
    result = {}
    for row in json.loads(ALIAS_FILE.read_bytes())["aliases"]:
        canonical = name_key(row["canonical"])
        for variant in [row["canonical"], *row["variants"]]:
            key = name_key(variant)
            if result.setdefault(key, canonical) != canonical:
                raise ValueError(f"Conflicting player alias: {variant}")
    return result


def dyad(names, aliases_by_name):
    people = [name_key(s) for s in names]
    people = sorted(aliases_by_name.get(key, key) for key in people)
    if len(people) != 2 or people[0] == people[1]:
        raise ValueError(f"Expected two distinct players: {names}")
    return "__".join(people)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(raw_root, shuttle_manifest, bfmd_index, check=False):
    by_name = aliases()
    prior = defaultdict(set)
    shuttle = read_csv(shuttle_manifest)
    bfmd = [r for r in read_csv(bfmd_index) if r["player1"] and r["player2"]]
    if len(shuttle) != 91 or len(bfmd) != 12:
        raise ValueError("Check the published 91-match Shuttle manifest and 12-match BFMD singles index.")
    for row in shuttle:
        prior[dyad([row["player_A"], row["player_B"]], by_name)].add("Shuttle")
    for row in bfmd:
        prior[dyad([row["player1"], row["player2"]], by_name)].add("BFMD")
    prior[dyad(["Anthony Sinisuka Ginting", "Kento Momota"], by_name)].add("BadmintonDB")

    files = json.loads(CHECKED_MANIFEST.read_bytes())["files"]
    rows = []
    for entry in files:
        path = raw_root / entry["path"]
        if checksum(path) != entry["sha256"]:
            raise ValueError(f"Source SHA256 differs from pinned inventory: {path}")
        rallies = json.loads(path.read_bytes())
        video_id = path.name[:4]
        if {r["video"] for r in rallies} != {video_id + ".mp4"}:
            raise ValueError(f"Source video identity changes within {path}")
        nonempty_rosters = [r["playerList"] for r in rallies if r.get("playerList")]
        groups = {dyad([p["name"] for p in roster], by_name) for roster in nonempty_rosters}
        if len(groups) != 1:
            raise ValueError(f"Ambiguous roster in {path}: {groups}")
        group_id = groups.pop()
        player_a, player_b = group_id.split("__")
        group_hash = hashlib.sha256((SPLIT_SEED + group_id).encode("utf-8")).hexdigest()
        rows.append(dict(video_id=video_id, match_id=video_id, player_a=player_a, player_b=player_b,
                         group_id=group_id, group_sha256=group_hash, split="", split_reason="",
                         exclusion_reason="", prior_cohort="|".join(sorted(prior.get(group_id, ()))),
                         n_rallies=len(rallies), n_nonempty_rosters=len(nonempty_rosters),
                         source_path=entry["path"], source_url=source_url(entry["path"]), sha256=entry["sha256"]))

    field_review = next(row["group_id"] for row in rows if row["video_id"] == "0047")
    fresh = {r["group_id"]: r["group_sha256"] for r in rows if not r["prior_cohort"] and r["group_id"] != field_review}
    if len(fresh) != 49:
        raise ValueError(f"Expected 49 previously absent dyads after the field audit, found {len(fresh)}")
    rank = {group: i for i, group in enumerate(sorted(fresh, key=lambda group: (fresh[group], group)))}
    for row in rows:
        if row["prior_cohort"]:
            row["split"], row["split_reason"] = "train", "dyad_in_earlier_cohort"
        elif row["group_id"] == field_review:
            row["split"], row["split_reason"] = "train", "annotation_semantics_review_0047"
        else:
            i = rank[row["group_id"]]
            row["split"] = "train" if i < 12 else "validation" if i < 25 else "test"
            row["split_reason"] = f"novel_dyad_hash_rank_{i + 1}"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_blob = buf.getvalue().encode("utf-8")
    audit = {
        "seed": SPLIT_SEED, "split_unit": "unordered player dyad",
        "pooling_rule": "all prior dyads and field-audit video 0047 train only; remaining sorted-hash dyads: 12 train, 13 validation, 24 test",
        "baseline_cohorts": {"Shuttle": {"matches": len(shuttle), "manifest_sha256": checksum(shuttle_manifest)},
                             "BFMD": {"matches": len(bfmd), "manifest_sha256": checksum(bfmd_index)},
                             "BadmintonDB": {"matches": 9, "dyad": "Anthony Sinisuka Ginting / Kento Momota",
                                             "source": "https://github.com/kwban/badminton-db"}},
        "alias_sha256": checksum(ALIAS_FILE), "source_inventory_sha256": checksum(CHECKED_MANIFEST),
        "cohort_csv_sha256": hashlib.sha256(csv_blob).hexdigest(),
        "unique_source_videos": len(rows), "unique_source_dyads": len({r["group_id"] for r in rows}),
        "split_counts": {s: {"dyads": len({r["group_id"] for r in rows if r["split"] == s}),
                             "videos": sum(r["split"] == s for r in rows),
                             "annotated_rallies": sum(r["n_rallies"] for r in rows if r["split"] == s)}
                         for s in ("train", "validation", "test")},
    }
    outputs = ((HERE / "finebadminton_cohort.csv", csv_blob), (raw_root / "cohort_manifest.csv", csv_blob),
               (HERE / "finebadminton_cohort_audit.json", canonical_bytes(audit)))
    for path, output in outputs:
        if check:
            if path.read_bytes() != output:
                raise ValueError(f"Stored cohort differs: {path}")
        else:
            put_once(path, output)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--shuttle-manifest", type=Path, required=True)
    parser.add_argument("--bfmd-index", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Check the existing cohort files.")
    args = parser.parse_args()
    print(json.dumps(build(args.raw_root, args.shuttle_manifest, args.bfmd_index, args.check)["split_counts"]))
