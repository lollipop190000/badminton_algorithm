"""Read the pinned FineBadminton author labels into contact and outcome columns."""

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from build_fine_cohort import ALIAS_FILE, name_key as canonical_name

TOPIC = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = TOPIC / "results/contact_zone_inputs/finebadminton_contacts.parquet"
DATASET = "iLearn-Lab/Finebadminton-20K"
REVISION = "72cae601e08c83ee8ec7e19f8fd7850e9158af7d"
SOURCE = f"https://huggingface.co/datasets/{DATASET}"
KEYS = ("match_id", "set_id", "rally_id", "stroke_no")
PREDICTOR_COLUMNS = (*KEYS, "time", "actor_a", "shot", "actor_zone")
CONTACT_COLUMNS = (*PREDICTOR_COLUMNS, "group_id", "split", "event", "eligible", "rally_label_verified")
SPLITS = ("train", "validation", "test")
FOUNDATIONAL = "Foundational Actions Level"
ZONE_CODES = {
    "left front court": 1, "mid front court": 2, "right front court": 3,
    "left mid court": 4, "mid court": 5, "right mid court": 6,
    "left back court": 7, "mid back court": 8, "right back court": 9,
}
SHOT_MAP = {
    "serve": "serve", "short serve": "serve", "long serve": "serve", "flick serve": "serve",
    "clear": "high_clear", "high clear": "high_clear",
    "lift": "under_clear", "lob": "under_clear", "net lift": "under_clear",
    "smash": "smash", "kill": "smash", "drive": "drive",
    "drop": "drop", "drop shot": "drop", "net": "hairpin", "net shot": "hairpin",
    "net play": "hairpin", "cross court net shot": "hairpin",
    "push": "push", "push shot": "push", "flat push": "push", "net kill": "push",
    "block": "defensive_shot", "defense": "defensive_shot", "defensive shot": "defensive_shot",
}


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    player_a: str
    player_b: str
    group_id: str
    split: str
    aliases: dict = field(default_factory=dict)

    @property
    def match_id(self):
        return f"FineBadminton:{self.video_id}"

    @property
    def players(self):
        return (name_key(self.player_a, self.aliases), name_key(self.player_b, self.aliases))


def _plain(value):
    return " ".join(re.sub(r"[-_]+", " ", value.strip().casefold()).split()) if isinstance(value, str) else ""


def name_key(value, aliases=None):
    if not isinstance(value, str) or not value.strip():
        return ""
    try:
        key = canonical_name(value)
    except ValueError:
        return ""
    return aliases.get(key, key) if aliases else key


def zone_code(value):
    text = _plain(value)
    text = re.sub(r"\b(front|mid|back)court\b", r"\1 court", text)
    text = text.replace("middle ", "mid ").replace("center ", "mid ")
    if text == "mid mid court":
        text = "mid court"
    return ZONE_CODES.get(text)


def _integer(value):
    return type(value) is int and value >= 0


def _frame_bounds(rally):
    start, end = rally.get("start_frame"), rally.get("end_frame")
    return (start, end) if _integer(start) and _integer(end) and start <= end else None


def _overlapping(rallies):
    """Discard all clips in a same-video overlap, including exact duplicates."""
    ranges = [(bounds, i) for i, rally in enumerate(rallies) if (bounds := _frame_bounds(rally)) is not None]
    overlapping = set()
    furthest_end = -1
    latest = -1
    for (start, end), i in sorted(ranges):
        if start <= furthest_end:
            overlapping.update((latest, i))
        if end > furthest_end:
            furthest_end, latest = end, i
    return overlapping


def _point_mark(hits):
    if not isinstance(hits, list) or not all(isinstance(hit, dict) for hit in hits):
        return None, "invalid_hit_list"
    marks = [(i, hit.get("get_point")) for i, hit in enumerate(hits) if hit.get("get_point")]
    if not marks:
        return None, "missing_point_mark"
    if len(marks) != 1 or marks[0][0] != len(hits) - 1:
        return None, "misplaced_point_mark"
    labels = marks[0][1]
    if not isinstance(labels, list) or len(labels) != 1:
        return None, "ambiguous_point_mark"
    marker = _plain(labels[0])
    if marker in ("score the point", "lose the point"):
        return marker, "explicit_hitter_relative_mark"
    return None, "unmatched_point_mark"


def _rally_contacts(rally, info, rally_id):
    mark, point_status = _point_mark(rally.get("hitting"))
    players = info.players
    bounds = _frame_bounds(rally)
    if bounds is None:
        return [], "invalid_clip_bounds", point_status
    if rally.get("video") != f"{info.video_id}.mp4":
        return [], "video_id_mismatch", point_status
    fps = rally.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or not 0 < fps <= 120:
        return [], "invalid_fps", point_status
    hits = rally.get("hitting")
    if not isinstance(hits, list) or not hits or not all(isinstance(hit, dict) for hit in hits):
        return [], "invalid_hit_list", point_status
    first, last = bounds
    clocks = [hit.get("start_frame") for hit in hits]
    if not all(_integer(t) and first <= t <= last for t in clocks):
        return [], "contact_outside_clip", point_status
    if any(later <= earlier for earlier, later in zip(clocks, clocks[1:])):
        return [], "nonincreasing_contact_clock", point_status
    roster = rally.get("playerList")
    if not isinstance(roster, list) or len(roster) != 2 or not all(isinstance(p, dict) for p in roster):
        return [], "missing_or_invalid_roster", point_status
    roster_names = [name_key(p.get("name"), info.aliases) for p in roster]
    if set(roster_names) != set(players):
        return [], "rally_roster_mismatch", point_status
    identities = [name_key(hit.get("player"), info.aliases) for hit in hits]
    if any(identity not in players for identity in identities):
        return [], "unmatched_contact_identity", point_status
    hitters = [hit.get(FOUNDATIONAL) if isinstance(hit.get(FOUNDATIONAL), dict) else {} for hit in hits]
    sides = {}
    for identity, annotation in zip(identities, hitters):
        side = _plain(annotation.get("hitter"))
        if side in ("top", "bottom"):
            if side in sides and sides[side] != identity:
                return [], "conflicting_hitter_side", point_status
            sides[side] = identity
    if len(sides) > 1 and len(set(sides.values())) == 1:
        return [], "conflicting_hitter_side", point_status
    actions = [SHOT_MAP.get(_plain(annotation.get("hit type"))) for annotation in hitters]
    servers = [name for name, p in zip(roster_names, roster) if _plain(p.get("role")) == "server"]
    if len(servers) == 1 and actions[0] == "serve" and servers[0] != identities[0]:
        return [], "server_identity_mismatch", point_status
    winner = identities[-1] if mark == "score the point" else None
    if mark == "lose the point":
        winner = players[int(identities[-1] == players[0])]
    rows = []
    for i, (clock, actor, action, annotation) in enumerate(zip(clocks, identities, actions, hitters)):
        final = i == len(clocks) - 1
        event = (int(actor == winner) if winner is not None else None) if final else 2
        zone = zone_code(annotation.get("ball area"))
        rows.append({
            "match_id": info.match_id, "set_id": 0, "rally_id": rally_id, "stroke_no": i + 1,
            "time": clock / fps, "actor_a": actor == players[0], "shot": action, "actor_zone": zone,
            "group_id": info.group_id, "split": info.split, "event": event,
            "eligible": action is not None and zone is not None and event is not None,
            "rally_label_verified": winner is not None,
        })
    return rows, "retained", point_status


def extract_contacts(rallies, info):
    if not isinstance(rallies, list) or not all(isinstance(rally, dict) for rally in rallies):
        raise ValueError(f"Expected a list of rally records in video {info.video_id}")
    if not all(info.players) or len(set(info.players)) != 2:
        raise ValueError(f"Video {info.video_id} does not identify two distinct players")
    excluded = _overlapping(rallies)
    rows, audit = [], []
    for i, rally in enumerate(rallies):
        bounds = _frame_bounds(rally)
        rally_id = f"{info.match_id}:{bounds[0] if bounds else 'invalid'}:{i + 1}"
        if i in excluded:
            _, point_status = _point_mark(rally.get("hitting"))
            contacts, status = [], "overlapping_same_video_rallies"
        else:
            contacts, status, point_status = _rally_contacts(rally, info, rally_id)
        rows.extend(contacts)
        audit.append({
            "video_id": info.video_id, "group_id": info.group_id, "split": info.split,
            "rally_id": rally_id, "source_start_frame": bounds[0] if bounds else None,
            "source_end_frame": bounds[1] if bounds else None, "status": status, "point_mark_status": point_status,
            "contacts": len(contacts), "mapped_action": sum(row["shot"] is not None for row in contacts),
            "mapped_actor_zone": sum(row["actor_zone"] is not None for row in contacts),
        })
    contacts = pd.DataFrame(rows, columns=CONTACT_COLUMNS).astype({"event": "Int8", "actor_zone": "Int8"})
    return contacts, audit


def _read_manifest(path, aliases):
    metadata = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"video_id", "player_a", "player_b", "group_id", "split", "exclusion_reason", "source_url", "sha256"}
    if missing := required - set(metadata.columns):
        raise ValueError(f"Missing cohort metadata columns: {sorted(missing)}")
    if not metadata.video_id.str.fullmatch(r"\d{4}").all() or metadata.video_id.duplicated().any():
        raise ValueError("A four-digit unique video ID is required for each primary label file")
    included = metadata.loc[metadata.exclusion_reason.eq("")]
    if not included.split.isin(SPLITS).all() or not included.group_id.astype(bool).all():
        raise ValueError("Every included video needs an explicit split and a stable dyad group")
    if not included.loc[included.video_id.eq("0047"), "split"].eq("train").all():
        raise ValueError("Schema-inspection video 0047 is development training only")
    pair_by_group, group_by_pair = {}, {}
    split_by_group = {}
    for video in included.itertuples(index=False):
        pair = tuple(sorted((name_key(video.player_a, aliases), name_key(video.player_b, aliases))))
        if pair_by_group.setdefault(video.group_id, pair) != pair or group_by_pair.setdefault(pair, video.group_id) != video.group_id:
            raise ValueError("Roster identity and dyad ID are inconsistent")
        if split_by_group.setdefault(video.group_id, video.split) != video.split:
            raise ValueError("A dyad crosses the registered splits")
    return metadata


def prepare(raw, manifest, output, alias_path=None):
    """Convert only the registered primary label files and verify their exact hashes."""
    raw, manifest, output = Path(raw), Path(manifest), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose an unused derived-data directory: {output}")
    alias_path = Path(alias_path) if alias_path else ALIAS_FILE
    aliases = {}
    for row in json.loads(alias_path.read_text(encoding="utf-8"))["aliases"]:
        canonical = canonical_name(row["canonical"])
        for variant in (row["canonical"], *row["variants"]):
            key = canonical_name(variant)
            if aliases.setdefault(key, canonical) != canonical:
                raise ValueError(f"Conflicting player alias: {variant}")
    metadata = _read_manifest(manifest, aliases)
    parts, rally_audit, video_audit = [], [], []
    duplicate_hashes = set(metadata.loc[metadata.sha256.duplicated(keep=False), "sha256"])
    for video in metadata.itertuples(index=False):
        name = video.video_id + "_updated.json"
        path = raw / "finebadminton-20K" / name
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != video.sha256:
            raise ValueError(f"Source annotation hash differs from the pinned inventory: {path}")
        expected_url = f"{SOURCE}/resolve/{REVISION}/finebadminton-20K/{name}"
        if video.source_url and video.source_url != expected_url:
            # Known Hugging Face route variants still identify precisely the same pinned bytes.
            if video.source_url.replace("/raw/", "/resolve/").replace("/blob/", "/resolve/") != expected_url:
                raise ValueError(f"Unexpected source URL in the cohort inventory: {video.source_url}")
        status = video.exclusion_reason or ("duplicate_primary_file_hash" if sha in duplicate_hashes else "retained")
        video_audit.append({
            "video_id": video.video_id, "group_id": video.group_id, "split": video.split,
            "status": status, "source_url": expected_url, "bytes": len(data), "sha256": sha,
        })
        if status == "retained":
            info = VideoInfo(video.video_id, video.player_a, video.player_b, video.group_id, video.split, aliases)
            contacts, audit = extract_contacts(json.loads(data.decode("utf-8-sig")), info)
            parts.append(contacts)
            rally_audit.extend(audit)
    if not parts:
        raise ValueError("No registered videos remain")
    result = pd.concat(parts, ignore_index=True).sort_values(list(KEYS)).reset_index(drop=True)
    if result.empty or result.duplicated(list(KEYS)).any():
        raise ValueError("The prepared contact keys must uniquely identify observation rows")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".finebadminton-prepare-", dir=output.parent) as directory:
        staged = Path(directory) / "derived"
        staged.mkdir()
        result.to_parquet(staged / DEFAULT_INPUT.name, index=False, compression="zstd")
        metadata.to_csv(staged / "cohort_manifest.csv", index=False)
        pd.DataFrame(video_audit).to_csv(staged / "source_hashes.csv", index=False)
        pd.DataFrame(rally_audit).to_csv(staged / "rally_audit.csv", index=False)
        provenance = {
            "dataset": DATASET, "revision": REVISION, "license": "Apache-2.0 (attributed author annotation release)",
            "scoreboard": "No explicit between-rally scoreboard in the published rally JSON.",
            "match_id": "Primary source video; pairwise uncertainty uses the registered dyad group_id.",
            "set_id": "0 denotes unavailable game/set identity.",
            "timestamp": "Author stroke start_frame divided by author clip fps.",
            "zone": "Author ball area, current hitter contact origin; no receiver current positioning.",
            "zone_codes": ZONE_CODES, "shot_map": SHOT_MAP,
            "winner": "Single final get_point 'score the point' or 'lose the point', relative to that contact's named player.",
            "predictor_columns": list(PREDICTOR_COLUMNS),
            "cohort_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "alias_manifest_sha256": hashlib.sha256(alias_path.read_bytes()).hexdigest(),
        }
        (staged / "source_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")
        staged.rename(output)
    return result


def load_finebadminton(path=None, *, split_names=None):
    path = DEFAULT_INPUT if path is None else Path(path)
    if split_names is not None and (not split_names or set(split_names) - set(SPLITS)):
        raise ValueError("Specify train, validation or test splits")
    filters = [("split", "in", list(split_names))] if split_names is not None else None
    frame = pd.read_parquet(path, filters=filters)
    if set(frame.columns) != set(CONTACT_COLUMNS) or frame.duplicated(list(KEYS)).any():
        raise ValueError("The FineBadminton contact table has an unexpected schema or duplicate keys")
    frame.attrs["inputs"] = [path, *[path.parent / name for name in
                             ("cohort_manifest.csv", "source_hashes.csv", "rally_audit.csv", "source_provenance.json")]]
    return frame


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, required=True, help="Contains the primary finebadminton-20K subdirectory")
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--aliases", type=Path)
    cli.add_argument("--output", type=Path, default=DEFAULT_INPUT.parent)
    args = cli.parse_args()
    frame = prepare(args.raw, args.manifest, args.output, args.aliases)
    print(frame.groupby("split").agg(videos=("match_id", "nunique"), dyads=("group_id", "nunique"),
                                    contacts=("stroke_no", "size")).to_string())


if __name__ == "__main__":
    main()
