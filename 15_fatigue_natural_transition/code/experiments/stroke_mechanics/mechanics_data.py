"""Join narrow native contact tags and completed incoming-shot annotations by source key."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "contact_zone"))
import fine_data  # noqa: E402
from build_fine_cohort import aliases as fine_aliases  # noqa: E402
from movement_end.data import ARCHIVE, MANIFEST, SHUTTLE, load_shuttle  # noqa: E402
from shuttle_contacts import DEFAULT as SHUTTLE_AREAS  # noqa: E402

KEYS = list(fine_data.KEYS)
TOPIC = fine_data.TOPIC
PROCESSED = SHUTTLE.parent
DEFAULT = TOPIC / "results/stroke_mechanics_inputs"
FINE_BASE = fine_data.DEFAULT_INPUT
FINE_MANIFEST = HERE.parent / "contact_zone" / "finebadminton_cohort.csv"
FINE_FILE = "finebadminton_mechanics.parquet"
SHUTTLE_FILE = "shuttle_mechanics.parquet"
CURRENT_COLUMNS = ("native_jump", "native_slice", "native_compact", "native_net_attack", "native_swing_available")
FLIGHT = ("high", "flat", "attack", "spin", "cross")
PAST_COLUMNS = (*("prior_flight_" + tag for tag in FLIGHT), "prior_flight_available")
BETWEEN_COLUMNS = ("between_known", "between_gap_s", "between_actor_contacts", "between_receiver_contacts",
                   "between_actor_distance_m", "between_receiver_distance_m")
NATIVE_COLUMNS = (*CURRENT_COLUMNS, *PAST_COLUMNS, *BETWEEN_COLUMNS)
AUXILIARY_COLUMNS = ("native_current_status", "native_backhand", "native_aroundhead", "native_shuttle_type")
PREDICTOR_COLUMNS = (*fine_data.PREDICTOR_COLUMNS, *NATIVE_COLUMNS)

FINE_SWING = {
    "kill": {
        "native_jump": ("jump smash",),
        "native_slice": ("slice smash",),
        "native_compact": ("stick smash",),
    },
    "drop shot": {"native_slice": ("slice drop shot", "reverse slice drop shot")},
}
FINE_TRAJECTORY = {
    "block": {"high": ("high block",)},
    "clear": {"attack": ("attacking clear",)},
    "drive": {"high": ("high drive",), "flat": ("flat drive",)},
    "net lift": {"high": ("high lift",), "flat": ("flat lift",)},
    "push shot": {"flat": ("flat lift",)},
    "net shot": {"spin": ("spinning net",)},
    "cross court net shot": {"spin": ("spinning net",)},
    "serve": {"high": ("high serve",)},
}
SHUTTLE_FLAT = ("drive", "driven_flight", "back_court_drive", "defensive_return_drive")
GRID_METERS = np.array([5.18 / 3., 6.70 / 3.])


def _tags(values):
    if not isinstance(values, list):
        return set()
    return {label for raw in values if (label := fine_data._plain(raw))}


def _tech_lines(action, tags, definitions):
    return {field: int(not tags.isdisjoint(valid)) for field, valid in definitions.get(action, {}).items()}


def _fine_technical(hit):
    source = hit.get(fine_data.FOUNDATIONAL)
    source = source if isinstance(source, dict) else {}
    action = fine_data._plain(source.get("hit type"))
    tags = _tags(source.get("subtype"))
    swing = dict.fromkeys(CURRENT_COLUMNS, 0)
    swing.update(_tech_lines(action, tags, FINE_SWING))
    swing["native_net_attack"] = int(action == "net kill")
    swing["native_swing_available"] = int(any(swing.values()))
    if swing["native_swing_available"]:
        status = "explicit_contact_tag"
    elif not action:
        status = "unknown_hitting_family"
    else:
        status = "no_admitted_contact_tag" if tags else "untagged"
    completed = dict.fromkeys(FLIGHT, 0)
    completed.update(_tech_lines(action, tags, FINE_TRAJECTORY))
    completed["cross"] = int(action == "cross court net shot")
    return {
        **swing, "native_current_status": status, "native_backhand": None,
        "native_aroundhead": None, "native_shuttle_type": None,
        "_coarse_shot": fine_data.SHOT_MAP.get(action),
    }, completed


def _binary(raw):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return int(value) if value in (0, 1) else None


def shuttle_technical(action, backhand, aroundhead):
    """Use the Shuttle fine type without treating absent posture metadata as false."""
    swing = dict.fromkeys(CURRENT_COLUMNS, 0)
    swing["native_compact"] = int(action == "wrist_smash")
    swing["native_net_attack"] = int(action == "rush")
    swing["native_swing_available"] = int(any(swing.values()))
    status = "explicit_contact_tag" if swing["native_swing_available"] else "no_admitted_contact_tag"
    completed = dict.fromkeys(FLIGHT, 0)
    completed["flat"] = int(action in SHUTTLE_FLAT)
    completed["cross"] = int(action == "cross_court_net_shot")
    return {**swing, "native_current_status": status, "native_backhand": _binary(backhand),
            "native_aroundhead": _binary(aroundhead), "native_shuttle_type": action}, completed


def _past_flight(completed=None):
    tags = completed or dict.fromkeys(FLIGHT, 0)
    return {**{"prior_flight_" + tag: tags[tag] for tag in FLIGHT},
            "prior_flight_available": int(any(tags.values()))}


def _known_clock(value):
    return type(value) in (int, float) and math.isfinite(value)


def _clip_audit(video, rallies):
    """Catalog annotated-clip separations without calling them adjacency or rest."""
    prior_bound, prior_fps = None, None
    audit = []
    for i, clip in enumerate(rallies):
        bounds = fine_data._frame_bounds(clip)
        fps = clip.get("fps")
        fps_valid = _known_clock(fps) and fps > 0
        comparable = (bounds is not None and prior_bound is not None and fps_valid and
                      abs(fps - prior_fps) <= 1e-6 and bounds[0] > prior_bound[1])
        audit.append({
            "video_id": video, "clip_ordinal": i + 1,
            "nonoverlapping_predecessor": comparable,
            "seconds_since_previous_annotated_clip": (bounds[0] - prior_bound[1]) / fps if comparable else None,
            "verified_inter_rally_rest": False,
        })
        prior_bound, prior_fps = (bounds, fps) if fps_valid else (None, None)
    return audit


def extract_fine_native(rallies, video, aliases=None):
    """Extract only the incoming completed annotation for each known chronological link."""
    rows = []
    match = f"FineBadminton:{video}"
    for i, rally in enumerate(rallies):
        bounds = fine_data._frame_bounds(rally)
        hits = rally.get("hitting")
        if not isinstance(hits, list) or not all(isinstance(hit, dict) for hit in hits):
            continue
        fps = rally.get("fps")
        rally_id = f"{match}:{bounds[0] if bounds else 'invalid'}:{i + 1}"
        prior_tags, prior_frame, prior_player = None, None, None
        for j, hit in enumerate(hits):
            frame = hit.get("start_frame")
            player = fine_data.name_key(hit.get("player"), aliases)
            current, outgoing = _fine_technical(hit)
            adjacent = (_known_clock(frame) and prior_frame is not None and frame > prior_frame
                        and bool(player) and bool(prior_player) and player != prior_player)
            rows.append({
                "match_id": match, "set_id": 0, "rally_id": rally_id, "stroke_no": j + 1,
                **current, **_past_flight(prior_tags if adjacent else None),
                **dict.fromkeys(BETWEEN_COLUMNS, 0.),
                "_annotation_seconds": frame / fps if _known_clock(frame) and _known_clock(fps) and fps > 0 else None,
                "_actor": player, "_clip_ordinal": i + 1, "_fps": fps,
                "_clip_start": bounds[0] / fps if bounds and _known_clock(fps) and fps > 0 else None,
                "_clip_end": bounds[1] / fps if bounds and _known_clock(fps) and fps > 0 else None,
            })
            prior_tags, prior_frame, prior_player = outgoing, frame if _known_clock(frame) else None, player
    return pd.DataFrame(rows, columns=[*KEYS, *NATIVE_COLUMNS, *AUXILIARY_COLUMNS, "_coarse_shot",
                                       "_annotation_seconds", "_actor", "_clip_ordinal", "_fps",
                                       "_clip_start", "_clip_end"]), _clip_audit(video, rallies)


def attach_native(frame, native):
    """Left-attach one native row per source key while preserving every original outcome/mask."""
    if frame.duplicated(KEYS).any() or native.duplicated(KEYS).any():
        raise ValueError("Duplicate contact key in native join")
    match = pd.MultiIndex.from_frame(frame[KEYS])
    table = native.set_index(KEYS)
    if not match.isin(table.index).all():
        raise ValueError("At least one contact has no native annotation row")
    aligned = table.reindex(match).loc[:, [*NATIVE_COLUMNS, *AUXILIARY_COLUMNS]]
    result = pd.concat([frame, aligned.set_axis(frame.index)], axis=1)
    result.attrs.update(frame.attrs)
    return result


def _technical_format(frame):
    dtypes = dict.fromkeys((*CURRENT_COLUMNS, *PAST_COLUMNS, "between_known"), "uint8")
    dtypes.update({field: "float64" for field in BETWEEN_COLUMNS[1:]})
    dtypes.update(native_backhand="Int8", native_aroundhead="Int8")
    return frame[[*KEYS, *NATIVE_COLUMNS, *AUXILIARY_COLUMNS, "split"]].astype(dtypes).sort_values(KEYS)


def _record(path, label=None):
    return {"path": label or str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size}


def _completed_work(part):
    clock = part._annotation_seconds.to_numpy(dtype=float)
    actor = part._actor.fillna("").astype(str).to_numpy()
    zones = pd.to_numeric(part.actor_zone).to_numpy(dtype=float, na_value=np.nan)
    people = np.unique(actor)
    if (len(people) != 2 or not all(people) or not np.isfinite(clock).all()
            or not np.all(np.diff(clock) > 0) or not (actor[1:] != actor[:-1]).all()
            or not np.isin(zones, np.arange(1, 10)).all()):
        return None
    position = np.column_stack(((zones - 1) % 3 - 1, (zones - 1) // 3 - 1)) * GRID_METERS
    count, distance = {}, {}
    for player in people:
        path = position[actor == player]
        count[player] = len(path)
        distance[player] = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    return clock[-1], dict(zip(people, people[::-1])), count, distance


def _between_work(frame):
    """Carry prior annotated movement without using a current clip's later outcome or end."""
    frame = frame.reset_index(drop=True)
    values = np.zeros((len(frame), len(BETWEEN_COLUMNS)))
    for _, game in frame.groupby(["match_id", "set_id"], sort=False):
        preceding = None
        for ordinal, rally in game.groupby("_clip_ordinal", sort=True):
            rally = rally.sort_values("stroke_no")
            first = rally.iloc[0]
            if preceding is not None:
                prior_ordinal, prior_end, prior_fps, work = preceding
                last_contact, opponent, count, distance = work
                gap = first._annotation_seconds - last_contact
                applicable = (ordinal == prior_ordinal + 1 and 0 < gap <= 30.
                              and first._clip_start > prior_end
                              and abs(first._fps - prior_fps) <= 1e-6)
                if applicable:
                    for row, actor in zip(rally.index, rally._actor):
                        if actor in opponent:
                            receiver = opponent[actor]
                            values[row] = (1., gap, count[actor], count[receiver], distance[actor], distance[receiver])
            work = _completed_work(rally)
            preceding = (ordinal, first._clip_end, first._fps, work) if work is not None else None
    frame[list(BETWEEN_COLUMNS)] = values
    return frame


def prepare_fine(raw, base_path, inventory):
    roster = pd.read_csv(inventory, dtype={"video_id": str}, keep_default_na=False)
    sources = [_record(inventory, "finebadminton_cohort.csv"), _record(base_path, "finebadminton_contacts.parquet")]
    tables, audits = [], []
    aliases = fine_aliases()
    for video in roster.itertuples(index=False):
        path = raw / "finebadminton-20K" / (video.video_id + "_updated.json")
        blob = path.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != video.sha256:
            raise ValueError(f"Source checksum mismatch: {path.name}")
        sources.append({"path": video.source_url, "sha256": digest, "bytes": len(blob)})
        if not video.exclusion_reason:
            table, clocks = extract_fine_native(json.loads(blob.decode("utf-8-sig")), video.video_id, aliases)
            tables.append(table)
            audits.extend(clocks)
    native = pd.concat(tables, ignore_index=True)
    base = pd.read_parquet(base_path, columns=[*KEYS, "time", "shot", "split", "actor_zone"])
    retained = base.merge(native, on=KEYS, how="left", validate="one_to_one")
    if retained._annotation_seconds.isna().any() or not (abs(retained._annotation_seconds - retained.time) < 1e-10).all():
        raise ValueError("Native Fine contacts must match the exact registered contact clocks")
    if not retained._coarse_shot.fillna("").eq(retained.shot.fillna("")).all():
        raise ValueError("Native Fine action must agree with the registered contact family")
    retained = _between_work(retained)
    coverage = retained.groupby("split")[list(NATIVE_COLUMNS)].agg(["size", "sum"])
    coverage.columns = [f"{feature}_{op}" for feature, op in coverage.columns]
    return _technical_format(retained), sources, audits, coverage.reset_index()


def _shuttle_source_parts(raw_root, manifest, kept):
    sources, original = [], []
    for match in manifest.itertuples(index=False):
        sets = kept.loc[kept.match_id.eq(match.match_id), "set_id"].unique()
        for game in sorted(sets):
            path = raw_root / match.dataset / "set" / match.video / f"set{game}.csv"
            data = pd.read_csv(path, usecols=["rally", "ball_round", "frame_num", "player", "type", "backhand", "aroundhead"])
            sources.append(_record(path, f"{match.dataset}/set/{match.video}/{path.name}"))
            data = data.assign(match_id=match.match_id, set_id=game, stroke_no=data.ball_round,
                               rally_id=match.match_id + ":" + str(game) + ":" +
                               data.rally.astype("Int64").astype("string"))
            original.append(data[[*KEYS, "frame_num", "player", "type", "backhand", "aroundhead"]])
    return pd.concat(original, ignore_index=True), sources


def _shuttle_clock_bounds(strokes):
    clocks = strokes.groupby(KEYS[:-1], sort=False)["_annotation_seconds"]
    # Positional endpoints preserve missingness and never backfill a current opening.
    return clocks.transform(lambda values: values.iloc[0]), clocks.transform(lambda values: values.iloc[-1])


def prepare_shuttle(raw):
    type_path = PROCESSED / "shot_type_mapping.csv"
    mapping = pd.read_csv(type_path).set_index("shot_type_raw")["shot_type_fine"]
    roster = pd.read_csv(MANIFEST)
    original = pd.read_csv(SHUTTLE, usecols=[*KEYS, "frame_num", "shot_type_raw"])
    kept = original.loc[original.match_id.isin(roster.match_id)].sort_values(KEYS)
    tags, sources = _shuttle_source_parts(raw, roster, kept)
    clock_path = ARCHIVE / "clock_audit.csv"
    area_path = SHUTTLE_AREAS / "shuttle_contact_zones.parquet"
    records = [_record(path, path.relative_to(TOPIC.parent).as_posix())
               for path in (type_path, MANIFEST, SHUTTLE, clock_path, area_path)]
    links = [*KEYS, "frame_num"]
    tags = tags.loc[pd.MultiIndex.from_frame(tags[links]).isin(pd.MultiIndex.from_frame(kept[links]))]
    joined = kept.merge(tags, on=links, validate="one_to_one", how="left")
    if not joined.type.astype("string").str.strip().eq(joined.shot_type_raw).fillna(False).all():
        raise ValueError("Native Shuttle type not aligned to frozen row and source frame")
    native_types = joined.shot_type_raw.map(mapping)
    if native_types.isna().any():
        raise ValueError("An official Shuttle type has no audited fine category")
    technique, completed = zip(*(shuttle_technical(shot, b, h) for shot, b, h in
                                zip(native_types, joined.backhand, joined.aroundhead)), strict=False)
    chronology = joined.groupby(KEYS[:-1], sort=False)
    prior_frame = chronology.frame_num.shift()
    prior_actor = chronology.player.shift()
    previous = (joined.stroke_no - chronology.stroke_no.shift()).eq(1) & (joined.frame_num > prior_frame)
    previous &= joined.player.isin(["A", "B"]) & prior_actor.isin(["A", "B"]) & joined.player.ne(prior_actor)
    prior = [_past_flight(completed[i - 1] if valid else None)
             for i, valid in enumerate(previous)]
    enriched = pd.concat([joined[KEYS], pd.DataFrame(technique), pd.DataFrame(prior)], axis=1)
    split = enriched.match_id.map(roster.set_index("match_id").split)
    clocks = pd.read_csv(clock_path).set_index("match_id")
    fps = joined.match_id.map(clocks.fps.where(clocks.clock_valid))
    enriched = enriched.assign(split=split, _fps=fps, _annotation_seconds=joined.frame_num.div(fps),
                               _actor=joined.player, _clip_ordinal=joined.rally_id.str.rsplit(":", n=1).str[-1].astype(int))
    opened, closed = _shuttle_clock_bounds(enriched)
    enriched = enriched.assign(_clip_start=opened, _clip_end=closed)
    enriched = enriched.merge(pd.read_parquet(area_path, columns=[*KEYS, "actor_zone"]), on=KEYS,
                              how="left", validate="one_to_one")
    enriched = _between_work(enriched)
    coverage = enriched.groupby("split")[list(NATIVE_COLUMNS)].agg(["size", "sum"])
    coverage.columns = [f"{feature}_{op}" for feature, op in coverage.columns]
    return _technical_format(enriched), records + sources, coverage.reset_index()


def prepare(output, *, fine_raw, shuttle_raw, fine_base=FINE_BASE, inventory=FINE_MANIFEST):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose an unused mechanics data directory: {output}")
    fine_rows, fine_sources, fine_clocks, fine_coverage = prepare_fine(Path(fine_raw), Path(fine_base), Path(inventory))
    shuttle_rows, shuttle_sources, shuttle_coverage = prepare_shuttle(Path(shuttle_raw))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".mechanics-data-", dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        for name, table in ((FINE_FILE, fine_rows), (SHUTTLE_FILE, shuttle_rows)):
            table.to_parquet(stage / name, index=False, compression="zstd")
        pd.DataFrame(fine_sources).assign(corpus="FineBadminton").to_csv(stage / "fine_source_hashes.csv", index=False)
        pd.DataFrame(shuttle_sources).assign(corpus="Shuttle").to_csv(stage / "shuttle_source_hashes.csv", index=False)
        pd.DataFrame(fine_clocks).to_csv(stage / "fine_clip_clock_audit.csv", index=False)
        fine_coverage.to_csv(stage / "fine_annotation_coverage.csv", index=False)
        shuttle_coverage.to_csv(stage / "shuttle_annotation_coverage.csv", index=False)
        provenance = {
            "fine_revision": fine_data.REVISION,
            "fine_current_allowlist": FINE_SWING,
            "fine_past_allowlist": FINE_TRAJECTORY,
            "current_net_attack": {"Fine": "net kill", "Shuttle": "rush"},
            "shuttle_flat_flight_past": SHUTTLE_FLAT,
            "shuttle_native_stance": "Optional official raw aroundhead/backhand (binary only); Fine foundational has no such fields.",
            "shuttle_equivalence": "Wrist smash is a coarse compact-stroke proxy, not an exact match to Fine stick-smash technique.",
            "availability": "1 means the author supplied at least one admitted tag, 0 means not established by the annotation.",
            "previous": "Only the preceding completed annotation of an observed distinct hitter with a positive same-rally interval.",
            "between_rally_work": ("Immediately preceding source annotation only, positive ≤30 s last-to-first "
                                   "contact gap, compatible clocks, ordered disjoint clips, and complete previous "
                                   "contact-zone path. Fine clips can omit rallies/replays; this is observed "
                                   "workload recency and not confirmed rest."),
            "predictor_columns": PREDICTOR_COLUMNS,
        }
        (stage / "mechanics_provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return {"FineBadminton": len(fine_rows), "Shuttle": len(shuttle_rows)}


def load_fine_mechanics(path=None, *, split_names=None, base_path=None):
    path = DEFAULT / FINE_FILE if path is None else Path(path)
    base = fine_data.load_finebadminton(base_path, split_names=split_names)
    filters = [("split", "in", list(split_names))] if split_names is not None else None
    native = pd.read_parquet(path, filters=filters)
    attached = attach_native(base, native)
    attached.attrs["inputs"] = [*base.attrs["inputs"], path, path.parent / "fine_source_hashes.csv",
                                path.parent / "fine_clip_clock_audit.csv", path.parent / "mechanics_provenance.json"]
    return attached


def load_shuttle_mechanics(split, path=None, *, areas_path=None):
    path = DEFAULT / SHUTTLE_FILE if path is None else Path(path)
    area = SHUTTLE_AREAS / "shuttle_contact_zones.parquet" if areas_path is None else Path(areas_path)
    base = load_shuttle((split,))
    old_inputs = base.attrs["inputs"]
    frame = base.merge(pd.read_parquet(area, columns=[*KEYS, "actor_zone"]), on=KEYS,
                       validate="one_to_one", how="left")
    if frame.actor_zone.isna().any():
        raise ValueError("No archived Shuttle impact area for a retained contact")
    frame["shot"] = frame.shot.replace({"short_service": "serve", "long_service": "serve"})
    native = pd.read_parquet(path, filters=[("split", "==", split)])
    result = attach_native(frame, native)
    result.attrs["inputs"] = [*old_inputs, area, area.parent / "source_hashes.csv", path,
                             path.parent / "shuttle_source_hashes.csv", path.parent / "mechanics_provenance.json"]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fine-raw", type=Path, required=True)
    cli.add_argument("--shuttle-raw", type=Path, required=True)
    cli.add_argument("--fine-base", type=Path, default=FINE_BASE)
    cli.add_argument("--inventory", type=Path, default=FINE_MANIFEST)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    args = cli.parse_args()
    print(json.dumps(prepare(args.output, fine_raw=args.fine_raw, shuttle_raw=args.shuttle_raw,
                             fine_base=args.fine_base, inventory=args.inventory), ensure_ascii=False))
