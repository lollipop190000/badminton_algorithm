"""Build score-blind calendar exposures from pinned Dataverse singles records."""

import argparse
from collections import defaultdict
from hashlib import md5, sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOPIC = HERE.parents[2]
ROOT = HERE.parents[3]
DEFAULT = TOPIC / "results/tournament_reserve_inputs"
SHUTTLE_MANIFEST = ROOT / "01_data_16zone/results/splits/match_split_manifest.csv"
BDB_INVENTORY = HERE.parent / "portable_end/badmintondb_inventory.json"
EDITION_MAP = HERE / "edition_map.csv"
FILES = {
    "matches": (13898740, "f591a0307c5bdc2a4fd72fb828a25bf3"),
    "players": (13898737, "8bdb76d681a6b4ee0fcce9aae42a7615"),
    "tournaments": (13898739, "f74a195a431e2211613dd5e27758d08b"),
}
NAME_ALIAS = {"neslihanyigit": 87885}
ALIASES_SOURCE = (
    "https://system.bwfbadminton.com/uploads/2017/08/09/"
    "WR%2027-04-17%20%28Week-4%29%20updated%20with%20WC%20Phase%202%20%20reserve%20list%20V10%20%208%20August%202017%20WS.pdf"
)
PREMATCH = ("a_elo", "b_elo", "a_rank", "b_rank")
EXPOSURE_COLUMNS = ("match_id", "role", "player_id", "days_before", "status", "minutes", "typical_minutes")
ARTIFACTS = ("matches.parquet", "exposure.parquet", "source_audit.json", "source_hashes.csv", "focal_eligibility.csv")
MATCH_FIELDS = (
    "match_date", "tournament_id", "type", "round", "winner_id", "loser_id", "duration", "score_format",
    "winner_rank", "loser_rank", "winner_elo", "loser_elo",
)
PLAYED = {"bwf21", "pt15", "pt11", "retirement"}
RATING_SOURCE = "https://dataverse.harvard.edu/api/access/datafile/14102447"
MALAYSIA_MASTERS_CORRECTION = (
    "ShuttleSet22:25", "Malaysia Open 2022",
    "Chico_Aura_DWI_WARDOYO_LU_Guang_Zu_PERODUA_Malaysia_Masters_2022_Semifinals",
    11772, "https://www.youtube.com/watch?v=0YHy6RpbNn0",
)
FINALS_ROUND_SOURCE = "https://badmintonasia.org/2021/01/30/hsbc-bwf-world-tour-finals-semifinals-draw/"
FINALS_HOST_BOOK = (
    "https://www.badmintonthai.or.th/upload/ckeditor/file2/files/"
    "Let_s%20make%20History%20Together%20Book-Single%20page_Lowres.pdf"
)
FINALS_GROUP_GAMES = {
    "ShuttleSet:38": ("Carolina_Marin_An_Se_Young", "Group A"),
    "ShuttleSet:39": ("Anthony_Sinisuka_Ginting_Lee_Zii_Jia", "Group A"),
    "ShuttleSet:40": ("Evgeniya_Kosetskaya_Michelle_Li", "Group A"),
    "ShuttleSet:41": ("Ng_Ka_Long_Angus_Kidambi_Srikanth", "Group B"),
    "ShuttleSet:42": ("Pusarla_V._Sindhu_Pornpawee_Chochuwong", "Group B"),
}


def name_forms(name):
    value = unicodedata.normalize("NFKD", str(name).casefold().replace("ı", "i"))
    tokens = re.findall("[a-z0-9]+", value.encode("ascii", "ignore").decode("ascii"))
    return {"".join(tokens), "".join(sorted(tokens))}


def ordered_names(first, second):
    return tuple(sorted((first, second), key=lambda value: value.strip().casefold()))


def file_record(path, *, url=None, label=None):
    path = Path(path)
    return {"path": label or path.name, "bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest(), "url": url}


def workbook(folder, name, columns):
    from openpyxl import load_workbook

    file_id, expected = FILES[name]
    path = folder / f"{name}.xlsx"
    if md5(path.read_bytes(), usedforsecurity=False).hexdigest() != expected:
        raise ValueError(f"Unexpected Dataverse MD5 for {path.name}")
    resource = file_record(path, url=f"https://dataverse.harvard.edu/api/access/datafile/{file_id}")
    resource["md5"] = expected
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        schema = next(rows)
        indices = [schema.index(column) for column in columns]
        frame = pd.DataFrame.from_records(
            (tuple(row[index] for index in indices) for row in rows), columns=columns,
        )
    finally:
        book.close()
    return frame, resource


def _source_round(text):
    value = " ".join(str(text).strip().casefold().split())
    if value.startswith(("q-", "qualif")):
        return "Q"
    if value.startswith(("group", "round robin")):
        return "RR"
    return {"quarter-final": "QF", "semi-final": "SF", "final": "F", "third place": "other",
            "quarterfinal": "QF", "semifinal": "SF", "r16": "R16"}.get(value, "other")


def add_rounds(archive):
    """Identify a final numbered main-draw round as R16 when that draw goes on to a quarterfinal."""
    rows = archive.copy()
    rows["round_group"] = rows["round"].map(_source_round)
    numbered = rows["round"].astype("string").str.extract(r"(?i)^round\s+(\d+)$", expand=False).astype(float)
    keys = [rows["tournament_id"], rows["sex"]]
    final_numbered = numbered.groupby(keys).transform("max")
    has_quarterfinal = rows["round_group"].eq("QF").groupby(keys).transform("any")
    rows.loc[numbered.notna(), "round_group"] = "R32+"
    rows.loc[numbered.eq(final_numbered) & has_quarterfinal, "round_group"] = "R16"
    return rows


def normalize_archive(matches, tournaments):
    """Remove winner/loser ordering before any derived design code sees match rows."""
    archive = pd.DataFrame({
        "source_match_row": np.arange(len(matches)), "date": pd.to_datetime(matches["match_date"]).dt.normalize(),
        "tournament_id": matches["tournament_id"], "sex": matches["type"].map({"MS": "M", "WS": "F"}),
        "round": matches["round"], "format": matches["score_format"].astype("string").str.casefold(),
        "duration": pd.to_numeric(matches["duration"], errors="coerce"),
    })
    first = matches["winner_id"].lt(matches["loser_id"])
    for label, raw_column in (("id", "id"), ("pre_elo", "elo"), ("pre_rank", "rank")):
        win = pd.to_numeric(matches["winner_" + raw_column], errors="coerce")
        lose = pd.to_numeric(matches["loser_" + raw_column], errors="coerce")
        archive["lower_" + label] = win.where(first, lose)
        archive["upper_" + label] = lose.where(first, win)
    archive = archive.loc[
        archive.sex.notna() & archive.lower_id.notna() & archive.upper_id.notna()
        & archive.tournament_id.notna() & archive.lower_id.ne(archive.upper_id)
    ].copy()
    archive = archive.merge(tournaments.rename(columns={"ranking_level": "tier", "name": "edition_name"}),
                            on="tournament_id", how="left", validate="many_to_one")
    archive["tier"] = archive["tier"].fillna("unknown")
    positive = np.isfinite(archive.duration) & archive.duration.gt(0)
    walked = archive.format.eq("walkover").fillna(False)
    archive["status"] = np.select(
        [(walked & ~positive).to_numpy(dtype=bool),
         (~walked & (positive | archive.format.isin(PLAYED))).to_numpy(dtype=bool)],
        ["walkover", "played"], default="unknown",
    )
    archive["minutes"] = archive.duration.where(positive & archive.status.eq("played"))
    archive.loc[archive.status.eq("walkover"), "minutes"] = 0.
    return add_rounds(archive.drop(columns=["format", "duration"]))


def prior_ratings(archive):
    """Day-tied ratings are historical pre-match snapshots, strictly earlier than every query."""
    parts = []
    for side in ("lower", "upper"):
        names = {f"{side}_id": "player_id", f"{side}_pre_elo": "pre_elo", f"{side}_pre_rank": "pre_rank"}
        parts.append(archive.loc[archive.date.notna(), ["date", "source_match_row", *names]].rename(columns=names)
                     .assign(side=side))
    all_rows = pd.concat(parts, ignore_index=True).sort_values("date", kind="stable")
    snapshots = all_rows.groupby(["date", "player_id"], as_index=False)[["pre_elo", "pre_rank"]].median()
    rating = pd.merge_asof(all_rows[["date", "player_id", "source_match_row", "side"]], snapshots,
                           on="date", by="player_id", allow_exact_matches=False)
    wide = rating.pivot(index="source_match_row", columns="side", values=["pre_elo", "pre_rank"])
    wide.columns = [f"{side}_asof_{value.removeprefix('pre_')}" for value, side in wide.columns]
    return archive.merge(wide, on="source_match_row", how="left", validate="one_to_one")


def player_index(players):
    lookup = defaultdict(set)
    people = players.set_index("player_id").to_dict("index")
    for identity, row in people.items():
        for key in name_forms(row["name"]):
            lookup[key].add(identity)
    for name, bwf_id in NAME_ALIAS.items():
        candidates = players.loc[pd.to_numeric(players["bwf_id"], errors="coerce").eq(bwf_id), "player_id"]
        if len(candidates) != 1:
            raise ValueError("The documented same-athlete BWF ID is ambiguous")
        lookup[name].add(candidates.iloc[0])
    return lookup, people


def lookup_player(name, index):
    candidates = set().union(*(index.get(key, set()) for key in name_forms(name)))
    return next(iter(candidates)) if len(candidates) == 1 else None


def focal_rosters(manifest=SHUTTLE_MANIFEST, bdb_inventory=BDB_INVENTORY, edition_map=EDITION_MAP):
    shuttle = pd.read_csv(manifest, usecols=[
        "match_id", "tournament", "round_standardized", "year", "player_A", "player_B", "split", "video",
    ]).rename(columns={"tournament": "source_edition", "round_standardized": "focal_round"})
    shuttle["source"] = "shuttle"
    bdb = []
    for item in json.loads(Path(bdb_inventory).read_text(encoding="utf-8")):
        name = Path(item["path"]).stem
        match = re.match(r"^((\d{4})-\d{2})-\d+(QF|SF|F|R16)-MS-", name)
        if not match:
            raise ValueError(f"Unregistered public match filename: {name}")
        prefix, year, round_name = match.groups()
        bdb.append({
            "match_id": name.split("-MS-")[0], "source_edition": prefix, "source": "badmintondb", "year": int(year),
            "player_A": "Anthony Sinisuka Ginting", "player_B": "Kento Momota", "split": "external",
            "focal_round": round_name,
        })
    source = pd.concat([shuttle, pd.DataFrame(bdb)], ignore_index=True)
    fixed = [ordered_names(a, b) for a, b in zip(source["player_A"], source["player_B"], strict=True)]
    source[["player_a", "player_b"]] = pd.DataFrame(fixed, index=source.index)
    edition = pd.read_csv(edition_map, dtype={"source_edition": str}).fillna({"exclusion_reason": ""})
    source = source.drop(columns=["player_A", "player_B"]).merge(
        edition, on=["source", "source_edition"], how="left", validate="many_to_one",
    )
    if source["match_id"].duplicated().any() or source["exclusion_reason"].isna().any():
        raise ValueError("Incomplete or ambiguous focal edition map")
    match, original, video, tournament_id, evidence = MALAYSIA_MASTERS_CORRECTION
    exceptional = source.match_id.eq(match)
    verified = source.source_edition.eq(original) & source.video.eq(video) & source.focal_round.eq("SF")
    if (exceptional & ~verified).any():
        raise ValueError("The documented Open/Masters video correction no longer matches the listed record")
    source.loc[exceptional, "tournament_id"] = tournament_id
    source["edition_override_source"] = np.where(exceptional, evidence, "")
    source["expected_focal_date"] = pd.NaT
    source["expected_archive_round"] = ""
    source["round_override_source"] = ""
    for match_id, (athletes, group) in FINALS_GROUP_GAMES.items():
        target = source.match_id.eq(match_id)
        expected_video = athletes + "_HSBC_BWF_WORLD_TOUR_FINALS_2020_QuarterFinals"
        verified = source.tournament_id.eq(10618) & source.video.eq(expected_video) & source.focal_round.eq("QF")
        if (target & ~verified).any():
            raise ValueError(f"The documented World Tour Finals group fixture no longer matches {match_id}")
        source.loc[target, "focal_round"] = "RR"
        source.loc[target, "expected_focal_date"] = pd.Timestamp("2021-01-29")
        source.loc[target, "expected_archive_round"] = group
        source.loc[target, "round_override_source"] = FINALS_ROUND_SOURCE
    return source


def symmetric_match(edition, id_a, id_b, sex, year, expected_round,
                    *, expected_group="", expected_date=pd.NaT):
    lower, upper = sorted((id_a, id_b))
    members = edition.loc[edition["lower_id"].eq(lower) & edition["upper_id"].eq(upper)
                          & edition["sex"].eq(sex) & edition["date"].dt.year.eq(year)]
    selected = members.loc[members["round_group"].eq(expected_round)]
    if len(selected) != 1:
        if members.empty:
            return None, "no_exact_edition_playing_pair"
        if selected.empty:
            return None, "round_not_verified"
        return None, "multiple_same_edition_pair_round"
    record = selected.iloc[0]
    if ((expected_group and record["round"] != expected_group)
        or (pd.notna(expected_date) and record["date"] != expected_date)):
        return None, "documented_group_date_not_verified"
    return record, ""


def _shrink(values, parent):
    return (len(values) * values.median() + 25. * parent) / (len(values) + 25.) if len(values) else parent


def _gap_bins(low, high):
    gap = np.abs(low - high)
    return np.select(
        [gap.lt(75), gap.lt(150), gap.ge(150)], ["under_75", "75_to_149", "at_least_150"], default="unknown",
    )


class DurationReference:
    """Strictly historical partial-pooled median and dated personal adjustment."""

    def __init__(self, archive):
        valid = archive["date"].notna() & archive["status"].eq("played") & archive["minutes"].gt(0)
        cols = ["date", "sex", "tier", "round_group", "elo_gap", "minutes", "lower_id", "upper_id"]
        history = archive.loc[valid, cols]
        self.by_sex = {sex: part.sort_values("date", kind="stable") for sex, part in history.groupby("sex")}
        personal = pd.concat([
            history[["date", "sex", "minutes", f"{side}_id"]].rename(columns={f"{side}_id": "player_id"})
            for side in ("lower", "upper")
        ], ignore_index=True)
        self.by_player = {key: part.sort_values("date", kind="stable") for key, part in personal.groupby("player_id")}
        self.cache = {}

    @staticmethod
    def _window(rows, target):
        if rows is None:
            return None
        dates = rows["date"]
        first = dates.searchsorted(target - pd.Timedelta(days=730), side="left")
        last = dates.searchsorted(target, side="left")
        return rows.iloc[first:last]

    def expected(self, row, player_id):
        key = (row.date, row.sex, row.tier, row.round_group, row.elo_gap)
        if key not in self.cache:
            prior = self._window(self.by_sex[row.sex], row.date)
            parent = _shrink(prior["minutes"], 45.)
            estimate = parent
            for column in ("tier", "round_group", "elo_gap"):
                prior = prior.loc[prior[column].eq(getattr(row, column))]
                estimate = _shrink(prior["minutes"], estimate)
            self.cache[key] = estimate, parent
        estimate, parent = self.cache[key]
        personal = self._window(self.by_player.get(player_id), row.date)
        if personal is not None and len(personal):
            minutes = personal.loc[personal.sex.eq(row.sex), "minutes"]
            if len(minutes):
                estimate *= np.exp(len(minutes) / (len(minutes) + 25.) * np.log(minutes.median() / parent))
        return float(np.clip(estimate, 10., 120.))


def prior_episode(edition, roster, calendar, duration_reference):
    elapsed = (calendar.date - edition["date"]).dt.days
    history = edition.loc[
        edition["sex"].eq(calendar.sex) & (edition["lower_id"].isin(roster) | edition["upper_id"].isin(roster))
    ]
    if history["date"].isna().any():
        return [], "prior_date_unverified"
    history = history.loc[elapsed.loc[history.index].between(1, 7)]
    keys = ["date", "lower_id", "upper_id", "round"]
    if history.duplicated(keys).any():
        return [], "duplicate_prior_match"
    if history["status"].eq("unknown").any():
        return [], "prior_play_status_unverified"
    result = []
    for role, player_id in zip(("a", "b"), roster, strict=True):
        played = history.loc[history.lower_id.eq(player_id) | history.upper_id.eq(player_id)]
        for row in played.itertuples(index=False):
            if row.status == "walkover":
                typical, minutes = 0., 0.
            else:
                typical, minutes = duration_reference.expected(row, player_id), row.minutes
            result.append({
                "role": role, "player_id": player_id, "days_before": int((calendar.date - row.date).days),
                "status": row.status, "minutes": minutes, "typical_minutes": typical,
                "prior_date": row.date, "archive_row": int(row.source_match_row),
            })
    return result, ""


def assemble(focals, archive, players):
    lookup, people = player_index(players)
    archive = prior_ratings(archive)
    archive["elo_gap"] = _gap_bins(archive.lower_asof_elo, archive.upper_asof_elo)
    archive_groups = dict(tuple(archive.groupby("tournament_id", sort=False)))
    duration_reference = DurationReference(archive)
    results, exposures = [], []
    for focal in focals.itertuples(index=False):
        roster = tuple(lookup_player(name, lookup) for name in (focal.player_a, focal.player_b))
        reason = focal.exclusion_reason
        calendar = None
        row = {
            "match_id": focal.match_id, "source": focal.source, "split": focal.split,
            "player_a": focal.player_a, "player_b": focal.player_b,
            "player_a_id": roster[0], "player_b_id": roster[1],
            "tournament_id": focal.tournament_id, "source_edition": focal.source_edition,
            "edition_override_source": focal.edition_override_source,
            "round_override_source": focal.round_override_source, "archive_round": None,
            "round_group": focal.focal_round, "tier": None, "sex": None,
            "focal_date": pd.NaT, "edition_name": None, "calendar_verified": False,
            **dict.fromkeys(PREMATCH, np.nan),
        }
        if not reason:
            if None in roster or len(set(roster)) != 2:
                reason = "unverified_player_identity"
            elif people[roster[0]]["gender"] != people[roster[1]]["gender"]:
                reason = "non_singles_roster"
            else:
                edition = archive_groups.get(focal.tournament_id)
                if edition is None:
                    reason = "edition_missing"
                else:
                    calendar, reason = symmetric_match(
                        edition, *roster, people[roster[0]]["gender"], focal.year, focal.focal_round,
                        expected_group=focal.expected_archive_round, expected_date=focal.expected_focal_date,
                    )
        if calendar is not None:
            row.update(
                sex=calendar.sex, focal_date=calendar.date, edition_name=calendar.edition_name,
                tier=calendar.tier, round_group=calendar.round_group, archive_round=calendar["round"],
            )
            if not (pd.notna(calendar.start_date) and pd.notna(calendar.end_date)
                    and calendar.start_date.normalize() <= calendar.date <= calendar.end_date.normalize()):
                reason = "focal_day_outside_edition"
            else:
                previous, reason = prior_episode(edition, roster, calendar, duration_reference)
                if not reason:
                    for role, identity in zip(("a", "b"), roster, strict=True):
                        side = "lower" if identity == calendar.lower_id else "upper"
                        row[f"{role}_elo"] = calendar[f"{side}_asof_elo"]
                        row[f"{role}_rank"] = calendar[f"{side}_asof_rank"]
                    row["calendar_verified"] = True
                    exposures.extend({"match_id": focal.match_id, **prior} for prior in previous)
        row["exclusion_reason"] = reason
        results.append(row)
    matches = pd.DataFrame(results)
    exposure = pd.DataFrame(exposures, columns=[*EXPOSURE_COLUMNS, "prior_date", "archive_row"])
    return matches, exposure


def audit_sources(matches, exposure, archive):
    covered = matches.loc[matches.calendar_verified]
    played = exposure.loc[exposure.status.eq("played")]
    observed = played.loc[played.minutes.gt(0)]
    missing = played.loc[played.minutes.isna()]
    known_matches = set(observed.match_id)
    output = []
    for (source, split), part in matches.groupby(["source", "split"], sort=True):
        fit = part.loc[part.calendar_verified]
        keys = set(fit.match_id)
        prior = exposure.loc[exposure.match_id.isin(keys)]
        by_role = prior.groupby(["match_id", "role"]).size()
        output.append({
            "source": source, "split": split, "listed_matches": len(part), "calendar_verified": len(fit),
            "editions": fit["tournament_id"].nunique(), "excluded": part.loc[~part.calendar_verified, "exclusion_reason"]
            .value_counts().to_dict(),
            "matches_with_observed_positive_minutes": len(keys & known_matches),
            "matches_with_both_roles_observed_entries": int(by_role.groupby("match_id").size().eq(2).sum()),
            "prior_episodes": len(prior), "missing_played_minutes": int(prior.minutes.isna().sum()),
            "walkovers": int(prior.status.eq("walkover").sum()),
            "role_a_elo_available": int(fit.a_elo.notna().sum()), "role_b_elo_available": int(fit.b_elo.notna().sum()),
        })
    return {
        "archive_doi": "https://doi.org/10.7910/DVN/RSAYV5",
        "archive_rows": len(archive), "dated_archive_rows": int(archive.date.notna().sum()),
        "historical_positive_duration_rows": int((archive.status.eq("played") & archive.minutes.gt(0)).sum()),
        "focal_matches_verified": len(covered), "prior_role_records": len(exposure),
        "played_duration_missing_to_be_neutralized": len(missing),
        "opening_rating_policy": "latest strict prior date of published pre-match values, median within the date",
        "opening_rating_source": RATING_SOURCE, "historical_name_alias_source": ALIASES_SOURCE,
        "world_tour_finals_round_correction_sources": [FINALS_ROUND_SOURCE, FINALS_HOST_BOOK],
        "future_or_same_day_history_rows_exported": 0, "focal_duration_exported": False,
        "source_matches": output,
    }


def validate_tables(matches, exposure):
    if matches.match_id.duplicated().any():
        raise ValueError("Duplicated focal calendar keys")
    keys = matches.set_index("match_id")
    if not exposure.match_id.isin(keys.index[keys.calendar_verified]).all():
        raise ValueError("Prior episode joined to a nonverified focal match")
    if not exposure.role.isin(("a", "b")).all() or not exposure.days_before.between(1, 7).all():
        raise ValueError("Prior history must identify a role and precede the focal date by 1–7 days")
    if not exposure.status.isin(("played", "walkover")).all():
        raise ValueError("An unknown prior playing status entered the exposure table")
    pair = keys.loc[exposure.match_id, ["player_a_id", "player_b_id", "focal_date"]]
    ids = np.where(exposure.role.eq("a"), pair.player_a_id, pair.player_b_id)
    if not np.array_equal(exposure.player_id.to_numpy(), ids):
        raise ValueError("Prior athlete identity differs from the fixed focal player")
    if not np.array_equal((pair.focal_date.to_numpy() - exposure.prior_date.to_numpy()).astype("timedelta64[D]")
                          .astype(int), exposure.days_before.to_numpy()):
        raise ValueError("Prior date and elapsed days disagree")
    if not exposure.loc[exposure.status.eq("walkover"), ["minutes", "typical_minutes"]].eq(0.).all(axis=None):
        raise ValueError("A walkover should contribute zero to both arms")


def prepare(folder, output=DEFAULT):
    folder, output = Path(folder), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose an unused tournament input directory: {output}")
    raw, matches_source = workbook(folder, "matches", MATCH_FIELDS)
    people, people_source = workbook(folder, "players", ("player_id", "name", "gender", "bwf_id"))
    tournaments, tournament_source = workbook(
        folder, "tournaments", ("tournament_id", "name", "start_date", "end_date", "ranking_level"),
    )
    archive = normalize_archive(raw, tournaments)
    matches, exposure = assemble(focal_rosters(), archive, people)
    validate_tables(matches, exposure)
    sources = [
        matches_source, people_source, tournament_source,
        *[file_record(path, label=path.relative_to(ROOT).as_posix())
          for path in (SHUTTLE_MANIFEST, BDB_INVENTORY, EDITION_MAP)],
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tournament-reserve-", dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        matches.to_parquet(stage / "matches.parquet", index=False, compression="zstd")
        exposure.to_parquet(stage / "exposure.parquet", index=False, compression="zstd")
        pd.DataFrame(sources).to_csv(stage / "source_hashes.csv", index=False)
        matches[["match_id", "source", "split", "source_edition", "tournament_id", "calendar_verified",
                 "focal_date", "round_group", "archive_round", "exclusion_reason",
                 "edition_override_source", "round_override_source"]].to_csv(
                     stage / "focal_eligibility.csv", index=False)
        (stage / "source_audit.json").write_text(
            json.dumps(audit_sources(matches, exposure, archive), indent=2) + "\n", encoding="utf-8",
        )
        stage.rename(output)
    return matches, exposure


def load_tournament_inputs(path=None, *, sources=None):
    path = DEFAULT if path is None else Path(path)
    inputs = [path / name for name in ARTIFACTS]
    matches, exposure = (pd.read_parquet(path / filename) for filename in ARTIFACTS[:2])
    validate_tables(matches, exposure)
    if sources is not None:
        if isinstance(sources, str):
            sources = (sources,)
        matches = matches.loc[matches.source.isin(sources)].copy()
        exposure = exposure.loc[exposure.match_id.isin(matches.match_id)].copy()
    matches.attrs["inputs"] = inputs
    exposure.attrs["inputs"] = inputs
    return matches, exposure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    matches, exposure = prepare(args.raw_dir, args.output)
    print(f"Verified {matches.calendar_verified.sum()} of {len(matches)} focal calendars and "
          f"{len(exposure)} prior athlete-record exposures.")


if __name__ == "__main__":
    main()
