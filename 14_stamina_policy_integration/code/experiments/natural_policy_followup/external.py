"""Transfer a fixed, common-feature movement comparison to BFMD singles."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from followup import ARCHIVE, DATA, KEYS, MERGED, OUT, SEED, digest, input_name, match_interval

SOURCE = DATA / "raw/BFMD/annotations"
BFMD = DATA / "outputs/bfmd_zago"
# Same taxonomy adapter as subject 08. Press and other strokes remain unmapped.
SHOT_TYPES = {
    "clear": "high_clear", "lift": "under_clear", "net_shot": "hairpin",
    "block": "defensive_shot", "drop": "drop", "drive": "drive", "smash": "smash",
    "push": "push", "net_kill": "push", "serve": "short_service", "flick_serve": "long_service",
}
BASE = ["log_stroke", "log_dt", "actor_wide", "actor_depth", "receiver_wide", "receiver_depth"]
IMMEDIATE = ["log_dist_actor", "log_dist_receiver", "log_speed_actor", "log_speed_receiver"]
EARLIER = ["log_prior_actor", "log_prior_receiver"]
CATS = ["shot", "prev_shot"]


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def score_winner(previous, current, recorded):
    if previous is None or current is None:
        return None
    difference = tuple(new - old for new, old in zip(current, previous))
    winner = {(1, 0): "player1", (0, 1): "player2"}.get(difference)
    return winner if recorded is None or recorded == winner else None


def net_status(contact, rally_end, fps, hitter, winner, markers):
    after = [marker for at, marker in sorted(markers)
             if contact < at <= min(rally_end, contact + 2 * fps)]
    if not after:
        return np.nan
    if after[0] == "bounce":
        return 0
    return 1 if hitter != winner else np.nan


def incoming_and_prior(times, positions):
    dt = np.r_[np.nan, np.diff(times)]
    pairs = positions.reshape(len(times), 2, 2)
    distance = np.vstack([np.zeros(2), np.linalg.norm(np.diff(pairs, axis=0), axis=2)])
    valid = np.isfinite(distance).all(axis=1) & (dt >= 1 / 30 - 1e-9) & (dt <= 10)
    safe = np.where(valid[:, None], distance, 0.)
    cumulative = np.cumsum(safe, axis=0)
    left = times[:-1] - 5.
    previous = np.column_stack([np.interp(left, times, cumulative[:, i], left=0.) for i in range(2)])
    prior = np.vstack([np.zeros(2), cumulative[:-1] - previous])
    # For an interpolated window edge, the interval that straddles the edge is required.
    latest_invalid = np.maximum.accumulate(np.where(valid, -np.inf, times))
    valid[1:] &= (latest_invalid[:-1] <= left) | (latest_invalid[:-1] == times[0])
    return distance, dt, prior, valid


def movement_features(group):
    times = group.time.to_numpy(float)
    if (np.diff(times) <= 0).any():
        raise ValueError("Contact times must increase within each rally")
    coords = group[["a_x", "a_y", "b_x", "b_y"]].to_numpy(float)
    dist, dt, prior, valid = incoming_and_prior(times, coords)
    a_hits = group.actor_a.to_numpy(bool)
    features = dict(log_stroke=np.log(np.arange(1, len(group) + 1)), log_dt=np.log1p(dt))
    features["prev_shot"] = group.shot.shift()
    for role, order in [("actor", a_hits), ("receiver", ~a_hits)]:
        index = np.where(order, 0, 1)
        row_numbers = np.arange(len(group))
        d = dist[row_numbers, index]
        features[role + "_wide"] = np.abs(np.where(order, coords[:, 0], coords[:, 2]))
        features[role + "_depth"] = np.abs(np.where(order, coords[:, 1], coords[:, 3]) - 6.7)
        features["log_dist_" + role] = np.log1p(d)
        features["log_speed_" + role] = np.log1p(d / np.maximum(dt, .20))
        features["log_prior_" + role] = np.log1p(prior[row_numbers, index])
    rows = group.assign(**features)
    return rows.loc[valid & (np.arange(len(group)) >= 3) & rows.shot.notna() & rows.prev_shot.notna()]


def development():
    columns = KEYS + ["hitter", "frame_num", "shot_type_standardized", "player_x",
                      "player_y", "opponent_x", "opponent_y", "lose_reason_category"]
    raw = pd.read_csv(MERGED, usecols=columns).sort_values(KEYS)
    labels = pd.read_parquet(ARCHIVE / "predictions.parquet")
    labels = labels.loc[labels.model.eq("F0"), KEYS + ["event", "split"]]
    clocks = pd.read_csv(ARCHIVE / "clock_audit.csv")
    raw = raw.merge(clocks[["match_id", "fps"]], on="match_id", validate="many_to_one")
    raw = raw.rename(columns={"player_x":"a_x", "player_y":"a_y", "opponent_x":"b_x",
                              "opponent_y":"b_y", "shot_type_standardized":"shot"})
    raw = raw.assign(actor_a=raw.hitter.eq("A"), time=raw.frame_num / raw.fps)
    rows = pd.concat([movement_features(group) for _, group in raw.groupby(KEYS[:-1], sort=False)
                      if len(group) >= 4 and group.time.diff().iloc[1:].gt(0).all()], ignore_index=True)
    rows = rows.merge(labels, on=KEYS, validate="one_to_one")
    rows["net"] = (rows.event.eq(0) & rows.lose_reason_category.eq("net_error")).astype(float)
    return rows


def external(integrity, fps, paths):
    match_index = pd.read_csv(DATA / "raw/BFMD/match_index.csv")
    matches = match_index.loc[match_index.match_name.ne("TOTAL"), "match_name"]
    if not matches.is_unique or set(matches) != set(fps.index):
        raise ValueError("BFMD match and FPS files do not describe the same matches")
    blocks = []
    audit = []
    for name in matches:
        name = str(name)
        raw_files = [SOURCE / folder / (name + ".json") for folder in
                     ("metadata", "hit_inferred", "shot_type")]
        track_file = BFMD / "trajectories" / (name + ".parquet")
        paths.extend([*raw_files, track_file])
        meta, raw_hits, shot = map(json_read, raw_files)
        if isinstance(meta, list):
            meta = meta[0]
        intervals = [(zone["start"], label) for item in shot["annotations"][0]["result"]
                     for label in item["value"].get("timelinelabels", [])
                     for zone in item["value"].get("ranges", [])]
        manual_hits = np.array(sorted(at for at, label in intervals if label == "hit"))
        end_markers = [(at, label) for at, label in intervals if label in ["net_hit", "bounce"]]
        hits = pd.DataFrame(raw_hits["hits"])
        tracks = pd.read_parquet(track_file, columns=[
            "frame", "player_name", "x_m", "y_m", "position_qc_valid", "pipeline_position_interpolated"
        ])
        tracks = tracks.loc[tracks.position_qc_valid & ~tracks.pipeline_position_interpolated]
        # Repeated frame observations cannot specify one unambiguous position.
        tracks = tracks.drop_duplicates(["frame", "player_name"], keep=False)
        players = [meta["player1_name"], meta["player2_name"]]
        xy = tracks.set_index(["frame", "player_name"])[["x_m", "y_m"]]
        for game_name, game in meta["games"].items():
            game_no = int(game_name.removeprefix("game"))
            score_events = {(s["rally_start"], s["rally_end"]): s for s in game["score_events"]}
            if len(score_events) != len(game["score_events"]):
                raise ValueError(f"Duplicate scoreboard intervals in {name} game {game_no}")
            significant_hits = {rally: group.sort_values("frame") for rally, group in
                                hits.loc[hits.game.eq(game_no)].groupby("rally")}
            previous = (0, 0)
            for rally_no, rally in enumerate(game["rallies"]):
                segment = significant_hits.get(rally_no, hits.iloc[:0])
                start, end = rally["start"], rally["end"]
                status = "retained"
                candidate_count = 0
                observed = manual_hits[np.searchsorted(manual_hits, start):np.searchsorted(manual_hits, end, side="right")]
                score_event = score_events.get((start, end), {})
                score = score_event.get("score_after_rally", {})
                current = tuple(score.get(key) for key in ("player1", "player2"))
                current = current if all(type(value) is int for value in current) else None
                winner = score_winner(previous, current, score_event.get("winner"))
                previous = current
                winner_name = players[int(winner[-1]) - 1] if winner else None
                following = significant_hits.get(rally_no + 1)
                next_server = (following.player.iloc[0] if following is not None and
                               following.shot_type.iloc[0] in ("serve", "flick_serve") else None)
                if len(segment) < 4:
                    status = "under_four_contacts"
                elif (name, game_no, rally_no) not in integrity:
                    status = "rally_integrity"
                elif not np.array_equal(segment.frame, observed):
                    status = "manual_inferred_hit_mismatch"
                elif winner not in {"player1", "player2"} or not segment.player.isin(players).all():
                    status = "unmatched_score_or_player"
                elif next_server is not None and next_server != winner_name:
                    status = "score_disagrees_with_next_server"
                else:
                    part = segment.reset_index(drop=True).assign(
                        match_id=name, set_id=game_no, rally_id=f"{game_no}:{rally_no}",
                        stroke_no=np.arange(1, len(segment)+1), time=segment.frame.to_numpy() / fps.loc[name],
                        shot=segment.shot_type.map(SHOT_TYPES).to_numpy(),
                        actor_a=segment.player.eq(players[0]).to_numpy(), event=2, net=0.
                    )
                    last = part.index[-1]
                    part.loc[last, "event"] = int(part.player.iloc[-1] == winner_name)
                    part.loc[last, "net"] = net_status(part.frame.iloc[-1], end, fps.loc[name],
                                                       part.player.iloc[-1], winner_name, end_markers)
                    for player, label in zip(players, ["a", "b"]):
                        locations = xy.reindex(pd.MultiIndex.from_arrays([part.frame, [player]*len(part)]))
                        offset = np.array([3.05, 0.])
                        part[[label + "_x", label + "_y"]] = locations.to_numpy() - offset
                    result = movement_features(part)
                    candidate_count = len(result)
                    status = "retained" if candidate_count else "no_common_feature_row"
                    if candidate_count:
                        blocks.append(result)
                audit.append(dict(match_id=name, game=game_no, rally=rally_no, contacts=len(segment),
                                  manual_contacts=len(observed), status=status, retained_rows=candidate_count,
                                  winner=winner_name, winner_recorded=score_event.get("winner"),
                                  next_server=next_server, next_server_agrees=(
                                      next_server == winner_name if next_server is not None and winner else None)))
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(audit)


def scores(training, cohorts):
    scores = []
    predictions = []
    label = np.where(training.net.eq(1), 3, training.event)
    for name, numerical in [
        ("A", BASE),
        ("B", BASE + IMMEDIATE),
        ("D", BASE + IMMEDIATE + EARLIER),
    ]:
        columns = numerical + CATS
        preparation = ColumnTransformer([
            ("numeric", StandardScaler(), numerical),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATS),
        ])
        fit = make_pipeline(preparation, LogisticRegression(C=.05, solver="lbfgs", max_iter=500))
        fit.fit(training[columns], label)
        model = fit[-1]
        if model.n_iter_.max() >= model.max_iter or not np.array_equal(model.classes_, np.arange(4)):
            raise ArithmeticError("External comparison did not fit the fixed four-class model")
        for scope, cohort in cohorts.items():
            prob = fit.predict_proba(cohort[columns])
            wlc = np.column_stack([prob[:, 0] + prob[:, 3], prob[:, 1], prob[:, 2]])
            actual = cohort.event.to_numpy(int)
            summary = cohort[KEYS].assign(
                scope=scope, model=name, event=actual, net=cohort.net, shot=cohort.shot,
                p_L=wlc[:,0], p_W=wlc[:,1], p_C=wlc[:,2], p_net=prob[:,3]
            )
            predictions.append(summary)
            scores.append(summary[["scope","model"] + KEYS].assign(
                endpoint="all_strokes", outcome=actual != 2,
                log_loss=-np.log(wlc[np.arange(len(cohort)), actual]),
                brier=((wlc - np.eye(3)[actual])**2).sum(axis=1)
            ))
            mask = cohort.shot.eq("smash") & cohort.net.notna()
            p, y = prob[mask,3], cohort.net.loc[mask]
            scores.append(summary.loc[mask, ["scope","model"] + KEYS].assign(
                endpoint="smash_net", outcome=y,
                log_loss=np.where(y.eq(1), -np.log(p), -np.log1p(-p)), brier=(p-y)**2
            ))
    return pd.concat(scores, ignore_index=True), pd.concat(predictions, ignore_index=True)


def run(run_id):
    out = OUT / run_id
    out.mkdir(parents=True, exist_ok=False)
    paths = [MERGED, ARCHIVE / "predictions.parquet", ARCHIVE / "clock_audit.csv",
             BFMD / "transition_index.parquet", BFMD / "rally_integrity_audit.csv",
             DATA / "raw/BFMD/match_index.csv", DATA / "raw/BFMD/download_audit.json"]
    fps_values = pd.read_parquet(paths[3], columns=["match_name", "fps"]).drop_duplicates()
    integrity = pd.read_csv(paths[4])
    good = set(integrity.loc[integrity.eligible, ["match_name", "game", "rally"]].itertuples(index=False, name=None))
    fps = fps_values.set_index("match_name").fps
    if not fps.index.is_unique or not fps.gt(0).all():
        raise ValueError("Exactly one positive frame rate is required per BFMD match")
    bfmd, audit = external(good, fps, paths)
    audit.to_csv(out / "bfmd_audit.csv", index=False)
    inside = development()
    manifest = pd.read_csv(ARCHIVE / "split_manifest.csv")
    paths.append(ARCHIVE / "split_manifest.csv")
    if manifest.year.max() >= 2025 or not bfmd.match_id.str.contains("2025").all():
        raise ValueError("Expected temporally disjoint ShuttleSet and BFMD matches")
    train = inside.loc[inside.split.isin(["train", "validation"])]
    cohort = {"shuttleset_reused_test": inside.loc[inside.split.eq("test")], "bfmd_external": bfmd}
    scored, predictions = scores(train, cohort)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    metrics = scored.groupby(["scope", "endpoint", "model"]).agg(
        n=("log_loss","size"), matches=("match_id","nunique"), events=("outcome","sum"),
        log_loss=("log_loss","mean"), brier=("brier","mean")
    ).reset_index()
    metrics.to_csv(out / "metrics.csv", index=False)
    intervals = []
    match_rows = []
    for (scope, endpoint), block in scored.groupby(["scope","endpoint"]):
        wide = block.pivot(index=KEYS, columns="model", values="log_loss").reset_index()
        for model, baseline in [("B", "A"), ("D", "B")]:
            wide["delta"] = wide[model] - wide[baseline]
            intervals.append(dict(scope=scope, endpoint=endpoint, model=model, baseline=baseline,
                                  **match_interval(wide, "delta")))
            by_match = wide.groupby("match_id").delta.agg(["mean","size"]).reset_index()
            match_rows.append(by_match.assign(scope=scope, endpoint=endpoint, model=model, baseline=baseline))
    pd.DataFrame(intervals).to_csv(out / "intervals.csv", index=False)
    pd.concat(match_rows, ignore_index=True).to_csv(out / "per_match.csv", index=False)
    paths.extend([Path(__file__).parent / name for name in (
        "external.py", "followup.py", "EXTERNAL_PROTOCOL.md", "test_followup.py")])
    metadata = dict(run_id=run_id, seed=SEED, training_matches=int(train.match_id.nunique()),
                    training_rows=len(train), training_year_max=int(manifest.year.max()), external_year=2025,
                    data_scope="Common-feature BFMD transfer; exact original net-or-out endpoint unavailable.",
                    inputs={input_name(path): digest(path) for path in paths},
                    outputs={path.name: digest(path) for path in sorted(out.iterdir())})
    (out / "RUN.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,90}", args.run_id):
        parser.error("Invalid run identifier")
    with threadpool_limits(limits=1):
        run(args.run_id)
