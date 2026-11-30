"""Build features with information available at the current racket contact."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
EXPORT = ROOT
RUNTIME = ROOT / ".runtime"
ENERGY = (EXPORT / "11_integrated_transition_energy/results/runs"
          / "20261104-integrated-v2-kinggoddowon")
REFIT = EXPORT / "12_integrated_stamina_refit/code/src/integrated_stamina_refit.py"
MERGED = EXPORT / "01_data_16zone/results/processed/merged_elite_QF_SF_F.csv"
ALL = RUNTIME / "data/processed/merged_all_matches.csv"
MANIFEST = EXPORT / "01_data_16zone/results/splits/match_split_manifest.csv"
sys.path.insert(0, str(RUNTIME))
sys.path.insert(0, str(EXPORT / "11_integrated_transition_energy/code"))

from src.fatigue_baseline import baseline_events
from src.estimate_markov_q import ORDER_COLUMNS as KEYS, RALLY_COLUMNS as RALLY
from src.integrated_energy.training import apply_transfer

CAUSES = ["continue", "landing_winner", "other_win", "net_loss", "out_loss", "other_loss"]
RESULT = np.array([0, 1, 1, 2, 2, 2])
TAUS = (10, 30, 60, 120, 300)


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def label_events(events):
    terminal = events.terminal.eq(1)
    winner = events.actual_rally_winner.eq(events.hitter)
    reason = events.lose_reason_category
    return np.select(
        [~terminal, winner & reason.eq("opponent_winner_by_landing"), winner,
         reason.eq("net_error"), reason.eq("out_error")],
        [0, 1, 2, 3, 4], default=5,
    )


def collapse_reasons(p):
    return np.column_stack([p[:, RESULT == result].sum(axis=1) for result in range(3)])


def decay_load(cost, seconds, reset, tau, impulse=None):
    """Exact decay for constant input on observed intervals and a prior-shot impulse."""
    ratio = seconds / tau
    discount = np.exp(-ratio)
    retention = np.divide(-np.expm1(-ratio), ratio, out=np.ones_like(ratio), where=ratio > 0)
    increments = cost * retention
    if impulse is not None:
        increments = increments + impulse * discount
    state = 0.
    result = np.empty_like(cost, dtype=float)
    for i in range(len(result)):
        state = (0. if reset[i] else state * discount[i]) + increments[i]
        result[i] = state
    return result


def raw_audit(strokes):
    """Recover the pre-rally scoreboard and compare the raw terminal row."""
    pieces = []
    inputs = []
    score_checks = []
    for (dataset, video, set_id), group in strokes.groupby(["dataset", "video", "set_id"]):
        path = RUNTIME / "raw" / dataset / "set" / video / f"set{set_id}.csv"
        raw = pd.read_csv(path, usecols=["rally", "ball_round", "player", "frame_num",
                                       "roundscore_A", "roundscore_B", "lose_reason",
                                       "getpoint_player"])
        inputs.append(path)
        raw["ball_round"] = pd.to_numeric(raw.ball_round, errors="coerce")
        raw = raw.dropna(subset=["rally", "ball_round"]).sort_values(["rally", "ball_round"])
        first = raw.drop_duplicates("rally").set_index("rally")
        last = raw.drop_duplicates("rally", keep="last").set_index("rally")
        scoreboard = first[["roundscore_A", "roundscore_B"]]
        delta = scoreboard.diff()
        adjacent = first.index.to_series().diff().eq(1)
        valid = adjacent & delta.notna().all(axis=1) & last.getpoint_player.isin(["A", "B"])
        agreed = (delta.roundscore_A.eq(last.getpoint_player.eq("A").astype(int))
                  & delta.roundscore_B.eq(last.getpoint_player.eq("B").astype(int)))
        score_checks.append([int(valid.sum()), int((valid & agreed).sum())])
        # Align only uniquely identified raw rows. Preserve ambiguities in the audit.
        key = ["rally", "ball_round", "frame_num"]
        raw = raw.drop_duplicates(key, keep=False)
        columns = KEYS + ["rally_local", "frame_num", "hitter", "terminal",
                          "lose_reason_raw", "actual_rally_winner"]
        joined = group[columns].merge(raw[key + ["player", "getpoint_player", "lose_reason"]],
                                      left_on=["rally_local", "stroke_no", "frame_num"],
                                      right_on=key, how="left", validate="many_to_one")
        joined["raw_found"] = joined.player.isin(["A", "B"])
        joined["raw_reason_agrees"] = (joined.lose_reason.fillna("").str.strip()
                                       == joined.lose_reason_raw.fillna("").str.strip())
        joined["raw_outcome_agrees"] = (
            joined.getpoint_player.isin(["A", "B"])
            & joined.getpoint_player.eq(joined.player).eq(joined.actual_rally_winner.eq(joined.hitter))
        )
        before = scoreboard.shift().where(adjacent, np.nan)
        before.loc[before.index == 1] = 0
        score_a = joined.rally_local.map(before.roundscore_A)
        score_b = joined.rally_local.map(before.roundscore_B)
        joined["score_diff"] = np.where(joined.player.eq("A"), score_a - score_b, score_b - score_a)
        joined.loc[~joined.raw_found, "score_diff"] = np.nan
        joined["score_total"] = score_a + score_b
        pieces.append(joined[KEYS + ["raw_found", "raw_reason_agrees", "raw_outcome_agrees",
                                     "score_diff", "score_total"]])
    return pd.concat(pieces, ignore_index=True), inputs, np.sum(score_checks, axis=0).tolist()


def load_events(legacy_fps=False):
    def read(path):
        return pd.read_csv(path, float_precision="round_trip")

    primary = read(MERGED)
    extra = read(ALL)
    extra = extra.loc[~extra.match_id.isin(primary.match_id)]
    manifest = read(MANIFEST).set_index("match_id").split
    strokes = pd.concat([primary, extra], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    audit_rows, raw_inputs, score_checks = raw_audit(strokes)
    strokes = strokes.merge(audit_rows, on=KEYS, validate="one_to_one")
    clocks = []
    for keys, part in strokes.groupby(["match_id", "set_id"]):
        clock = part.time_s - part.time_s.median()
        rate = float(np.polyfit(clock, part.frame_num, 1)[0]) if clock.max() - clock.min() > 60 else np.nan
        inferred = min((25, 30), key=lambda fps: abs(rate - fps)) if np.isfinite(rate) else 30
        verified = np.isfinite(rate) and abs(rate - inferred) < .1
        clocks.append((*keys, rate, inferred if verified else 30, verified))
    clocks = pd.DataFrame(clocks, columns=["match_id", "set_id", "clock_rate", "fps", "fps_verified"])
    strokes = strokes.merge(clocks, on=["match_id", "set_id"], validate="many_to_one")
    original_frames = strokes.frame_num.to_numpy(copy=True)
    if not legacy_fps:
        strokes["frame_num"] *= 30 / strokes.fps
    energy_inputs = [ENERGY / "transfer_models.json", ENERGY / "shot_costs.csv"]
    transfer = json.loads(energy_inputs[0].read_text(encoding="utf-8"))
    shot_cost = read(energy_inputs[1]).set_index("s").C_shot_J_per_kg
    spec = importlib.util.spec_from_file_location("integrated_stamina_refit", REFIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    strokes, _ = module.attach_costs(
        strokes, shot_cost, lambda frame: apply_transfer(frame, transfer, {"beta": transfer["beta"]}),
    )
    strokes["adjusted_frame"] = strokes.frame_num
    strokes["frame_num"] = original_frames
    strokes["split"] = strokes.match_id.map(manifest).fillna("external")
    # Scoreboard semantics are checked before permitting use as a feature.
    if score_checks[1] / score_checks[0] < .95:
        raise ValueError(f"Raw score convention does not pass validation: {score_checks}")
    missing_winner = strokes.terminal.eq(1) & ~strokes.actual_rally_winner.isin(["A", "B"])
    eligible = baseline_events(strokes.loc[~strokes.rally_id.isin(strokes.loc[missing_winner, "rally_id"])],
                               "pooled")
    eligible = eligible.loc[~eligible.frame_chronology_uncertain].drop(columns="split")
    event_names = KEYS + ["z1", "z2", "z3", "state_i", "parity", "action_index", "event_index"]
    strokes, audit = compute_features(strokes, shot_cost)
    frame = eligible[event_names].merge(strokes, on=KEYS, validate="one_to_one")
    frame["cause"] = label_events(frame)
    frame["result"] = RESULT[frame.cause]
    terminal = frame[frame.terminal.eq(1)]
    audit["eligible_terminal_raw_checks"] = {
        col: int(terminal[col].sum()) for col in ["raw_found", "raw_reason_agrees", "raw_outcome_agrees"]
    }
    audit["raw_post_rally_score_changes_checked_and_agreed"] = score_checks
    audit["strokes"] = len(strokes)
    audit["missing_winner_rallies"] = int(missing_winner.sum())
    audit["score_missing"] = int(frame.score_diff.isna().sum())
    audit["sets_per_inferred_fps"] = clocks.fps.value_counts().to_dict()
    audit["sets_unverified_fps"] = int((~clocks.fps_verified).sum())
    audit["clock_regression_quantiles"] = clocks.clock_rate.dropna().quantile([0, .05, .5, .95, 1]).tolist()
    audit["legacy_fps"] = legacy_fps
    audit["raw_terminal_disagreements"] = int((~terminal.raw_outcome_agrees).sum())
    audit["dataset_match_counts"] = frame.groupby(["dataset", "split"]).match_id.nunique().unstack(
        fill_value=0).to_dict()
    hashes = [MERGED, ALL, MANIFEST, REFIT, *energy_inputs, *raw_inputs,
              RUNTIME / "src/fatigue_baseline.py", RUNTIME / "src/estimate_markov_q.py",
              RUNTIME / "src/estimate_parity_markov.py",
              *sorted((EXPORT / "11_integrated_transition_energy/code/src/integrated_energy").glob("*.py"))]
    return frame, audit, {str(path.relative_to(ROOT)): sha(path) for path in hashes}


def compute_features(strokes, shot_cost):
    frame = strokes.copy()
    group = frame.groupby(RALLY, sort=False)
    start = group.cumcount().eq(0)
    dt = group.adjusted_frame.diff().div(30)
    good = dt.between(1 / 30 - 1e-9, 10)
    elapsed = dt.where(good, 0.).to_numpy()
    same_set = frame.match_id.eq(frame.match_id.shift()) & frame.set_id.eq(frame.set_id.shift())
    gap = frame.adjusted_frame.diff().div(30)
    clock_gap = frame.time_s.diff()
    reliable_gap = (start & same_set & frame.rally_local.diff().eq(1) & gap.between(2, 120)
                    & (gap - clock_gap).abs().le(2))
    frame["recent_dt"] = np.log1p(dt.where(good))
    frame["log_stroke"] = np.log(frame.stroke_no)
    frame["score_abs"] = frame.score_diff.abs()
    frame["score_late"] = frame.score_total.ge(32).astype(float)
    frame["prev_shot"] = group.shot_type_standardized.shift()
    a_hits = frame.hitter.eq("A")
    frame["actor_name"] = np.where(a_hits, frame.player_A, frame.player_B)
    frame["receiver_name"] = np.where(a_hits, frame.player_B, frame.player_A)
    frame["actor_x"] = np.where(a_hits, frame.player_x, -frame.opponent_x)
    frame["actor_y"] = np.where(a_hits, frame.player_y, 13.4 - frame.opponent_y)
    frame["receiver_x"] = np.where(a_hits, -frame.opponent_x, frame.player_x)
    frame["receiver_y"] = np.where(a_hits, 13.4 - frame.opponent_y, frame.player_y)
    for role in ["actor", "receiver"]:
        frame[f"{role}_wide"] = frame[f"{role}_x"].abs()
        frame[f"{role}_deep"] = (frame[f"{role}_y"] - 3.35).abs()
    frame["shot_prev"] = frame.shot_type_standardized + "/" + frame.prev_shot
    frame["shot_zone"] = frame.shot_type_standardized + "/" + frame.shot_target_zone.groupby(
        [frame[key] for key in RALLY], sort=False).shift().astype(str)
    frame["incoming_attack"] = frame.prev_shot.eq("smash").astype(float)
    frame["prior_pressure"] = frame.incoming_attack * (1 + frame.actor_wide + frame.actor_deep)
    player_features = {}
    for player, distance_col in [("A", "player_movement_distance"), ("B", "opponent_movement_distance")]:
        f = {}
        distance = frame[distance_col].where(good, 0.)
        recent = distance.copy()
        for lag in (1, 2):
            recent += distance.groupby([frame[key] for key in RALLY], sort=False).shift(lag).fillna(0.)
        f["dist"] = np.log1p(distance)
        f["recent_dist"] = np.log1p(recent)
        f["distance_speed"] = np.log1p(distance / np.maximum(elapsed, .20))
        shot = frame[f"prior_shot_cost_{player}"].to_numpy()
        gap_shot = frame.shot_type_standardized.map(shot_cost).fillna(0.).where(
            frame.hitter.eq(player), 0.).shift(fill_value=0.).where(reliable_gap, 0.).to_numpy()
        for mode in ("M0", "M3"):
            move = frame[f"{mode}_incoming_move_{player}"].to_numpy()
            cost = np.where(good, move + shot, 0.)
            completion_power = cost / np.maximum(elapsed, .20)
            scaled_cost = cost * np.sqrt(np.clip(completion_power / 50, 0, 5))
            intense_seconds = elapsed * (completion_power > 50)
            f[f"{mode}_sum"] = np.log1p(frame[f"{mode}_D_{player}"] / 100)
            f[f"{mode}_power"] = np.log1p(completion_power / 50)
            for tau in TAUS:
                for tag, drive in [("linear", cost), ("nonlinear", scaled_cost)]:
                    f[f"{mode}_{tag}_{tau}"] = np.log1p(
                        decay_load(drive, elapsed, (start | ~good).to_numpy(), tau) / 100
                    )
                f[f"{mode}_intense_{tau}"] = np.log1p(
                    decay_load(intense_seconds, elapsed, (start | ~good).to_numpy(), tau)
                )
                f[f"{mode}_carry_{tau}"] = np.log1p(
                    decay_load(cost, np.where(reliable_gap, gap, elapsed),
                               ((start & ~reliable_gap) | (~start & ~good)).to_numpy(),
                               tau, gap_shot) / 100
                )
        player_features[player] = f
    extras = {}
    for feature, value_a in player_features["A"].items():
        value_b = player_features["B"][feature]
        extras[f"{feature}_actor"] = np.where(a_hits, value_a, value_b)
        extras[f"{feature}_receiver"] = np.where(a_hits, value_b, value_a)
        extras[f"{feature}_pressure"] = extras[f"{feature}_actor"] * frame.prior_pressure
    audit = dict(rallies=int(start.sum()), reliable_same_set_gaps=int(reliable_gap.sum()),
                 incoming_under_point2_s=int((good & dt.lt(.2)).sum()),
                 incoming_over_10_s=int(dt.gt(10).sum()),
                 invalid_positions_or_cost_fallback=int((frame.feature_fallback_A | frame.feature_fallback_B).sum()))
    return pd.concat([frame, pd.DataFrame(extras, index=frame.index)], axis=1), audit
