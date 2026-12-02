"""Contact-time observation tables. Evaluation-only fields stay outside feature fitting."""
from pathlib import Path

import numpy as np
import pandas as pd


TOPIC = Path(__file__).resolve().parents[3]
ROOT = TOPIC.parent
ARCHIVE = TOPIC / "results/runs/20261201-natural-v3"
SHUTTLE = ROOT / "01_data_16zone/results/processed/merged_elite_QF_SF_F.csv"
MANIFEST = ROOT / "01_data_16zone/results/splits/match_split_manifest.csv"
BFMD_INPUT = TOPIC / "results/movement_end_inputs/bfmd_contacts.parquet"
KEY = ["match_id", "set_id", "rally_id", "stroke_no"]
ROLES = ["a_x", "a_y", "b_x", "b_y"]


def load_shuttle(split_names):
    """Use the PR29 target and the exact archived F0 on its supported actions."""
    if not split_names or set(split_names) - {"train", "validation", "test"}:
        raise ValueError("Specify train, validation or test")
    manifest = pd.read_csv(MANIFEST)
    if manifest.match_id.duplicated().any() or manifest.video.duplicated().any():
        raise ValueError("Match/video appears twice in split manifest")
    manifest = manifest.loc[manifest.split.isin(split_names), ["match_id", "split"]]
    columns = KEY + ["hitter", "frame_num", "shot_type_standardized", "player_x", "player_y",
                     "opponent_x", "opponent_y", "terminal", "actual_rally_winner",
                     "lose_reason_category", "lose_reason_raw", "shot_target_zone"]
    chunks = pd.read_csv(SHUTTLE, usecols=columns, chunksize=20000)
    raw = pd.concat([ch.loc[ch.match_id.isin(manifest.match_id)] for ch in chunks], ignore_index=True)
    raw = raw.merge(manifest, on="match_id", validate="many_to_one").sort_values(KEY)
    clocks = pd.read_csv(ARCHIVE / "clock_audit.csv", usecols=["match_id", "fps", "clock_valid"])
    raw = raw.merge(clocks, on="match_id", validate="many_to_one")
    invalid = pd.read_csv(ARCHIVE / "excluded_rallies.csv")
    raw = raw.loc[~pd.MultiIndex.from_frame(raw[KEY[:-1]]).isin(pd.MultiIndex.from_frame(invalid[KEY[:-1]]))].copy()
    if raw.duplicated(KEY).any() or not raw.clock_valid.all() or not raw.hitter.isin(["A", "B"]).all():
        raise ValueError("Unexpected contact chronology, clock or identity")
    raw["actor_a"] = raw.hitter.eq("A")
    raw["time"] = raw.frame_num / raw.fps
    raw["shot"] = raw.shot_type_standardized
    raw["a_x"], raw["a_y"] = raw.player_x, raw.player_y
    raw["b_x"], raw["b_y"] = -raw.opponent_x, 13.4 - raw.opponent_y
    won = raw.hitter.eq(raw.actual_rally_winner)
    raw["event"] = np.where(raw.terminal.eq(0), 2, won.astype(int))
    reason = raw.lose_reason_category.fillna("").str.lower()
    literal = raw.lose_reason_raw.fillna("")
    misjudged = reason.str.contains("misjudg") | literal.str.contains("誤判|判斷失誤")
    loser = reason.str.contains("out|net|fault") | literal.str.contains("出界|掛網|未過網|犯規")
    landed = reason.str.contains("land|winner") | literal.str.contains("落地")
    clear_class = raw.terminal.eq(0) | ((loser & ~won) | (landed & won)) & ~misjudged
    raw["source_class_known"] = clear_class
    pred_path = ARCHIVE / "predictions.parquet"
    for model in ["F0", "F2"]:
        prob = pd.read_parquet(pred_path, filters=[("model", "==", model), ("split", "in", list(split_names))],
                               columns=KEY + ["p_L", "p_W", "p_C", "event"])
        names = {"p_" + c: model.lower() + "_" + c for c in "LWC"}
        raw = raw.merge(prob.rename(columns=names | {"event": "archived_event"}), on=KEY,
                        how="left", validate="one_to_one")
        observed = raw.archived_event.notna()
        if not raw.loc[observed, "event"].eq(raw.loc[observed, "archived_event"]).all():
            raise ValueError("Archived and source outcome disagree")
        raw = raw.drop(columns="archived_event")
    # The policy kernel used for PR29 is independently checked against frozen predictions.
    kernel_path = ARCHIVE / "natural_kernel.npz"
    with np.load(kernel_path, allow_pickle=False) as kernel:
        actions = raw.shot.map(dict(zip(kernel["shots"], range(len(kernel["shots"])))))
        zones = raw.groupby(KEY[:-1], sort=False).shot_target_zone
        past = pd.concat([zones.shift(k) for k in (3, 2, 1)], axis=1).fillna(0).to_numpy(int)
        supported = actions.notna() & ((past >= 1) & (past <= 16)).all(axis=1) & raw.f0_L.notna()
        st = (past[supported] - 1) @ np.array([256, 16, 1])
        check = kernel["event"][st, actions[supported].to_numpy(int)]
        np.testing.assert_allclose(check, raw.loc[supported, ["f0_L", "f0_W", "f0_C"]], atol=1e-10, rtol=0)
    raw["eligible"] = supported & raw.source_class_known
    cols = KEY + ["time", "actor_a", "shot", *ROLES, "eligible", "event", "split", "source_class_known",
                  "f0_L", "f0_W", "f0_C", "f2_L", "f2_W", "f2_C"]
    result = raw[cols].sort_values(KEY).reset_index(drop=True)
    result["event"] = np.array(["L0", "W1", "C2"])[result.event.to_numpy(int)]
    result.attrs["inputs"] = [SHUTTLE, MANIFEST, ARCHIVE / "clock_audit.csv", ARCHIVE / "excluded_rallies.csv",
                              pred_path, kernel_path]
    return result


def load_bfmd(path=None):
    path = BFMD_INPUT if path is None else Path(path)
    frame = pd.read_parquet(path).sort_values(KEY).reset_index(drop=True)
    if frame.duplicated(KEY).any() or not frame.split.eq("external").all():
        raise ValueError("Duplicate or mislabeled BFMD contacts")
    if not frame.event.isin([0, 1, 2]).all():
        raise ValueError("Unrecognized BFMD outcome")
    frame["event"] = np.array(["L0", "W1", "C2"])[frame.event.to_numpy(int)]
    frame.attrs["inputs"] = [path, path.parent / "source_hashes.csv", path.parent / "rally_audit.csv"]
    return frame
