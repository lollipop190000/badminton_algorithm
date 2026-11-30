"""Quantify label conflicts and overlap between preshot workload proxies."""
import argparse
import json
from pathlib import Path

import pandas as pd

from features import CAUSES, load_events


def descriptive(out):
    out.mkdir(parents=True, exist_ok=False)
    frame, audit, hashes = load_events()
    terminal = frame[frame.terminal.eq(1)].copy()
    terminal["corrected_cause"] = terminal.cause.map(dict(enumerate(CAUSES)))
    terminal["actor_wins"] = terminal.hitter.eq(terminal.actual_rally_winner)
    terminal.groupby(["split", "lose_reason_category", "actor_wins", "corrected_cause"],
                     dropna=False).size().rename("n").reset_index().to_csv(
        out / "terminal_labels.csv", index=False)
    summaries = []
    diagnostics = {}
    for name, rows in frame.groupby("split"):
        for mode in ("M0", "M3"):
            pairs = {
                "cumulative_actor_receiver": (rows[f"{mode}_D_H"], rows[f"{mode}_D_R"]),
                "cumulative_mean_stroke": ((rows[f"{mode}_D_H"] + rows[f"{mode}_D_R"]) / 2, rows.stroke_no),
                "recent_rate_actor_receiver": (rows[f"{mode}_power_actor"], rows[f"{mode}_power_receiver"]),
                "within_rally_recovery_vs_cumulative_actor": (rows[f"{mode}_linear_10_actor"],
                                                              rows[f"{mode}_sum_actor"]),
                "dual_state_correlation_actor": (rows[f"{mode}_linear_10_actor"],
                                                  rows[f"{mode}_carry_120_actor"]),
            }
            summaries.extend(dict(split=name, mode=mode, comparison=description, pearson=x.corr(y))
                             for description, (x, y) in pairs.items())
        summaries.append(dict(split=name, mode="M0_vs_M3", comparison="cumulative_actor",
                              pearson=rows.M0_D_H.corr(rows.M3_D_H)))
        summaries.append(dict(split=name, mode="distance", comparison="recent_distance_actor_receiver",
                              pearson=rows.recent_dist_actor.corr(rows.recent_dist_receiver)))
        diagnostics[name] = {"n": len(rows), "matches": rows.match_id.nunique(),
                             "sets": rows.groupby(["match_id", "set_id"]).ngroups,
                             "rows_with_25fps": int(rows.fps.eq(25).sum()),
                             "raw_label_conflict_matches": int(terminal.loc[terminal.split.eq(name)
                                 & ((terminal.actor_wins & terminal.lose_reason_category.isin(["net_error", "out_error"]))
                                    | (~terminal.actor_wins & terminal.lose_reason_category.eq("opponent_winner_by_landing"))),
                                 "match_id"].nunique())}
    pd.DataFrame(summaries).to_csv(out / "correlations.csv", index=False)
    (out / "audit.json").write_text(json.dumps(dict(split=diagnostics, source=audit, inputs=hashes),
                                              indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    descriptive(args.output)
