"""Distribution calibration and budget sensitivities on the matched physical rallies."""

import numpy as np
import pandas as pd

from rally_data import openings, read_budgets
from rally_scores import KEY, metrics


def pooled_lengths(table):
    records = []
    for name, group in table.groupby("model", sort=False):
        width = max(max(group.remaining_pmf.map(len)), int(group.remaining.max()) + 1)
        predicted = np.zeros(width)
        for mass in group.remaining_pmf:
            predicted[:len(mass)] += mass
        observed = np.bincount(group.remaining.astype(int), minlength=width)
        for label, mass in (("forecast", predicted), ("observed", observed)):
            mass = mass / mass.sum()
            q = np.searchsorted(mass.cumsum(), [.5, .9, .95])
            records.append({"model": name, "distribution": label, "rallies": len(group),
                            "mean": mass @ np.arange(width), "p50": q[0], "p90": q[1], "p95": q[2],
                            "p_at_most_3": mass[:4].sum(), "p_at_least_10": mass[10:].sum()})
    return pd.DataFrame(records)


def supplementary(split, pred, truth, losses, stage):
    initial = openings(split)
    actual = truth[[*KEY, "remaining", "actual_win_a"]]
    aligned = pred.merge(actual, on=KEY, validate="many_to_one")
    pooled_lengths(aligned).to_csv(stage / "length_distributions.csv", index=False)
    roster = initial[[*KEY, "player_a", "player_b"]]
    sided = aligned.merge(roster, on=KEY, validate="many_to_one")
    calibration = []
    for side, name in (("server", "player_a"), ("receiver", "player_b")):
        prob, outcome = sided.p_a_win, sided.actual_win_a.astype(float)
        if side == "receiver":
            prob, outcome = 1. - prob, 1. - outcome
        by_player = sided.assign(prob=prob, outcome=outcome).groupby(["model",name]).agg(
            predicted_win=("prob","mean"), observed_win=("outcome","mean"), rallies=("prob","size")
        ).rename_axis(["model","player"]).reset_index()
        calibration.append(by_player.assign(role=side))
    pd.concat(calibration).to_csv(stage / "player_calibration.csv", index=False)
    conditioned = initial.merge(actual[KEY], on=KEY, validate="one_to_one")
    counts = []
    for percentile in (25, 50, 90):
        budget = read_budgets(percentile)
        keep = np.ones(len(conditioned), dtype=bool)
        for prefix in ("open", "arch_open"):
            for mode in ("m0", "m3"):
                cost = conditioned[[f"{prefix}_{mode}_{s}" for s in "ab"]].to_numpy()
                exhausted = cost >= budget[mode]
                keep &= ~exhausted.any(axis=1)
                counts.append({"percentile": percentile, "ledger": prefix, "mode": mode,
                               "eligible": len(cost), "at_least_one_initial_exhaustion": exhausted.any(axis=1).sum(),
                               "both_initially_exhausted": exhausted.all(axis=1).sum()})
        if percentile == 25:
            metrics(losses.merge(conditioned.loc[keep, KEY], on=KEY, validate="many_to_one")).to_csv(
                stage / "metrics_p25_affordable.csv", index=False)
    pd.DataFrame(counts).to_csv(stage / "opening_budgets.csv", index=False)
