"""Marginalize the unobserved opening at service over other, training-only rallies."""
from pathlib import Path
import numpy as np
import pandas as pd

from rally_scores import KEY

ROOT = Path(__file__).resolve().parents[4]
SPLITS = ROOT / "01_data_16zone/results/splits"
SERVES = ["short_service", "long_service"]
PRIOR = 25.


def service_starts(split):
    fields = [*KEY, "stroke_no", "hitter", "player_A", "player_B", "shot_type_standardized"]
    stream = pd.read_csv(SPLITS / f"{split}.csv", usecols=fields)
    starts = stream.loc[stream.stroke_no.eq(1) & stream.shot_type_standardized.isin(SERVES)].copy()
    if starts.duplicated(KEY).any() or not starts.hitter.isin(["A", "B"]).all():
        raise ValueError("Unknown or duplicated opening server")
    starts["server_a"] = starts.hitter.eq("A")
    starts["server"] = starts.player_A.where(starts.server_a, starts.player_B)
    if starts.server.isna().any():
        raise ValueError("Missing player identity at service")
    return starts[[*KEY, "server", "server_a"]].reset_index(drop=True)


def service_truth(split):
    rows = pd.read_csv(SPLITS / f"{split}.csv", usecols=[*KEY, "stroke_no", "terminal", "actual_rally_winner"])
    rows = rows.sort_values([*KEY, "stroke_no"])
    group = rows.groupby(KEY, sort=False)
    frame = group.agg(remaining=("stroke_no", "size"), last=("stroke_no", "max"),
                      unique_strokes=("stroke_no", "nunique"), terminals=("terminal", "sum"),
                      final_mark=("terminal", "last"), winners=("actual_rally_winner", "nunique"),
                      winner=("actual_rally_winner", "last")).reset_index()
    keep = (frame.remaining.eq(frame["last"]) & frame.unique_strokes.eq(frame.remaining)
            & frame.terminals.eq(1) & frame.final_mark.eq(1) & frame.winners.eq(1) & frame.winner.isin(["A", "B"]))
    frame["actual_win_a"] = frame.winner.eq("A").astype(int)
    return frame.loc[keep, [*KEY, "remaining", "actual_win_a"]]


def choose_training_bank(eligible, per_group=12):
    """A fixed stratified sample of train opening states; retain inverse sampling weights."""
    named = service_starts("train").merge(eligible, on=KEY, validate="one_to_one")
    if not named.server_a.eq(named.source_a_is_server).all():
        raise ValueError("Training prefix belongs to the wrong physical server")
    rng = np.random.default_rng(20261202)
    groups = []
    for _, group in named.sort_values(KEY).groupby(["server", "server_a"], sort=True):
        n = min(per_group, len(group))
        part = group.iloc[np.sort(rng.choice(len(group), n, replace=False))].copy()
        part["bank_weight"] = len(group) / n
        groups.append(part)
    return pd.concat(groups, ignore_index=True)


def _average(entries):
    weight, win, pmfs = zip(*entries)
    width = max(map(len, pmfs))
    pmf = np.zeros(width)
    for w, p in zip(weight, pmfs):
        pmf[:len(p)] += w * np.asarray(p)
    return np.average(win, weights=weight), pmf / sum(weight)


def forecast_at_service(bank, predictions, starts, train):
    """No held rally feature other than server identity and its A/B slot enters forecasts."""
    if train.duplicated(KEY).any() or bank.duplicated(KEY).any() or predictions.duplicated(KEY + ["model"]).any():
        raise ValueError("Duplicate training or forecast case")
    if not set(bank.match_id) <= set(train.match_id) or set(train.match_id) & set(starts.match_id):
        raise ValueError("A held-out match entered the service prior")
    complete = train.copy()
    complete["server_won"] = complete.actual_win_a.eq(complete.server_a)
    enough = complete.remaining.gt(3)
    base_rate = enough.mean()
    rates = complete.assign(long=enough).groupby("server").long.agg(["sum", "size"])
    first = complete.loc[~enough]
    short_entries = [(1., float(r.server_won), np.eye(4)[r.remaining]) for r in first.itertuples()]
    short_all = _average(short_entries)
    short = {name: (_average([(1., float(r.server_won), np.eye(4)[r.remaining]) for r in group.itertuples()]),
                    len(group)) for name, group in first.groupby("server")}
    named = predictions.merge(bank[[*KEY, "bank_weight", "server", "server_a"]], on=KEY, validate="many_to_one")
    forecasts = []
    for model, paths in named.groupby("model", sort=True):
        if len(paths) != len(bank):
            raise ValueError("Missing bank predictions")
        by_name = {}
        pool = []
        for name, group in paths.groupby("server"):
            # The suffix simulator fixes its internal A to the server for every opening.
            observations = [(r.bank_weight, r.p_a_win,
                             np.pad(np.asarray(r.remaining_pmf), (3, 0))) for r in group.itertuples()]
            by_name[name] = (_average(observations), group.bank_weight.sum())
            pool.extend(observations)
        long_all = _average(pool)
        for name, group in starts.groupby("server"):
            def shrink(prior, personal):
                if name not in personal:
                    return prior
                (p, mass), n = personal[name]
                return _average([(PRIOR, *prior), (n, p, mass)])
            prob_long = base_rate
            if name in rates.index:
                row = rates.loc[name]
                prob_long = (PRIOR * base_rate + row["sum"]) / (PRIOR + row["size"])
            p, mass = _average([(prob_long, *shrink(long_all, by_name)),
                                (1. - prob_long, *shrink(short_all, short))])
            g = group[KEY].copy()
            g["model"] = model
            g["p_a_win"] = np.where(group.server_a, p, 1. - p)
            g["remaining_pmf"] = [mass] * len(g)
            forecasts.append(g)
    return pd.concat(forecasts, ignore_index=True)
