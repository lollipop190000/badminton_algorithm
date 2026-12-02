"""Score terminal rally forecasts against real outcomes on identical physical rallies."""
import numpy as np
import pandas as pd

KEY = ["match_id", "set_id", "rally_id"]
SEED = 20261202


def length_scores(mass, observed):
    mass = np.asarray(mass, dtype=float)
    if mass.ndim != 1 or len(mass) == 0 or not np.isfinite(mass).all() or min(mass) < 0:
        raise ValueError("Invalid length distribution")
    if not np.isclose(mass.sum(), 1., rtol=0, atol=1e-7) or observed < 0 or int(observed) != observed:
        raise ValueError("Invalid length support or observation")
    cdf = mass.cumsum()
    # Sum over integer thresholds. An observation past the sampled support still incurs error.
    crps = np.square(cdf - (np.arange(len(mass)) >= observed)).sum() + max(observed - len(mass), 0)
    expected = np.arange(len(mass)) @ mass
    return crps, expected


def score(predictions, truth):
    if predictions.duplicated(KEY + ["model"]).any() or truth.duplicated(KEY).any():
        raise ValueError("Duplicated initial state or model prediction")
    frame = predictions.merge(truth, on=KEY, validate="many_to_one", how="left")
    scope = frame.groupby("model", sort=False).size()
    if not scope.eq(len(truth)).all() or not frame.actual_win_a.isin([0, 1]).all():
        raise ValueError("All models must emit a forecast for every scored rally")
    p = frame.p_a_win.to_numpy(float)
    if not ((p >= 0.) & (p <= 1.)).all() or not np.isfinite(p).all():
        raise ValueError("Invalid rally winner probability")
    out = frame[[*KEY, "model"]].copy()
    out["brier"] = (p - frame.actual_win_a) ** 2
    loss = [length_scores(m, n) for m, n in zip(frame.remaining_pmf, frame.remaining, strict=True)]
    out["length_crps"], out["predicted_length"] = np.array(loss).T
    out["observed_length"] = frame.remaining
    out["length_abs_error"] = np.abs(out.predicted_length - frame.remaining)
    out["predicted_win_a"], out["observed_win_a"] = p, frame.actual_win_a
    for label, prob_col, actual_col in (("shot", "first_action_prob", "first_shot"),
                                        ("zone", "first_zone_prob", "first_zone")):
        if actual_col not in frame or prob_col not in frame:
            continue
        def categorical_brier(probs, target):
            if pd.isna(target) or target < 0:
                return np.nan
            weights = np.asarray(probs, dtype=float)
            if not (0 <= int(target) < len(weights) and np.isfinite(weights).all() and min(weights) >= 0
                    and np.isclose(weights.sum(), 1., rtol=0, atol=1e-7)):
                raise ValueError("Invalid first-choice distribution")
            return np.square(weights).sum() - 2. * weights[int(target)] + 1.
        out[label + "_brier"] = [categorical_brier(pr, target)
                                 for pr, target in zip(frame[prob_col], frame[actual_col], strict=True)]
        if "initial_hard_mass" in frame:
            out.loc[frame.initial_hard_mass.eq(1), label + "_brier"] = np.nan
    for role in ("actor", "receiver"):
        observed = role + "_distance"
        predicted = "expected_" + observed
        if predicted in frame and observed in frame:
            diff = frame[predicted] - frame[observed]
            out[observed + "_mae"] = diff.abs().where(frame.first_continuations.gt(0))
    return out


def metrics(scored):
    metric_columns = [n for n in scored if n not in [*KEY, "model"]]
    grp = scored.groupby("model", sort=False)
    result = grp[metric_columns].mean()
    result["rallies"] = grp.size()
    result["matches"] = grp.match_id.nunique()
    for n in ("shot_brier", "zone_brier", "actor_distance_mae", "receiver_distance_mae"):
        if n in scored:
            result[n + "_n"] = grp[n].count()
    return result.reset_index()


def paired(scored, models, references, draws=10000):
    output = []
    for metric in ("brier", "length_crps"):
        wide = scored.pivot(index=KEY, columns="model", values=metric)
        totals = wide.groupby("match_id").sum()
        sizes = wide.groupby("match_id").size().to_numpy()
        if wide.isna().any(axis=None):
            raise ValueError("Incomplete primary forecast")
        ix = np.random.default_rng(SEED).integers(0, len(sizes), size=(draws, len(sizes)))
        for candidate in models:
            for reference in references:
                if candidate == reference:
                    continue
                difference = (totals[candidate] - totals[reference]).to_numpy()
                boot = difference[ix].sum(axis=1) / sizes[ix].sum(axis=1)
                lower, upper = np.quantile(boot, [.025, .975])
                delta = difference.sum() / sizes.sum()
                base = totals[reference].sum() / sizes.sum()
                output.append({"model": candidate, "reference": reference, "metric": metric,
                               "delta": delta, "lower": lower, "upper": upper, "reference_value": base,
                               "relative_reduction_pct": -100 * delta / base if base > 0 else np.nan,
                               "favorable_matches": int(np.sum(difference < 0)), "matches": len(sizes),
                               "rallies": int(sizes.sum())})
    return pd.DataFrame(output)


def select_candidate(metric_table, candidates):
    sub = metric_table.loc[metric_table.model.isin(candidates)].copy()
    if len(set(candidates)) != 10 or set(sub.model) != set(candidates) or len(sub) != 10:
        raise ValueError("Selection requires all ten integrated models")
    return sub.sort_values(["brier", "length_crps", "model"], kind="stable").iloc[0].model
