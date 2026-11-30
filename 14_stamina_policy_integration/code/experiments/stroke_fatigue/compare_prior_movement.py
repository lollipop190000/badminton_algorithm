"""Compare immediate movement and earlier movement on identical held-out strokes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from features import ALL, CAUSES, KEYS, MERGED, RALLY, ROOT, load_events, sha
from run import SEED, Candidate, match_folds, predict_grid, prediction_rows

DISTANCE = ["player_movement_distance", "opponent_movement_distance"]
MOVEMENT = ("dist", "distance_speed")
MODELS = [Candidate("A_6", (), .05), Candidate("B_6", MOVEMENT, .05),
          Candidate("C_6", ("earlier_dist",), .05),
          Candidate("D_6", MOVEMENT + ("earlier_dist",), .05)]
SMASH = "smash"
CASES = [CAUSES.index("net_loss"), CAUSES.index("out_loss")]
BOOTSTRAP_REPEATS = 10000


def earlier_distance(strokes):
    """Sum distances arriving one and two contacts before the predicted contact."""
    strokes = strokes.sort_values(KEYS)
    adjusted = strokes.frame_num * (30 / strokes.fps)
    groups = [strokes[col] for col in RALLY]
    dt = adjusted.groupby(groups, sort=False).diff() / 30
    valid = dt.between(1 / 30 - 1e-9, 10)
    distance = strokes[DISTANCE].where(valid, 0.).groupby(groups, sort=False)
    earlier = np.log1p(distance.shift(1).fillna(0.) + distance.shift(2).fillna(0.))
    hitter_a = strokes.hitter.eq("A")
    return strokes[KEYS].assign(
        earlier_dist_actor=np.where(hitter_a, earlier.iloc[:, 0], earlier.iloc[:, 1]),
        earlier_dist_receiver=np.where(hitter_a, earlier.iloc[:, 1], earlier.iloc[:, 0]),
    )


def attach_earlier_distance(events, legacy_fps):
    first = pd.read_csv(MERGED, usecols=KEYS + ["frame_num", "hitter"] + DISTANCE,
                        float_precision="round_trip")
    all_strokes = pd.read_csv(ALL, usecols=first.columns.tolist(), float_precision="round_trip")
    strokes = pd.concat([first, all_strokes.loc[~all_strokes.match_id.isin(first.match_id)]])
    clocks = events[["match_id", "set_id", "fps"]].drop_duplicates()
    if legacy_fps:
        clocks = clocks.assign(fps=30)
    strokes = strokes.merge(clocks, on=["match_id", "set_id"], validate="many_to_one")
    added = events.merge(earlier_distance(strokes), on=KEYS, validate="one_to_one")
    assert len(added) == len(events)
    for role in ("actor", "receiver"):
        recombined = np.log1p(np.expm1(added[f"dist_{role}"]) + np.expm1(added[f"earlier_dist_{role}"]))
        np.testing.assert_allclose(recombined, added[f"recent_dist_{role}"], atol=1e-12, rtol=0)
    return added


def smash_error(strokes):
    return strokes.cause.isin(CASES), strokes.p_net_loss + strokes.p_out_loss


def evaluate(train, evaluation, scope, fold):
    assert set(evaluation.match_id).isdisjoint(train.match_id)
    rows = []
    for candidate, probability, causes in predict_grid(train, evaluation, MODELS):
        result = prediction_rows(evaluation, scope, candidate.family[0], probability, causes, fold)
        result["shot_type"] = evaluation.shot_type_standardized
        rows.append(result)
    return rows


def score_endpoints(predictions):
    keys = ["scope", "fold", "model"] + KEYS
    global_scores = predictions[keys + ["log_loss", "brier"]].assign(endpoint="all_strokes")
    smashes = predictions.loc[predictions.shot_type.eq(SMASH)]
    error, probability = smash_error(smashes)
    endpoints = [global_scores]
    for name, y, p in [
        ("smash_net_or_out", error, probability),
        ("smash_net", smashes.cause.eq(CASES[0]), smashes.p_net_loss),
        ("smash_out", smashes.cause.eq(CASES[1]), smashes.p_out_loss),
    ]:
        clipped = p.clip(1e-15, 1 - 1e-15)
        score = smashes[keys].assign(
            endpoint=name, event=y, probability=p,
            log_loss=np.where(y, -np.log(clipped), -np.log1p(-clipped)),
            brier=(p - y) ** 2,
        )
        endpoints.append(score)
    return pd.concat(endpoints, ignore_index=True)


def paired_metrics(matches):
    rng = np.random.default_rng(SEED)
    intervals = []
    for (scope, endpoint), subset in matches.groupby(["scope", "endpoint"]):
        losses = subset.pivot(index="match_id", columns="model", values="loss")
        counts = subset.pivot(index="match_id", columns="model", values="n")
        assert not losses.isna().any().any() and counts.nunique(axis=1).eq(1).all()
        n = counts["A"].to_numpy()
        draw = rng.integers(len(n), size=(BOOTSTRAP_REPEATS, len(n)))
        for model, baseline in (("B", "A"), ("C", "A"), ("D", "A"), ("D", "B")):
            delta = (losses[model] - losses[baseline]).to_numpy()
            resampled = delta[draw].sum(axis=1) / n[draw].sum(axis=1)
            low, high = np.quantile(resampled, [.025, .975])
            intervals.append(dict(scope=scope, endpoint=endpoint, model=model,
                                  reference=baseline, n=int(n.sum()), matches=len(n),
                                  delta=delta.sum() / n.sum(), ci_low=low, ci_high=high,
                                  improved_matches=int((delta < 0).sum())))
    return pd.DataFrame(intervals)


def summaries(scores):
    keys = ["scope", "endpoint", "model"]
    metrics = scores.groupby(keys).agg(
        n=("log_loss", "size"), matches=("match_id", "nunique"), log_loss=("log_loss", "mean"),
        brier=("brier", "mean"), errors=("event", lambda events: events.sum(min_count=1)),
        observed=("event", "mean"), mean_probability=("probability", "mean"),
    )
    matches = scores.groupby(keys + ["fold", "match_id"]).agg(
        n=("log_loss", "size"), loss=("log_loss", "sum"),
    ).reset_index()
    return metrics, matches, paired_metrics(matches)


def run(run_id, legacy_fps):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,90}", run_id):
        raise ValueError("Invalid run identifier")
    output = ROOT / "14_stamina_policy_integration/results/runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    events, audit, hashes = load_events(legacy_fps)
    events = attach_earlier_distance(events, legacy_fps)
    development = events.loc[events.split.isin(["train", "validation"])]
    predictions = []
    for fold, (train, validation) in enumerate(match_folds(development, 5, SEED), 1):
        predictions.extend(evaluate(train, validation, "development_cv", fold))
        print(f"Development fold {fold} complete", flush=True)
    for split, scope in (("test", "published_test"), ("external", "out_of_scope_matches")):
        predictions.extend(evaluate(development, events.loc[events.split.eq(split)], scope, 0))
    predictions = pd.concat(predictions, ignore_index=True)
    scores = score_endpoints(predictions)
    metrics, matches, comparisons = summaries(scores)
    predictions.to_csv(output / "predictions.csv.gz", index=False)
    metrics.to_csv(output / "metrics.csv")
    matches.to_csv(output / "match_losses.csv", index=False)
    comparisons.to_csv(output / "paired_intervals.csv", index=False)
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    for path in [Path(__file__), Path(__file__).with_name("features.py"), Path(__file__).with_name("run.py")]:
        hashes[str(path.relative_to(ROOT))] = sha(path)
    metadata = dict(run_id=run_id, seed=SEED, legacy_fps=legacy_fps, regularization_C=.05,
                    bootstrap_repeats=BOOTSTRAP_REPEATS, inputs=hashes,
                    outputs={path.name: sha(path) for path in output.iterdir()})
    (output / "RUN.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--legacy-fps", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.run_id, args.legacy_fps)
