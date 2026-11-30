"""Compare stroke outcomes in nested match folds and fixed evaluation cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit, logit
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from features import CAUSES, EXPORT, KEYS, RESULT, ROOT, collapse_reasons, load_events, sha
from src.fatigue_baseline import count_levels, probabilities_at_order

SEED = 20261201
CS = (.05, .3)
NUMERIC = [
    "log_stroke", "recent_dt", "score_diff", "score_abs", "score_total", "score_late",
    "actor_x", "actor_y", "receiver_x", "receiver_y", "actor_wide", "actor_deep",
    "receiver_wide", "receiver_deep", "backhand", "aroundhead", "prior_pressure",
]
CATEGORICAL = [
    "dataset", "set_id", "shot_type_standardized", "prev_shot", "z1", "z2", "z3",
    "shot_zone", "shot_prev", "actor_name", "receiver_name",
]
METHODS = {
    "context_3": [()],
    "context_6": [()],
    "movement_3": [("dist", "recent_dist"), ("dist", "recent_dist", "distance_speed")],
    "movement_6": [("dist", "recent_dist"), ("dist", "recent_dist", "distance_speed")],
    "cumulative_3": [("M0_sum",), ("M3_sum",)],
    "cumulative_6": [("M0_sum",), ("M3_sum",)],
    "power_6": [(f"{mode}_power",) for mode in ("M0", "M3")],
    "recovery_6": [(f"{mode}_linear_{tau}",) for mode in ("M0", "M3") for tau in (10, 30, 60)],
    "nonlinear_6": [(f"{mode}_nonlinear_{tau}",) for mode in ("M0", "M3") for tau in (10, 30, 60)],
    "intense_6": [(f"{mode}_linear_30", f"{mode}_intense_30") for mode in ("M0", "M3")],
    "pressure_6": [("dist", "recent_dist", "distance_speed", "dist@pressure"),
                   ("M0_nonlinear_10", "M0_nonlinear_10@pressure"),
                   ("M3_nonlinear_30", "M3_nonlinear_30@pressure")],
    "carry_6": [(f"{mode}_carry_{tau}",) for mode in ("M0", "M3") for tau in (30, 60, 120, 300)],
    "dual_6": [(f"{mode}_linear_{fast}", f"{mode}_carry_{slow}")
               for mode in ("M0", "M3") for fast, slow in ((10, 120), (30, 300))],
}


@dataclass(frozen=True)
class Candidate:
    family: str
    load: tuple
    c: float

    @property
    def details(self):
        return "|".join(self.load)


CANDIDATES = [Candidate(name, features, c) for name, grid in METHODS.items()
              for features in grid for c in CS]


def columns(load):
    names = []
    for key in load:
        if key.endswith("@pressure"):
            names.append(key.split("@")[0] + "_pressure")
        else:
            names.extend([key + "_actor", key + "_receiver"])
    return names


def match_folds(frame, count, seed):
    match = frame[["match_id", "dataset"]].drop_duplicates().sort_values("match_id")
    splitter = StratifiedKFold(count, shuffle=True, random_state=seed)
    for train, test in splitter.split(match, match.dataset):
        in_train = frame.match_id.isin(match.iloc[train].match_id)
        in_test = frame.match_id.isin(match.iloc[test].match_id)
        assert not (in_train & in_test).any() and (in_train | in_test).all()
        yield frame.loc[in_train], frame.loc[in_test]


def numeric_matrices(train, test, names):
    a = train[names].to_numpy(dtype=float)
    b = test[names].to_numpy(dtype=float)
    a_missing = ~np.isfinite(a)
    b_missing = ~np.isfinite(b)
    medians = np.nanmedian(a, axis=0)
    a = np.where(a_missing, medians, a)
    b = np.where(b_missing, medians, b)
    scale = a.std(axis=0)
    scale[scale < 1e-8] = 1.
    a = (a - medians) / scale
    b = (b - medians) / scale
    return csr_matrix(np.column_stack([a, a_missing])), csr_matrix(np.column_stack([b, b_missing]))


def predict_grid(train, test, candidates):
    train_cat = train[CATEGORICAL].astype(str)
    test_cat = test[CATEGORICAL].astype(str)
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=8)
    train_cat = encoder.fit_transform(train_cat)
    test_cat = encoder.transform(test_cat)
    train_num, test_num = numeric_matrices(train, test, NUMERIC)
    base = [hstack([cat, num], format="csr") for cat, num in [(train_cat, train_num), (test_cat, test_num)]]
    last_load = None
    warm_starts = {}
    for candidate in candidates:
        if candidate.load != last_load:
            extras = columns(candidate.load)
            matrices = base
            if extras:
                matrices = [hstack([matrix, values], format="csr") for matrix, values
                            in zip(base, numeric_matrices(train, test, extras))]
            last_load = candidate.load
        cause_model = candidate.family.endswith("_6")
        label = train.cause if cause_model else train.result
        clf = LogisticRegression(C=candidate.c, solver="newton-cg", max_iter=120,
                                 tol=1e-5, warm_start=True)
        warm_start = warm_starts.get((cause_model, candidate.c))
        if warm_start is not None:
            coef, clf.intercept_ = warm_start
            clf.coef_ = np.pad(coef, ((0, 0), (0, matrices[0].shape[1] - coef.shape[1])))
        clf.fit(matrices[0], label)
        if clf.n_iter_.max() >= clf.max_iter:
            raise ValueError(f"Unconverged estimator: {candidate}")
        if not candidate.load:
            warm_starts[(cause_model, candidate.c)] = clf.coef_, clf.intercept_
        p = clf.predict_proba(matrices[1])
        if cause_model:
            cause_prob = np.zeros((len(test), len(CAUSES)))
            cause_prob[:, clf.classes_] = p
            yield candidate, collapse_reasons(cause_prob), cause_prob
        else:
            if not np.array_equal(clf.classes_, np.arange(3)):
                raise ValueError("Training partition is missing a primary outcome")
            yield candidate, p, None


def markov(train, test, probability=None):
    if probability is None:
        table = probabilities_at_order(count_levels(train), (50., 200., 1000.), 3)[0]
        select = table.reshape(4096, 8, 18)[test.state_i, test.action_index]
    else:
        select = probability[test.parity, test.state_i, test.action_index]
    select = select / select.sum(axis=-1, keepdims=True)
    value = np.column_stack([select[:, :16].sum(axis=-1), select[:, 16], select[:, 17]])
    if probability is not None:
        flip = test.hitter.eq("B").to_numpy()
        value[flip, 1:] = value[flip, 1:][:, ::-1]
    return value


ARCHIVED_COEF = (EXPORT / "12_integrated_stamina_refit/results/runs"
                 / "20261104-integrated-cost-fixed-q-refit/coefficients.csv")


def old_fixed_q(train, test):
    # Apply the original coefficients, which were fitted using cross-fitted offsets.
    prior = EXPORT / "05_energy_budget/results/runs/20261014-fixed-q-shot-xpinion0415"
    model = json.loads((prior / "model_shot_development.json").read_text(encoding="utf-8"))
    scale = model["d_star"]
    archive = np.load(EXPORT / "05_energy_budget/results/fatigue_terminal/baseline_train.npz")
    probability = archive["probability"]
    if probability.shape == (2, 4096, 144):
        probability = probability.reshape(2, 4096, 8, 18)

    p = markov(train, test, probability)
    offset = logit(p[:, 1] / (p[:, 1] + p[:, 2]))
    end = p[:, 1:].sum(axis=1)
    table = pd.read_csv(ARCHIVED_COEF, float_precision="round_trip")
    for mode in ("no_fatigue", "M0", "M3"):
        coef = table.loc[table.model.eq(mode)].set_index("shot_type")
        shifts = coef.loc[test.shot_type_standardized].reset_index(drop=True)
        d_h, d_r = [test[f"{mode if mode != 'no_fatigue' else 'M0'}_D_{role}"].to_numpy()
                    for role in ("H", "R")]
        out = p.copy()
        out[:, 1] = end * expit(offset + shifts.a - shifts.beta * d_h / scale + shifts.gamma * d_r / scale)
        out[:, 2] = end - out[:, 1]
        yield "historical_fixed_q_" + mode.lower(), out


def losses(p, y):
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability")
    return -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15))


def tune(train, seed, stage):
    totals = {candidate: [] for candidate in CANDIDATES}
    rows = []
    for fold, (inner_train, inner_eval) in enumerate(match_folds(train, 3, seed), 1):
        y = inner_eval.result.to_numpy()
        for candidate, p, _ in predict_grid(inner_train, inner_eval, CANDIDATES):
            total = losses(p, y).sum()
            totals[candidate].append((total, len(y)))
            rows.append(dict(stage=stage, fold=fold, model=candidate.family, load=candidate.details,
                             C=candidate.c, n=len(y), log_loss=total / len(y)))
    def score(candidate):
        sums, sizes = zip(*totals[candidate])
        return sum(sums) / sum(sizes)
    selected = [min((c for c in CANDIDATES if c.family == family), key=score) for family in METHODS]
    rows.extend(dict(stage=stage, fold="selected", model=c.family, load=c.details, C=c.c,
                     n=len(train), log_loss=score(c)) for c in selected)
    return selected, rows


def prediction_rows(test, scope, model, p, cause_prob, fold):
    y = test.result.to_numpy()
    data = test[KEYS + ["dataset", "split", "cause", "result", "recent_dist_actor", "prior_pressure"]].copy()
    data = data.rename(columns={"split": "published_split"})
    data["scope"] = scope
    data["fold"] = fold
    data["model"] = model
    data[["p_continue", "p_win", "p_loss"]] = p
    data["log_loss"] = losses(p, y)
    data["brier"] = np.square(p - np.eye(3)[y]).sum(axis=1)
    if cause_prob is not None:
        data[["p_" + name for name in CAUSES]] = cause_prob
        data["cause_log_loss"] = losses(cause_prob, test.cause.to_numpy())
    data["p_end"] = p[:, 1:].sum(axis=1)
    data["end"] = y != 0
    return data


def fit_scope(train, test, selected, scope, fold):
    base = prediction_rows(test, scope, "markov", markov(train, test), None, fold)
    return [base, *[prediction_rows(test, scope, candidate.family, p, cause_prob, fold)
                    for candidate, p, cause_prob in predict_grid(train, test, selected)]]


def evaluate_fold(fold, training, evaluation):
    with threadpool_limits(limits=1):
        selected, tuning = tune(training, SEED + fold, f"outer_{fold}")
        predictions = fit_scope(training, evaluation, selected, "nested_dev", fold)
    print(f"Outer fold {fold} complete", flush=True)
    return predictions, tuning


def evaluate_locked(training, test, external):
    with threadpool_limits(limits=1):
        selected, tuning = tune(training, SEED, "locked")
        predictions = fit_scope(training, test, selected, "published_test", 0)
        predictions.extend(fit_scope(training, external, selected, "out_of_scope_matches", 0))
    print("Fixed evaluation cohorts complete", flush=True)
    return predictions, tuning


def summarize(predictions, out):
    group = predictions.groupby(["scope", "model"], sort=True)
    summary = group.agg(n=("log_loss", "size"), matches=("match_id", "nunique"),
                        log_loss=("log_loss", "mean"), brier=("brier", "mean"),
                        cause_log_loss=("cause_log_loss", "mean"),
                        observed_end=("end", "mean"), predicted_end=("p_end", "mean"))
    summary.to_csv(out / "metrics.csv")
    per_match = predictions.groupby(["scope", "model", "match_id"]).agg(
        loss=("log_loss", "sum"), n=("log_loss", "size")).reset_index()
    per_match.to_csv(out / "match_losses.csv", index=False)
    paired = []
    for scope, part in per_match.groupby("scope"):
        wide = part.pivot(index="match_id", columns="model", values="loss")
        sizes = part[part.model.eq("context_6")].set_index("match_id").n.reindex(wide.index).to_numpy()
        rng = np.random.default_rng(SEED)
        draws = rng.integers(len(sizes), size=(10000, len(sizes)))
        for reference in ("context_6", "context_3", "movement_6", "cumulative_6", "recovery_6", "markov"):
            for model in wide.columns:
                if model == reference:
                    continue
                diff = (wide[model] - wide[reference]).to_numpy()
                interval = np.quantile(diff[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975])
                paired.append(dict(scope=scope, model=model, reference=reference,
                                   delta=diff.sum() / sizes.sum(), ci_low=interval[0], ci_high=interval[1],
                                   matches_better=int((diff < 0).sum()), matches=len(sizes)))
    pd.DataFrame(paired).to_csv(out / "paired_intervals.csv", index=False)
    bins = pd.cut(predictions.stroke_no, bins=[3, 8, 16, 30, np.inf], labels=["4-8", "9-16", "17-30", "31+"])
    predictions.assign(strokes=bins).groupby(["scope", "model", "strokes"], observed=True).agg(
        n=("end", "size"), observed_end=("end", "mean"), predicted_end=("p_end", "mean"),
        log_loss=("log_loss", "mean")).to_csv(out / "calibration_by_length.csv")
    predictions.groupby(["scope", "model", "dataset"]).agg(n=("end", "size"), log_loss=("log_loss", "mean"),
        brier=("brier", "mean")).to_csv(out / "by_dataset.csv")
    causes = []
    for (scope, model), rows in group:
        if rows.cause_log_loss.isna().all():
            continue
        for index, name in enumerate(CAUSES):
            indicator = rows.cause.eq(index)
            prob = rows[f"p_{name}"].clip(1e-15, 1 - 1e-15)
            loss = -(indicator * np.log(prob) + (~indicator) * np.log1p(-prob))
            causes.append(dict(scope=scope, model=model, cause=name, count=int(indicator.sum()),
                               observed=indicator.mean(), predicted=prob.mean(), binary_log_loss=loss.mean(),
                               brier=np.square(prob - indicator).mean()))
    pd.DataFrame(causes).to_csv(out / "cause_metrics.csv", index=False)
    diagnostics = []
    for scope, part in predictions[predictions.model.isin(["context_6", "movement_6"])].groupby("scope"):
        base = part[part.model.eq("context_6")].copy()
        # Descriptive within-stratum residuals. Quartiles are computed after prediction.
        base["burden"] = pd.qcut(base.recent_dist_actor, 4, labels=False, duplicates="drop")
        for q, rows in base.groupby("burden"):
            movement = part[part.model.eq("movement_6")].merge(rows[KEYS], on=KEYS, validate="one_to_one")
            for name in ("net_loss", "out_loss"):
                observed = rows.cause.eq(CAUSES.index(name)).mean()
                diagnostics.append(dict(scope=scope, recent_distance_quartile=q+1, cause=name,
                                        n=len(rows), observed=observed,
                                        context=rows[f"p_{name}"].mean(), movement=movement[f"p_{name}"].mean()))
    pd.DataFrame(diagnostics).to_csv(out / "observed_by_recent_distance.csv", index=False)


def run(run_id, legacy_fps=False, historical_only=False, workers=4):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,90}", run_id):
        raise ValueError("Invalid run identifier")
    out = ROOT / "14_stamina_policy_integration/results/runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    frame, audit, hashes = load_events(legacy_fps=legacy_fps)
    dev = frame.loc[frame.split.isin(["train", "validation"])]
    test = frame.loc[frame.split.eq("test")]
    external = frame.loc[frame.split.eq("external")]
    historical_train = frame.loc[frame.split.eq("train")]
    results, grid, splits = [], [], []
    if not historical_only:
        source_columns = list(dict.fromkeys(KEYS + CATEGORICAL + NUMERIC + [
            "split", "cause", "result", "state_i", "parity", "action_index", "event_index", "hitter", "terminal",
        ] + ["recent_dist_actor"] + [name for candidate in CANDIDATES for name in columns(candidate.load)]))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            jobs = []
            for fold, (outer_train, outer_eval) in enumerate(match_folds(dev, 5, SEED), 1):
                jobs.append(executor.submit(evaluate_fold, fold, outer_train[source_columns], outer_eval[source_columns]))
                splits.append(outer_eval[["match_id", "dataset", "split"]].drop_duplicates().assign(outer_fold=fold))
            jobs.append(executor.submit(evaluate_locked, dev[source_columns], test[source_columns],
                                        external[source_columns]))
            print(f"Running five outer folds and one locked evaluation with {workers} workers", flush=True)
            for job in jobs:
                predictions, tuning = job.result()
                results.extend(predictions)
                grid.extend(tuning)
        pd.DataFrame(grid).to_csv(out / "selection.csv", index=False)
        pd.concat(splits).to_csv(out / "outer_folds.csv", index=False)
    if legacy_fps:
        hashes[str(ARCHIVED_COEF.relative_to(ROOT))] = sha(ARCHIVED_COEF)
        for model, p in old_fixed_q(historical_train, test):
            results.append(prediction_rows(test, "published_test", model, p, None, 0))
    if not results:
        raise ValueError("Historical replay requires the published frame convention")
    predictions = pd.concat(results, ignore_index=True)
    predictions.to_csv(out / "predictions.csv.gz", index=False)
    if not historical_only:
        summarize(predictions, out)
    else:
        predictions.groupby("model").log_loss.agg(["size", "mean"]).to_csv(out / "metrics.csv")
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    for file in [Path(__file__), Path(__file__).with_name("features.py")]:
        hashes[str(file.relative_to(ROOT))] = sha(file)
    if legacy_fps:
        for rel in ["05_energy_budget/results/fatigue_terminal/baseline_train.npz",
                    "05_energy_budget/results/runs/20261014-fixed-q-shot-xpinion0415/model_shot_development.json"]:
            hashes[str((EXPORT / rel).relative_to(ROOT))] = sha(EXPORT / rel)
    metadata = dict(run_id=run_id, seed=SEED, legacy_fps=legacy_fps, historical_only=historical_only,
                    python=sys.version, sklearn=sklearn.__version__, scipy=scipy.__version__,
                    numpy=np.__version__, pandas=pd.__version__, inputs=hashes,
                    outputs={p.name: sha(p) for p in sorted(out.iterdir())})
    (out / "RUN.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--legacy-fps", action="store_true")
    parser.add_argument("--historical-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.run_id, args.legacy_fps, args.historical_only, args.workers)
