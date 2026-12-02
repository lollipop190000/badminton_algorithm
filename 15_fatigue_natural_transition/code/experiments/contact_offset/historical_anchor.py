"""Cross-fit the original 16-zone estimator on its entire archived training cohort."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
TOPIC = HERE.parents[2]
sys.path.insert(0, str(TOPIC / "code/src"))
from natural_transition import CAT, KEYS, MERGED, RALLY, build_estimator  # noqa: E402

ARCHIVE = TOPIC / "results/runs/20261201-natural-v3"
PROBS = ["p_L", "p_W", "p_C"]


def original_train():
    pred = pd.read_parquet(ARCHIVE / "predictions.parquet", filters=[("model", "==", "F0"), ("split", "==", "train")],
                           columns=[*KEYS, "shot_type_standardized", "event", *PROBS])
    contacts = pd.read_csv(MERGED, usecols=[*KEYS, "shot_target_zone"]).sort_values(KEYS)
    by_rally = contacts.groupby(RALLY, sort=False).shot_target_zone
    for lag in (1, 2, 3):
        contacts[f"z{4-lag}"] = by_rally.shift(lag).fillna(0).astype(int).astype(str)
    joined = pred.merge(contacts.drop(columns="shot_target_zone"), on=KEYS, how="left", validate="one_to_one")
    if (len(joined) != 30459 or joined.match_id.nunique() != 62 or joined[CAT].isna().any(axis=None)
            or not joined[CAT[1:]].astype(int).isin(range(1, 17)).all(axis=None)):
        raise ValueError("Original F0 training support or incoming zone history changed")
    return joined.sort_values(KEYS).reset_index(drop=True)


def crossfit_original_f0(targets, folds):
    """Fit the actual R&E estimator anew in each training fold. Test uses the saved original probabilities."""
    original = original_train()
    group_folds = original.match_id.map(folds)
    if group_folds.isna().any() or group_folds.nunique() != 5:
        raise ValueError("Incomplete historical match folds")
    probabilities = np.empty((len(original), 3))
    with threadpool_limits(limits=1):
        base = build_estimator([], 1.0).fit(original[CAT], original.event)
        delta = np.max(abs(base.predict_proba(original[CAT]) - original[PROBS].to_numpy()))
        # Coefficients may differ slightly across BLAS/Python builds. The test anchor itself is read verbatim.
        if delta > 3e-5:
            raise ValueError(f"Failed to reproduce the original full-training F0: {delta}")
        for fold in sorted(group_folds.unique()):
            held = group_folds.eq(fold)
            estimator = build_estimator([], 1.0).fit(original.loc[~held, CAT], original.loc[~held, "event"])
            probabilities[held] = estimator.predict_proba(original.loc[held, CAT])
    lookup = original[KEYS].copy()
    lookup[PROBS] = probabilities
    aligned = targets[KEYS].merge(lookup, on=KEYS, how="left", validate="one_to_one")
    if aligned[PROBS].isna().any(axis=None):
        raise ValueError("A residual training row has no out-of-match F0 probability")
    return aligned[PROBS].to_numpy(), float(delta)
