"""Prepare and assess one registered external BadmintonDB test without enlarging its scope."""

from itertools import combinations
from math import comb, factorial

import numpy as np
import pandas as pd

from tournament_features import ACTIONS, KEYS

FRESH_IDS = (
    "2018-27-2R16", "2018-38-5F", "2019-04-3QF", "2019-15-5F",
    "2019-30-3QF", "2019-38-5F", "2019-43-3QF", "2019-50-5F",
)
FRESH_UPPER = .999951171875
ORIGINAL_LABEL_SHA256 = "54c1a5f32bc6e836746d5b0d0ce4e7eee6b39ccccee70ee0f53661a04d6b9fbe"
ORIGINAL_PREDICTOR_SHA256 = "9e5fdef9b868d8fc4caaba717cec861ba1d20cb926221eb619b1a652dd38cc77"


def load_columns(path, columns):
    return pd.read_parquet(path, columns=list(columns), filters=[("match_id", "in", list(FRESH_IDS))])


def verify_tables(labels, predictors):
    """Open contact keys only. The score event column remains sealed."""
    known = load_columns(labels, KEYS)
    past = load_columns(predictors, KEYS)
    for name, frame in (("labels", known), ("predictors", past)):
        if set(frame.match_id) != set(FRESH_IDS) or frame.duplicated(KEYS).any():
            raise ValueError(f"The registered external {name} keys are missing or duplicated")
    joined = past.merge(known, how="inner", on=KEYS, validate="one_to_one")
    if len(joined) != len(known):
        raise ValueError("Every registered scoring key needs matching predictor chronology")
    return {
        "ordered_match_ids": list(FRESH_IDS),
        "scorable_rows": {key: int(count) for key, count in known.match_id.value_counts(sort=False).items()},
        "predictor_rows": {key: int(count) for key, count in past.match_id.value_counts(sort=False).items()},
        "event_column_read": False,
    }


def join_confirmed_labels(labels, predictor):
    """The caller must verify the positive development gate and sealed source hashes first."""
    x = load_columns(predictor, ACTIONS)
    y = load_columns(labels, (*KEYS, "event"))
    if set(y.match_id) != set(FRESH_IDS) or not y.event.isin(("L0", "W1", "C2")).all():
        raise ValueError("Unexpected scope or event values in the approved held-out label file")
    source = x.merge(y, how="left", on=KEYS, validate="one_to_one")
    if source.event.notna().sum() != len(y):
        raise ValueError("External labels must match the verified actor/contact timeline")
    return source.assign(score_eligible=source.event.notna(), split="external")


def exact_cluster_bounds(sums, sizes, upper):
    """Enumerate the multinomial distribution of pooled paired losses over whole editions."""
    sums, sizes = np.asarray(sums), np.asarray(sizes)
    n = len(sums)
    if n < 2 or n > 8 or sizes.shape != (n,) or (sizes <= 0).any():
        raise ValueError("Exact fresh comparison needs between two and eight nonempty tournament editions")
    contributions = np.empty(comb(2 * n - 1, n - 1))
    weights = np.empty(len(contributions), dtype=np.int64)
    for i, breaks in enumerate(combinations(range(1, 2 * n), n - 1)):
        counts = np.diff((0, *breaks, 2 * n)) - 1
        contributions[i] = (counts @ sums) / (counts @ sizes)
        weight = factorial(n)
        for count in counts:
            weight //= factorial(count)
        weights[i] = weight
    order = np.argsort(contributions)
    cumulative = np.cumsum(weights[order])
    if cumulative[-1] != n ** n:
        raise ValueError("Invalid exact multinomial bootstrap enumeration")
    quantiles = np.searchsorted(cumulative, np.asarray([1. - upper, upper]) * cumulative[-1], side="left")
    return contributions[order[quantiles]].tolist()
