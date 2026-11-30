"""Compare the legacy and movement models on the same 816 terminal contacts."""
import argparse

import numpy as np
import pandas as pd

from features import EXPORT, KEYS, sha
from run import SEED


def compare():
    topic = EXPORT / "14_stamina_policy_integration"
    archive = (EXPORT / "12_integrated_stamina_refit/results/runs"
               / "20261104-integrated-cost-fixed-q-refit")
    paths = [archive / "conditional_predictions.parquet", archive / "pre_shot_load.parquet",
             topic / "results/runs/20261201-prior-movement-abcd/predictions.parquet"]
    old = pd.read_parquet(paths[0])
    keys = pd.read_parquet(paths[1], columns=KEYS + ["source_stroke_key"])
    test = old.loc[old.split.eq("test")].merge(keys, on=["match_id", "source_stroke_key"],
                                              validate="one_to_one")
    assert len(test) == 816 and test.match_id.nunique() == 15
    y = test.y.eq(1).to_numpy()
    shots = old.loc[old.split.eq("train")].groupby("shot_type").y.mean()
    expected = {"shot_frequency": test.shot_type.map(shots), "fixed_q_intercept": test.rho_no_fatigue,
                "M0": test.rho_M0, "M3": test.rho_M3, "constant_half": .5}
    data = pd.read_parquet(paths[2])
    for model in ("A", "B"):
        rows = data.loc[data.scope.eq("published_test") & data.model.eq(model) & data.result.ne(0)]
        joined = test[KEYS + ["y", "shot_type"]].merge(rows, on=KEYS, validate="one_to_one")
        assert len(joined) == len(rows) == len(test)
        assert joined.y.eq(joined.result.eq(1)).all() and joined.shot_type_x.eq(joined.shot_type_y).all()
        expected[model] = joined.p_win / (joined.p_win + joined.p_loss)
    loss = pd.DataFrame({m: -np.log(np.where(y, p, 1 - p)) for m, p in expected.items()})
    groups = loss.assign(match_id=test.match_id).groupby("match_id")
    totals = groups.sum()
    n = groups.size().to_numpy()
    sampled = np.random.default_rng(SEED).integers(len(n), size=(10000, len(n)))
    result = []
    for model in expected:
        delta = (totals.B - totals[model]).to_numpy()
        low, high = np.quantile(delta[sampled].sum(axis=1) / n[sampled].sum(axis=1), [.025, .975])
        result.append(dict(model=model, n=len(test), matches=len(n), log_loss=loss[model].mean(),
                           difference_B_minus_model=delta.sum() / n.sum(), ci_low=low, ci_high=high,
                           B_better_matches=int((delta < 0).sum())))
    return pd.DataFrame(result), [{"path": str(p.relative_to(EXPORT)), "sha256": sha(p)} for p in paths]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    table, _ = compare()
    table.to_csv(parser.parse_args().output, index=False)
