"""Join one-response-per-receipt statistics from the held-out and simulated cohorts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.rare_response_figures import render


KEYS = ["model","cohort","policy","strength","incoming","response"]
EXPECTED = {"baseline","cql",*(f"{p}_{s}" for p in ("zone","incoming") for s in ("low","middle","high"))}


def key(row):
    if row.policy=="cql53":
        return "cql"
    if row.policy in ("actual","baseline"):
        return row.policy
    return f"{row.policy}_{row.strength}"


def collect(run, include_simulation=True):
    logged = pd.read_csv(run/"cql_observed_pairs.csv",keep_default_na=False,na_values=[""])
    for name in ("model","cohort","policy","strength","incoming","response"):
        if logged[name].isna().any():
            raise ValueError(f"Incomplete observed {name}")
    logged["cohort"] = logged.cohort.map({"model_p50":"test_receipts","common_cost_p50":"test_common_receipts"})
    if logged.cohort.isna().any():
        raise ValueError("An unexpected observed cohort was returned")
    actual_rows = logged.loc[logged.policy.eq("baseline")].assign(policy="actual",strength="none")
    actual = actual_rows[KEYS].assign(count=actual_rows.observed_count,denominator=actual_rows.receipts_of_incoming,
        n_seeds=1,rate=actual_rows.actual_rate, pooled_rate=actual_rows.actual_rate)
    predictions = logged[KEYS].assign(count=logged.predicted_count_across_policies,
        denominator=logged.receipts_of_incoming*logged.n_policies,n_seeds=logged.n_policies,
        rate=logged.predicted_rate,pooled_rate=logged.predicted_rate)
    frames = [actual,predictions]
    if include_simulation:
        data = pd.read_csv(run/"rare_sim_pairs.csv").rename(columns={"rate":"pooled_rate"})
        data["cohort"] = data.cohort.map({"simulated_first_focal":"simulation_fourth",
                                        "simulated_all_focal":"simulation_all"})
        if data.cohort.isna().any():
            raise ValueError("An unexpected simulation cohort was returned")
        data = data.rename(columns={"seed_mean_rate":"rate"})
        frames.append(data[[*KEYS,"count","denominator","n_seeds","rate","pooled_rate","seed_min_rate","seed_max_rate"]])
    combined = pd.concat(frames,ignore_index=True)
    combined["policy_key"] = combined.apply(key,axis=1)
    if combined.duplicated(["model","cohort","policy_key","incoming","response"]).any():
        raise ValueError("Duplicate policy-by-pair rows")
    for (model, cohort), rows in combined.groupby(["model","cohort"]):
        expected = EXPECTED|{"actual"} if cohort.startswith("test") else EXPECTED
        counts = rows.groupby("policy_key").size()
        if set(counts.index)!=expected or not counts.eq(64).all():
            raise ValueError(f"Missing policy comparisons for {model}/{cohort}")
        by_incoming = rows.groupby(["policy_key","incoming"])
        if (not by_incoming.denominator.nunique().eq(1).all()
                or not by_incoming["count"].sum().eq(by_incoming.denominator.first()).all()):
            raise ValueError(f"Denominators disagree with a response sum for {model}/{cohort}")
        rates = by_incoming.rate.sum(min_count=1).dropna()
        np.testing.assert_allclose(rates,1.,rtol=0,atol=2e-12)
        if cohort in ("test_receipts","test_common_receipts","simulation_fourth"):
            rows = rows.assign(per_seed=rows.denominator/rows.n_seeds)
            if not rows.groupby("incoming").per_seed.nunique().eq(1).all():
                raise ValueError(f"Policies did not share the expected incoming denominators for {model}/{cohort}")
    training = pd.read_csv(run/"train_response_pairs.csv")
    flags = training[["incoming","response","rare","unobserved","observed_count","denominator"]].rename(
        columns={"observed_count":"train_count","denominator":"train_denominator"})
    result = combined.merge(flags,on=["incoming","response"],how="left",validate="many_to_one")
    if result.rare.isna().any():
        raise ValueError("A comparison pair has no training evidence")
    return result.sort_values(["cohort","model","incoming","response","policy_key"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--only-observed",action="store_true")
    args = parser.parse_args()
    table = collect(args.run,not args.only_observed)
    table.to_csv(args.run/"response_comparison.csv",index=False,lineterminator="\n")
    render(args.run)


if __name__ == "__main__":
    main()
