"""Compare actions at identical initial states and budgets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analyze_rallies import MODELS, OPPONENTS, POLICIES, SHOTS, FAMILIES, ACTIONS, save_csv


def read_initial_actions(root, model, condition):
    path = root / model / f"condition_{condition:03d}" / "shots.parquet"
    table = pq.read_table(path, filters=[("stroke_no", "=", 4)],
                          columns=["policy", "rally_index", "actor_is_our", "shot_type", "target_zone",
                                   "state_before", "budget_a_before", "budget_b_before"])
    counts = len(table) // len(POLICIES)
    policy = table["policy"].to_pylist()
    assert all(policy[i*counts:(i+1)*counts] == [label] * counts for i, label in enumerate(POLICIES))
    assert table["actor_is_our"].to_numpy().all()
    assert (table["rally_index"].to_numpy().reshape(len(POLICIES), counts) == np.arange(counts)).all()
    starts = []
    for col in ("state_before", "budget_a_before", "budget_b_before"):
        values = table[col].to_numpy().reshape(len(POLICIES), counts)
        assert (values == values[0]).all()
        starts.append(values[0])
    shot = pd.Categorical(table["shot_type"].to_pylist(), categories=SHOTS).codes.astype(np.int16)
    zone = table["target_zone"].to_numpy()
    assert (shot >= 0).all() and ((zone >= 1) & (zone <= 16)).all()
    action = (shot * 16 + zone - 1).reshape(len(POLICIES), counts)
    return starts, action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regular", required=True, type=Path)
    parser.add_argument("--axelsen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    roots = (args.regular, args.axelsen)
    switches, shares = [], []
    for model in MODELS:
        for condition in range(32):
            base, matchup = (read_initial_actions(path, model, condition) for path in roots)
            assert all(np.array_equal(a, b) for a, b in zip(base[0], matchup[0], strict=True))
            for index, group in enumerate((slice(0, 1), slice(1, None))):
                reg, ax = base[1][group], matchup[1][group]
                switches.append(dict(
                    model=model, condition=condition, comparison="axelsen_vs_regular", family=FAMILIES[index],
                    opponent="both", starts=reg.size, changed_action=(ax != reg).sum(),
                    changed_shot_type=(ax // 16 != reg // 16).sum(),
                    changed_target_zone=(ax % 16 != reg % 16).sum(),
                ))
                for opponent, actions in zip(OPPONENTS, (reg, ax), strict=True):
                    histogram = np.bincount(actions.ravel(), minlength=ACTIONS)
                    for action, count in enumerate(histogram):
                        shares.append(dict(
                            model=model, condition=condition, opponent=opponent, family=FAMILIES[index],
                            shot_type=SHOTS[action // 16], target_zone=action % 16 + 1, count=count,
                        ))
            for opponent, (_, actions) in zip(OPPONENTS, (base, matchup), strict=True):
                bellman, cql = actions[0], actions[1:]
                switches.append(dict(
                    model=model, condition=condition, comparison="bellman_vs_cql", family="both",
                    opponent=opponent, starts=cql.size, changed_action=(bellman != cql).sum(),
                    changed_shot_type=(bellman // 16 != cql // 16).sum(),
                    changed_target_zone=(bellman % 16 != cql % 16).sum(),
                ))
        print(f"{model}: exact starting states and budgets verified for both comparisons", flush=True)
    switches = pd.DataFrame(switches)
    by_model = switches.groupby(["model", "comparison", "family", "opponent"], as_index=False)[
        ["starts", "changed_action", "changed_shot_type", "changed_target_zone"]
    ].sum()
    for item in ("changed_action", "changed_shot_type", "changed_target_zone"):
        by_model[f"{item}_pct"] = 100 * by_model[item] / by_model["starts"]
    save_csv(switches, args.output / "exact_initial_shot_by_condition.csv")
    save_csv(by_model, args.output / "exact_initial_shot_overview.csv")
    pd.DataFrame(shares).to_parquet(args.output / "exact_initial_shot_distribution.parquet", index=False)


if __name__ == "__main__":
    main()
