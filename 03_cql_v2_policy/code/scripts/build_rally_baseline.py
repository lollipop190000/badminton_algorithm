"""Aggregate paired regular-opponent and Axelsen simulation archives."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


MODELS = ("M0", "M3")
POLICIES = ("energy", *(f"cql_seed{seed}" for seed in range(42, 47)))
SHOTS = ("high_clear", "under_clear", "drop", "smash", "drive", "push", "hairpin", "defensive_shot")
SIDES = ("opponent", "our")
RALLY_FIELDS = ("policy", "rally_index", "initial_state", "initial_parity", "initial_budget_a", "initial_budget_b",
                "outcome_A", "terminal_event", "steps", "cost_a", "cost_b")
SHOT_FIELDS = ("policy", "actor_is_our", "shot_type", "target_zone", "terminal_event")
TOTALS = ("rallies", "wins", "losses", "draws", "strokes", "our_cost", "opponent_cost",
          "errors", "winners", "our_exhausted_only", "opponent_exhausted_only", "both_exhausted")


def load_run(folder):
    return json.loads((folder / "RUN.json").read_text(encoding="utf-8"))


def read_columns(path, fields, choices):
    table = pq.read_table(path, columns=list(fields))
    data = {}
    for name in fields:
        column = table[name]
        if column.null_count:
            raise ValueError(f"Missing values in {path}: {name}")
        if name in choices:
            column = pc.index_in(column, value_set=pa.array(choices[name]))
            if column.null_count:
                raise ValueError(f"Unexpected labels in {path}: {name}")
        data[name] = column.to_numpy()
    return data


def rally_stats(data, contract, condition, model, opponent, n):
    keys = data["policy"].astype(np.int64) * n + data["rally_index"]
    if (not np.array_equal(np.sort(keys), np.arange(len(POLICIES) * n))
            or not np.all(data["initial_parity"] == contract["parity"])
            or not np.all(data["initial_budget_a"] == contract["a"])
            or not np.all(data["initial_budget_b"] == contract["b"])
            or not np.isin(data["outcome_A"], (0, .5, 1)).all()
            or not np.isin(data["terminal_event"], (1, 2, 3, 4, 5)).all()
            or not np.all(data["steps"] > 0)):
        raise ValueError(f"Inconsistent rally records: {opponent}, {model}, {condition}")
    order = np.argsort(keys)
    ordered = {name: values[order].reshape(len(POLICIES), n) for name, values in data.items()}
    rows = []
    outcomes = ordered["outcome_A"] if contract["parity"] else 1 - ordered["outcome_A"]
    own, other = ("a", "b") if contract["parity"] else ("b", "a")
    ends = (3, 4) if contract["parity"] else (4, 3)
    for index, policy in enumerate(POLICIES):
        result = outcomes[index]
        length = ordered["steps"][index]
        events = ordered["terminal_event"][index]
        rows.append(dict(
            opponent=opponent, model=model, condition=condition, policy=policy,
            initial_side=own.upper(),
            our_initial_budget=contract[own], opponent_initial_budget=contract[other],
            rallies=n, wins=(result == 1).sum(), losses=(result == 0).sum(), draws=(result == .5).sum(),
            strokes=length.sum(), median_strokes=np.median(length), p90_strokes=np.quantile(length, .9),
            our_cost=ordered[f"cost_{own}"][index].sum(), opponent_cost=ordered[f"cost_{other}"][index].sum(),
            errors=(events == 1).sum(), winners=(events == 2).sum(),
            our_exhausted_only=(events == ends[0]).sum(), opponent_exhausted_only=(events == ends[1]).sum(),
            both_exhausted=(events == 5).sum(),
        ))
    return rows, ordered["initial_state"], outcomes


def add_shots(data, model, opponent, condition, rally_rows):
    codes = (data["policy"].astype(np.int64), data["actor_is_our"].astype(np.int64),
             data["shot_type"], data["target_zone"].astype(np.int64) - 1, data["terminal_event"])
    shape = (len(POLICIES), len(SIDES), len(SHOTS), 16, 6)
    counts = np.bincount(np.ravel_multi_index(codes, shape), minlength=np.prod(shape)).reshape(shape)
    if not np.array_equal(counts.sum(axis=(1, 2, 3, 4)), [row["strokes"] for row in rally_rows]):
        raise ValueError(f"Stroke counts differ from rally lengths: {opponent}, {model}, {condition}")
    if not np.array_equal(counts[..., 1:].sum(axis=(1, 2, 3, 4)), [row["rallies"] for row in rally_rows]):
        raise ValueError(f"Final-stroke counts differ from rallies: {opponent}, {model}, {condition}")
    for policy, side, shot, zone in np.argwhere(counts.sum(axis=-1)):
        events = counts[policy, side, shot, zone]
        yield dict(opponent=opponent, model=model, condition=condition, policy=POLICIES[policy],
                   actor=SIDES[side], shot_type=SHOTS[shot], target_zone=zone + 1,
                   strokes=events.sum(), continues=events[0], error=events[1], winner=events[2],
                   exhaustion=events[3:].sum())


def add_rates(data):
    data = data.copy()
    n = data["rallies"]
    data["win_pct"] = 100 * data["wins"] / n
    data["draw_pct"] = 100 * data["draws"] / n
    data["win_value_pct"] = data["win_pct"] + .5 * data["draw_pct"]
    data["mean_simulated_strokes"] = data["strokes"] / n
    for name in ("our_cost", "opponent_cost"):
        data[f"mean_{name}"] = data[name] / n
    for name in ("errors", "winners", "our_exhausted_only", "opponent_exhausted_only", "both_exhausted"):
        data[f"{name}_pct"] = 100 * data[name] / n
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regular", type=Path, required=True, help="Directory containing M0 and M3")
    parser.add_argument("--axelsen", type=Path, required=True, help="Directory containing M0 and M3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    sources = {"regular": args.regular, "axelsen": args.axelsen}
    rallies, shots, pairs = [], [], []
    for model in MODELS:
        runs = {name: load_run(root / model) for name, root in sources.items()}
        reference = runs["regular"]
        other = runs["axelsen"]
        n = reference["samples"]
        if (any(reference[key] != other[key] for key in ("seed", "samples", "policies", "training_sha256"))
                or tuple(reference["policies"]) != POLICIES
                or not all(len(run["results"]) == 32 for run in runs.values())):
            raise ValueError(f"Runs cannot be paired: {model}")
        for condition in range(32):
            aligned = {}
            contract = reference["results"][condition]["initial_condition"]
            for opponent, root in sources.items():
                receipt = runs[opponent]["results"][condition]
                if receipt["condition"] != condition or receipt["initial_condition"] != contract:
                    raise ValueError(f"Different conditions: {model}, {condition}")
                folder = root / model / f"condition_{condition:03d}"
                data = read_columns(folder / "rallies.parquet", RALLY_FIELDS, {"policy": POLICIES})
                rows, initial, outcomes = rally_stats(data, contract, condition, model, opponent, n)
                rallies.extend(rows)
                aligned[opponent] = initial, outcomes
                data = read_columns(folder / "shots.parquet", SHOT_FIELDS, {"policy": POLICIES, "shot_type": SHOTS})
                shots.extend(add_shots(data, model, opponent, condition, rows))
            initial, regular = aligned["regular"]
            ax_initial, axelsen = aligned["axelsen"]
            if not np.array_equal(initial, ax_initial):
                raise ValueError(f"Starting states differ: {model}, {condition}")
            for i, policy in enumerate(POLICIES):
                reg, ax = regular[i], axelsen[i]
                pairs.append(dict(
                    model=model, condition=condition, policy=policy, paired_rallies=n,
                    regular_wins=(reg == 1).sum(), axelsen_wins=(ax == 1).sum(),
                    axelsen_win_delta_pp=100 * ((ax == 1).mean() - (reg == 1).mean()),
                    axelsen_win_value_delta_pp=100 * (ax - reg).mean(),
                    paired_score_higher_axelsen=(ax > reg).sum(), paired_score_lower_axelsen=(ax < reg).sum(),
                    paired_score_tied=(ax == reg).sum(),
                ))
        print(f"{model}: verified and aggregated 32 paired conditions", flush=True)

    rally_table = pd.DataFrame(rallies)
    shots_table = pd.DataFrame(shots)
    groups = ["opponent", "model", "policy_family"]
    rally_table["policy_family"] = np.where(rally_table["policy"] == "energy", "Bellman", "CQL")
    shots_table["policy_family"] = np.where(shots_table["policy"] == "energy", "Bellman", "CQL")
    overview = add_rates(rally_table.groupby(groups, as_index=False)[list(TOTALS)].sum())
    shot_mix = shots_table.groupby([*groups, "actor", "shot_type"], as_index=False)[
        ["strokes", "continues", "error", "winner", "exhaustion"]
    ].sum()
    shot_mix["shot_share_pct"] = 100 * shot_mix["strokes"] / shot_mix.groupby([*groups, "actor"])["strokes"].transform("sum")

    add_rates(rally_table).to_csv(output / "rally_by_condition.csv", index=False, float_format="%.8f")
    pd.DataFrame(pairs).to_csv(output / "paired_opponents_by_condition.csv", index=False, float_format="%.8f")
    overview.to_csv(output / "overview.csv", index=False, float_format="%.8f")
    shot_mix.to_csv(output / "shot_mix.csv", index=False, float_format="%.8f")
    shots_table.to_parquet(output / "shot_zone_by_condition.parquet", index=False)
    print(overview[groups + ["rallies", "strokes", "win_pct", "win_value_pct", "mean_simulated_strokes",
                              "our_exhausted_only_pct", "opponent_exhausted_only_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
