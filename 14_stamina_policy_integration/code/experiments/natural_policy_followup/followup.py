"""Evaluate frozen shot-only policies and price their expected movement and swing costs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
EXPORT = ROOT
DATA = Path(os.environ.get("BADMINTON_DATA_ROOT", ROOT / ".runtime")).resolve()
OUT = ROOT / ".runtime/outputs/natural_policy_followup/runs"
COMMIT = "086b07b39b94c5b2858cecacf5eb7a0495c9f604"
TOPIC = Path(os.environ.get("BADMINTON_PR24_TOPIC", ROOT / ".runtime/pr24/15_fatigue_natural_transition")).resolve()
ARCHIVE = TOPIC / "results/runs/20261201-natural-v3"
MERGED = EXPORT / "01_data_16zone/results/processed/merged_elite_QF_SF_F.csv"
ENERGY = EXPORT / "11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon"
LOAD = ROOT / "14_stamina_policy_integration/results/runs/20261201-prior-movement-time-windows"
KEYS = ["match_id", "set_id", "rally_id", "stroke_no"]
SEED = 20261201
WEIGHTS = (0., .00005, .0001, .0002, .0005, .001)
BOOTSTRAP = 10_000


def action_values(kernel, value, next_states):
    event, receive = kernel["event"], kernel["receive"]
    return np.stack([
        event[:, :, 1 - role] + event[:, :, 2] * np.einsum(
            "sak,sk->sa", receive, value[1 - role, next_states]
        )
        for role in (0, 1)
    ])


def step_cost_rewards(kernel, total, swing):
    swing_by_role = np.eye(2)[:, :, None, None] * swing[None, None, None, :]
    movement = kernel["event"][None, None, :, :, 2] * np.einsum(
        "sak,rpsak->rpsa", kernel["receive"], total - swing_by_role[..., None]
    )
    return movement + swing_by_role, movement


def match_interval(frame, column):
    values = frame.dropna(subset=[column]).groupby("match_id")[column].agg(["sum", "size"])
    count = len(values)
    if not count:
        return dict(n=0, matches=0, mean=np.nan, ci_low=np.nan, ci_high=np.nan,
                    positive_matches=0, negative_matches=0)
    n = values["size"].to_numpy()
    totals = values["sum"].to_numpy()
    draws = np.random.default_rng(SEED).integers(0, count, (BOOTSTRAP, count))
    lo, hi = np.quantile(totals[draws].sum(axis=1) / n[draws].sum(axis=1), [.025, .975])
    return dict(n=int(n.sum()), matches=count, mean=totals.sum() / n.sum(),
                ci_low=lo, ci_high=hi, positive_matches=int((totals > 1e-12).sum()),
                negative_matches=int((totals < -1e-12).sum()))


def policy_data():
    cols = KEYS + ["hitter", "shot_target_zone"]
    raw = pd.read_csv(MERGED, usecols=cols).sort_values(KEYS)
    by_rally = raw.groupby(KEYS[:-1], sort=False).shot_target_zone
    z1, z2, z3 = [by_rally.shift(lag) for lag in (3, 2, 1)]
    raw["state"] = (z1 - 1) * 256 + (z2 - 1) * 16 + z3 - 1
    labels = pd.read_parquet(ARCHIVE / "predictions.parquet")
    rows = raw.merge(labels.loc[labels.model.eq("F0"), KEYS + [
        "split", "event", "shot_type_standardized"
    ]], on=KEYS, validate="one_to_one")
    invalid = rows.loc[rows.event.eq(2) & ~rows.shot_target_zone.between(1, 16), "rally_id"]
    rows = rows.loc[~rows.rally_id.isin(invalid)].copy()
    rows["state"] = rows.state.astype(int)
    rows["role"] = rows.hitter.map({"A": 0, "B": 1})
    return rows.loc[rows.split.eq("train")], rows.loc[rows.split.eq("test")]


def load_costs(mode, shots, nstates):
    cols = ["i", "r", "s", "player", "next_zone", "C_total_J_per_kg"]
    table = pd.read_parquet(ENERGY / f"C_{mode}_v2.parquet", columns=cols)
    table = table.loc[table.s.isin(shots)]
    keys = cols[:-1]
    shape = (2, 2, nstates, len(shots), 16)
    if len(table) != np.prod(shape) or table.duplicated(keys).any():
        raise ValueError(f"Incomplete or nonunique {mode} shot/zone cost table")
    action = table.s.map({shot: i for i, shot in enumerate(shots)})
    indices = [1 - table.r, table.player.map({"A": 0, "B": 1}), table.i, action, table.next_zone - 1]
    cost = np.full(shape, np.nan)
    cost[tuple(series.to_numpy(int) for series in indices)] = table.C_total_J_per_kg
    swing = pd.read_csv(ENERGY / "shot_costs.csv").set_index("s").C_shot_J_per_kg.reindex(shots)
    if not np.isfinite(cost).all() or not np.isfinite(swing).all():
        raise ValueError(f"Nonfinite {mode} costs")
    return cost, swing.to_numpy()


def compare_policy(solve, next_states, kernel, cohort, bellman, greedy, opponent, counts, min_support):
    first = cohort.drop_duplicates("rally_id").copy()
    a_turn = cohort.loc[cohort.role.eq(0)].copy()
    sv = first.state.to_numpy()
    role = first.role.to_numpy()
    bellman_v, _, _ = solve(kernel, opponent, kernel["support"], policy=bellman)
    greedy_v, _, _ = solve(kernel, opponent, kernel["support"], policy=greedy)
    q = action_values(kernel, greedy_v, next_states)
    first["bellman_p_win"] = bellman_v[role, sv]
    first["greedy_p_win"] = greedy_v[role, sv]
    first["policy_delta"] = first.bellman_p_win - first.greedy_p_win
    for target in (first, a_turn):
        s = target.state.to_numpy()
        b, g = bellman[s].argmax(axis=1), greedy[s].argmax(axis=1)
        target["bellman_shot"] = np.where(target.role.eq(0), np.asarray(kernel["shots"])[b], "")
        target["greedy_shot"] = np.where(target.role.eq(0), np.asarray(kernel["shots"])[g], "")
        target["disagreement"] = (b != g) & target.role.eq(0)
        target["bellman_train_count"] = counts[s, b]
        target["greedy_train_count"] = counts[s, g]
        target["both_exact_supported"] = (
            (counts[s, b] >= min_support) & (counts[s, g] >= min_support) & target.role.eq(0)
        )
        target["first_action_delta"] = np.where(target.role.eq(0), q[0, s, b] - q[0, s, g], 0.)
    return first, a_turn


def analyze_cost(solve, train_kernel, test_envs, opponent, bellman, greedy, starts):
    role, start = starts.role.to_numpy(), starts.state.to_numpy()
    s = train_kernel["support"]
    summaries = []
    match_results = []
    for mode in ("M0", "M3"):
        total, swing = load_costs(mode, train_kernel["shots"], len(s))
        reward, _ = step_cost_rewards(train_kernel, total, swing)
        win_reward = np.stack([train_kernel["event"][:, :, 1], train_kernel["event"][:, :, 0]])
        policies = {"bellman": bellman, "greedy": greedy}
        for weight in WEIGHTS[1:]:
            _, policy, _ = solve(train_kernel, opponent, s, rewards=win_reward - weight * reward[:, 0])
            policies[f"weight_{weight:g}"] = policy
        for env_name, environment in test_envs.items():
            reward, move = step_cost_rewards(environment, total, swing)
            for name, policy in policies.items():
                def evaluate(rewards=None):
                    value, _, _ = solve(environment, opponent, s, policy=policy, rewards=rewards)
                    return value[role, start]

                results = pd.DataFrame({
                    "match_id": starts.match_id.to_numpy(), "win": evaluate(),
                    "own_cost": evaluate(reward[:, 0]), "opponent_cost": evaluate(reward[:, 1]),
                    "own_move_cost": evaluate(move[:, 0]), "length": evaluate(np.ones_like(reward[:, 0])),
                })
                if name == "bellman":
                    baseline = results.drop(columns="match_id")
                row = dict(mode=mode, environment=env_name, policy=name, starts=len(starts),
                           start_A_action_changed=np.mean(
                               (policy[start].argmax(1) != bellman[start].argmax(1))[role == 0]
                           ))
                for metric in baseline.columns:
                    row[metric] = results[metric].mean()
                    results["delta_" + metric] = results[metric] - baseline[metric]
                    stat = match_interval(results, "delta_" + metric)
                    for key in ("mean", "ci_low", "ci_high"):
                        row[f"delta_{metric}_{key}"] = stat[key]
                summaries.append(row)
                by_match = results.groupby("match_id").mean().reset_index()
                match_results.append(by_match.assign(mode=mode, environment=env_name, policy=name))
    return pd.DataFrame(summaries), pd.concat(match_results, ignore_index=True)


def summarize_comparison(first, a_turn):
    rows = []
    for env, starts in first.groupby("environment", sort=False):
        turns = a_turn.loc[a_turn.environment.eq(env)]
        for name, frame, col in [
            ("all_starts", starts, "policy_delta"),
            ("starting_A", starts.loc[starts.role.eq(0)], "policy_delta"),
            ("start_disagrees", starts.loc[starts.disagreement], "first_action_delta"),
            ("start_disagrees_both_supported", starts.loc[starts.disagreement & starts.both_exact_supported],
             "first_action_delta"),
            ("observed_A_turn_disagrees", turns.loc[turns.disagreement], "first_action_delta"),
            ("observed_A_turn_disagrees_both_supported", turns.loc[turns.disagreement & turns.both_exact_supported],
             "first_action_delta"),
        ]:
            rows.append(dict(environment=env, population=name, metric=col, **match_interval(frame, col)))
    return pd.DataFrame(rows)


def assert_replay(first, costs):
    archived = pd.read_csv(ARCHIVE / "policy_summary.csv").set_index(["environment", "policy"])
    for name, starts in first.groupby("environment"):
        if name == "reused_test_leave_one_match_out":
            continue
        for policy, col in [("F0_natural_Bellman", "bellman_p_win"), ("immediate_W", "greedy_p_win")]:
            np.testing.assert_allclose(
                [len(starts), starts[col].mean()],
                archived.loc[(name, policy), ["n_start_rallies", "value"]].to_numpy(float),
                rtol=0, atol=1e-9
            )
    archived = pd.read_csv(ARCHIVE / "policy_energy.csv").set_index(["policy", "cost_model", "player"])
    for row in costs[costs.environment.eq("train_F0") & costs.policy.isin(["bellman", "greedy"])].itertuples():
        policy = {"bellman": "F0_natural_Bellman", "greedy": "immediate_W"}[row.policy]
        for player, field in [("A", "own_cost"), ("B", "opponent_cost")]:
            np.testing.assert_allclose(getattr(row, field), archived.loc[
                (policy, row.mode, player), "expected_J_per_kg"], rtol=0, atol=1e-7
            )


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def input_name(path):
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def run(run_id):
    sys.path.insert(0, str(TOPIC / "code/src"))
    from natural_policy import NEXT, hierarchical_kernel, solve

    out = OUT / run_id
    out.mkdir(parents=True, exist_ok=False)
    protocol_path = TOPIC / "code/configs/natural_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    minimum = protocol["policy_support_minimum"]
    selection = json.loads((ARCHIVE / "selection_frozen.json").read_text())
    alpha = selection["choices"]["markov_backoff"]["alpha"]
    with np.load(ARCHIVE / "natural_kernel.npz") as saved:
        arrays = dict(saved)
    train_kernel = {k: arrays[k] for k in ("shots", "event", "receive", "support")}
    train_kernel["shots"] = train_kernel["shots"].tolist()
    opponent, bellman, support = [arrays[k] for k in ("empirical", "optimal", "support")]
    immediate = np.argmax(np.where(support, train_kernel["event"][:, :, 1], -np.inf), axis=1)
    greedy = np.eye(len(train_kernel["shots"]))[immediate]
    train, test = policy_data()
    train_obs, pi, s, _ = hierarchical_kernel(train, alpha, minimum)
    np.testing.assert_array_equal(support, s)
    np.testing.assert_allclose(opponent, pi, atol=1e-14, rtol=0)
    np.testing.assert_allclose(train_obs["receive"], train_kernel["receive"], atol=1e-14, rtol=0)
    counts = train_obs["counts_exact"]

    def environment(rows):
        result, _, _, _ = hierarchical_kernel(rows, alpha, minimum)
        if result["shots"] != train_kernel["shots"]:
            raise ValueError("Evaluation vocabulary differs from frozen shot vocabulary")
        return result

    environments = {"train_F0": train_kernel, "reused_test_reestimated": environment(test)}
    rollouts, turns = [], []

    def collect(name, kernel, cohort):
        starts, a_turn = compare_policy(solve, NEXT, kernel, cohort, bellman, greedy, opponent,
                                         counts, minimum)
        rollouts.append(starts.assign(environment=name))
        turns.append(a_turn.assign(environment=name))

    for name, kernel in environments.items():
        collect(name, kernel, test)
    for match, cohort in test.groupby("match_id", sort=False):
        collect("reused_test_leave_one_match_out", environment(test[test.match_id.ne(match)]), cohort)
    first = pd.concat(rollouts, ignore_index=True)
    a_turn = pd.concat(turns, ignore_index=True)
    summary = summarize_comparison(first, a_turn)
    first.to_csv(out / "starts.csv", index=False)
    a_turn.to_csv(out / "observed_a_turns.csv", index=False)
    summary.to_csv(out / "policy_comparison.csv", index=False)
    first.groupby(["environment", "match_id"]).agg(
        starts=("policy_delta", "size"), policy_delta=("policy_delta", "mean"),
        starting_disagreement=("disagreement", "sum"), first_action_delta=("first_action_delta", "mean")
    ).reset_index().to_csv(out / "policy_by_match.csv", index=False)
    a_turn.loc[a_turn.disagreement].groupby(["environment", "both_exact_supported", "bellman_shot",
                                            "greedy_shot"]).agg(
        turns=("first_action_delta", "size"), matches=("match_id", "nunique"),
        first_action_delta=("first_action_delta", "mean")
    ).reset_index().to_csv(out / "disagreement_shots.csv", index=False)
    print("Frozen policy and leave-one-match-out comparisons evaluated", flush=True)
    costs, cost_matches = analyze_cost(solve, train_kernel, environments, opponent, bellman, greedy,
                                      rollouts[0])
    assert_replay(first, costs)
    costs.to_csv(out / "cost_frontier.csv", index=False)
    cost_matches.to_csv(out / "cost_by_match.csv", index=False)
    archived_load = pd.read_csv(LOAD / "paired_intervals.csv")
    fixed = archived_load.loc[archived_load.window_seconds.eq(5) &
                              archived_load.endpoint.isin(["all_strokes", "smash_net_or_out"]) &
                              ((archived_load.model.eq("B") & archived_load.reference.eq("A")) |
                               (archived_load.model.eq("D") & archived_load.reference.eq("B")))]
    fixed.to_csv(out / "existing_movement_recheck.csv", index=False)
    input_paths = [MERGED, protocol_path, *[ARCHIVE / name for name in (
        "RUN.json", "natural_kernel.npz", "policy_summary.csv", "policy_energy.csv",
        "predictions.parquet", "selection_frozen.json"
    )], TOPIC / "code/src/natural_policy.py", *[ENERGY / name for name in (
        "C_M0_v2.parquet", "C_M3_v2.parquet", "shot_costs.csv"
    )], LOAD / "RUN.json", LOAD / "paired_intervals.csv", Path(__file__), Path(__file__).with_name("PROTOCOL.md")]
    result = dict(run_id=run_id, pr24_commit=COMMIT, seed=SEED, bootstrap_repeats=BOOTSTRAP,
                  cost_weights=WEIGHTS, original_policy_and_cost_replay="passed",
                  inputs={input_name(p): digest(p) for p in input_paths},
                  outputs={p.name: digest(p) for p in sorted(out.iterdir())})
    (out / "RUN.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,90}", args.run_id):
        parser.error("Invalid run identifier")
    run(args.run_id)
