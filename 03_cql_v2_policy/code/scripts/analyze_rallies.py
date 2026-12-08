"""Analyze paired regular and Axelsen rally simulations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


MODELS = ("M0", "M3")
OPPONENTS = ("regular", "axelsen")
POLICIES = ("energy", *(f"cql_seed{seed}" for seed in range(42, 47)))
FAMILIES = ("Bellman", "CQL")
SEEDS_PER_FAMILY = np.array([1, 5])
SHOTS = ("high_clear", "under_clear", "drop", "smash", "drive", "push", "hairpin", "defensive_shot")
REASONS = ("our_winner", "opponent_error", "opponent_exhaustion")
MIN_CONTEXT_SHOTS = 25
CONTEXT_SHAPE = (3, 16, 4, 4)
CONTEXTS = int(np.prod(CONTEXT_SHAPE))
ACTIONS = len(SHOTS) * 16
RALLY_FIELDS = ("policy", "rally_index", "initial_state", "initial_parity", "steps", "terminal_event", "outcome_A")
STROKE_FIELDS = ("policy", "rally_index", "stroke_no", "actor_is_our", "state_before",
                 "budget_a_before", "budget_b_before", "cost_a", "cost_b",
                 "shot_type", "target_zone", "terminal_event")


def save_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.9f")


def columns(path, fields):
    table = pq.ParquetFile(path).read(columns=list(fields))
    result = {}
    for name in fields:
        col = table[name]
        if name in ("policy", "shot_type"):
            labels = POLICIES if name == "policy" else SHOTS
            col = pc.index_in(col, value_set=pa.array(labels))
        if col.null_count:
            raise ValueError(f"{path}: missing or unrecognized {name}")
        result[name] = col.to_numpy()
    return result


def paired_rallies(data, n, side_a, label):
    keys = data["policy"].astype(np.int64) * n + data["rally_index"]
    order = np.argsort(keys)
    if (not np.array_equal(keys[order], np.arange(len(POLICIES) * n))
            or not np.all(data["initial_parity"] == int(side_a))):
        raise ValueError(f"{label}: incorrect rally keys or starting roles")
    return {name: val[order] for name, val in data.items()}


def outcomes(rows, n, side_a, identifiers):
    score = rows["outcome_A"] if side_a else 1 - rows["outcome_A"]
    event = rows["terminal_event"]
    opp_exhaustion, our_exhaustion = (4, 3) if side_a else (3, 4)
    wins = score == 1
    masks = dict(our_winner=wins & (event == 2), opponent_error=wins & (event == 1),
                 opponent_exhaustion=wins & (event == opp_exhaustion))
    if not np.array_equal(sum(mask.astype(np.int8) for mask in masks.values()), wins):
        raise ValueError("The three win reasons must account for all wins exactly once")
    family_rows = []
    for index, (size, start) in enumerate(((1, 0), (5, n))):
        block = slice(start, start + size * n)
        use = score[block]
        family_rows.append(dict(
            **identifiers, family=FAMILIES[index], rallies=len(use),
            wins=int(wins[block].sum()), draws=int((use == .5).sum()), losses=int((use == 0).sum()),
            strokes=int(rows["steps"][block].sum()),
            our_exhaustion_losses=int(((event[block] == our_exhaustion) & (use == 0)).sum()),
            both_exhaustion_draws=int(((event[block] == 5) & (use == .5)).sum()),
            **{kind: int(mask[block].sum()) for kind, mask in masks.items()},
        ))
    policy_wins = wins.reshape(len(POLICIES), n)
    difference = policy_wins[0].astype(np.float64) - policy_wins[1:].mean(axis=0)
    record = dict(**identifiers, paired_rallies=n, gap_pp=100 * difference.mean(),
                  se_squared_pp=float(10000 * difference.var(ddof=1) / n))
    return family_rows, record, difference, wins


def stroke_arrays(data, rows, wins, n, side_a, label):
    key = data["policy"].astype(np.int64) * n + data["rally_index"]
    step = data["stroke_no"]
    actor = data["actor_is_our"]
    shot = data["shot_type"]
    event = data["terminal_event"]
    family = (data["policy"] != 0).astype(np.int64)
    if (key.min() < 0 or key.max() >= len(rows["steps"])
            or not np.array_equal(np.bincount(key, minlength=len(rows["steps"])), rows["steps"])):
        raise ValueError(f"{label}: shots and rally lengths differ")
    last = event != 0
    if (not np.all(np.bincount(key[last], minlength=len(rows["steps"])) == 1)
            or not np.array_equal(event[last], rows["terminal_event"][key[last]])):
        raise ValueError(f"{label}: terminal events do not agree")
    natural = last & np.isin(event, (1, 2))
    result_from_actor = np.where(event[natural] == 2, actor[natural], ~actor[natural])
    if not np.array_equal(result_from_actor, wins[key[natural]]):
        raise ValueError(f"{label}: natural terminal outcomes do not agree")

    order = np.lexsort((step, key))
    joint = key[order]
    shot = shot[order]
    act = actor[order]
    sorted_step = step[order]
    sorted_event = event[order]
    same = joint[:-1] == joint[1:]
    if ((sorted_step[1:][same] != sorted_step[:-1][same] + 1).any()
            or (act[:-1][same] == act[1:][same]).any()
            or not np.array_equal(same, sorted_event[:-1] == 0)
            or sorted_event[-1] == 0
            or (sorted_step[np.r_[True, ~same]] != 4).any()):
        raise ValueError(f"{label}: stroke sequence does not agree with the recorded rally")

    anchors = np.flatnonzero(act)
    has_reply = np.r_[same, False]
    reply = np.full(len(joint), len(SHOTS), dtype=np.int64)
    reply[:-1][same] = shot[1:][same]
    actor_family = family[order]
    shape = (len(FAMILIES), len(SHOTS), len(SHOTS) + 1)
    reply_index = np.ravel_multi_index((actor_family[anchors], shot[anchors], reply[anchors]), shape)
    reply_counts = np.bincount(reply_index, minlength=np.prod(shape)).reshape(shape)

    triplet_starts = np.flatnonzero(act[:-2] & same[:-1] & same[1:])
    shape = (len(FAMILIES), len(SHOTS), len(SHOTS), len(SHOTS))
    triplet_index = np.ravel_multi_index((actor_family[triplet_starts], shot[triplet_starts],
                                        shot[triplet_starts + 1], shot[triplet_starts + 2]), shape)
    triplet_rallies = joint[triplet_starts]
    opp_exhaustion = 4 if side_a else 3
    filtered = (triplet_index, triplet_index[wins[triplet_rallies]],
                triplet_index[rows["terminal_event"][triplet_rallies] == opp_exhaustion])
    triplet_counts = [np.bincount(index, minlength=np.prod(shape)).reshape(shape) for index in filtered]
    assert reply_counts.sum() == actor.sum()
    assert reply_counts[..., :-1].sum() == (act & has_reply).sum()
    return family, reply_counts, triplet_counts


def shot_context(data, family, side_a, starting):
    ours = data["actor_is_our"]
    side, opponent = ("a", "b") if side_a else ("b", "a")
    phases = np.searchsorted([7, 10], data["stroke_no"][ours], side="right")
    state = data["state_before"][ours].astype(np.int64) % 16

    def remaining(player):
        amount = data[f"budget_{player}_before"][ours] / starting[player]
        if not np.isfinite(amount).all() or (amount < -1e-10).any() or (amount > 1 + 1e-10).any():
            raise ValueError("Invalid remaining budget before an active stroke")
        return np.clip(np.floor(amount * 4).astype(np.int64), 0, 3)

    context = np.ravel_multi_index((phases, state, remaining(side), remaining(opponent)), CONTEXT_SHAPE)
    action = data["shot_type"][ours].astype(np.int64) * 16 + data["target_zone"][ours] - 1
    if not ((data["target_zone"][ours] >= 1) & (data["target_zone"][ours] <= 16)).all():
        raise ValueError("Unexpected target zone")
    context_family = family[ours] * CONTEXTS + context
    index = context_family * ACTIONS + action
    distributions = np.bincount(index, minlength=2 * CONTEXTS * ACTIONS).reshape(2, CONTEXTS, ACTIONS)
    costs = np.stack([
        np.bincount(context_family, weights=data[f"cost_{who}"][ours], minlength=2 * CONTEXTS)
        for who in (side, opponent)
    ]).reshape(2, 2, CONTEXTS)
    return distributions, costs


def match_contexts(observed, model, condition):
    counts = np.stack([part[0] for part in observed])
    costs = np.stack([part[1] for part in observed])
    totals = counts.sum(axis=-1)
    effective = totals / SEEDS_PER_FAMILY[None, :, None]
    weights = effective.min(axis=(0, 1))
    selected = weights >= MIN_CONTEXT_SHOTS
    if not selected.any():
        raise ValueError(f"{model}/{condition}: no jointly visited shot contexts")
    normalized = weights[selected] / weights[selected].sum()
    coverage = totals[..., selected].sum(axis=-1) / totals.sum(axis=-1)
    action_shares = np.einsum("ofca,c->ofa", counts[..., selected, :] / totals[..., selected, None], normalized)
    cost_means = np.einsum("okfc,c->ofk", costs[..., selected] / totals[..., selected][:, None], normalized)
    results, overlaps = [], []
    for oi, opponent in enumerate(OPPONENTS):
        for fi, family in enumerate(FAMILIES):
            overlaps.append(dict(model=model, condition=condition, opponent=opponent, family=family,
                                 matched_contexts=int(selected.sum()), observed_our_shots=int(totals[oi, fi].sum()),
                                 coverage_pct=100 * coverage[oi, fi], mean_our_cost=cost_means[oi, fi, 0],
                                 mean_opponent_cost=cost_means[oi, fi, 1]))
            for action, share in enumerate(action_shares[oi, fi]):
                results.append(dict(model=model, condition=condition, opponent=opponent, family=family,
                                    shot_type=SHOTS[action // 16], target_zone=action % 16 + 1,
                                    share_pct=100 * share))
    return results, overlaps


def summarize_win_rates(ends, paired):
    ends = pd.DataFrame(ends)
    compared = pd.DataFrame(paired)
    common = ["model", "opponent", "our_budget_level", "opponent_budget_level"]
    comparison = compared.groupby(common, as_index=False).agg(
        gap_pp=("gap_pp", "mean"), se_squared_pp=("se_squared_pp", lambda x: x.sum() / len(x) ** 2),
        roles=("initial_side", "nunique"),
    )
    assert len(comparison) == 64 and (comparison["roles"] == 2).all()
    for frame in (compared, comparison):
        half_width = 1.96 * np.sqrt(frame.pop("se_squared_pp"))
        frame["lo_95_pp"] = frame["gap_pp"] - half_width
        frame["hi_95_pp"] = frame["gap_pp"] + half_width
    groups = ["model", "opponent", "family"]
    counters = ["rallies", "wins", "draws", "losses", "strokes", "our_exhaustion_losses",
                "both_exhaustion_draws", *REASONS]
    by_scenario = ends.groupby(groups, as_index=False)[counters].sum()
    for frame in (ends, by_scenario):
        for field in ("wins", "draws", "our_exhaustion_losses", "both_exhaustion_draws", *REASONS):
            frame[field + "_pct"] = 100 * frame[field] / frame["rallies"]
        frame["mean_simulated_strokes"] = frame["strokes"] / frame["rallies"]
        frame["win_value_pct"] = frame["wins_pct"] + .5 * frame["draws_pct"]
    for frame, keys in ((compared, common + ["initial_side"]), (comparison, common)):
        value = ends.groupby(keys + ["family"])["win_value_pct"].mean().unstack("family")
        gap = (value["Bellman"] - value["CQL"]).rename("win_value_gap_pp")
        frame["win_value_gap_pp"] = frame.join(gap, on=keys)["win_value_gap_pp"]
    return ends, compared, comparison, by_scenario


def patterns(replies, triplets, extremes):
    reply_df = pd.DataFrame(replies)
    reply_keys = ["model", "opponent", "condition", "family", "our_shot"]
    reply_df["reply_pct_of_our_shot"] = 100 * reply_df["count"] / reply_df.groupby(reply_keys)["count"].transform("sum")
    motifs = pd.DataFrame(triplets)
    chosen = motifs.merge(extremes[["model", "opponent", "our_budget_level", "opponent_budget_level", "selection"]],
                          on=["model", "opponent", "our_budget_level", "opponent_budget_level"], validate="many_to_one")
    base = ["model", "opponent", "selection", "our_budget_level", "opponent_budget_level", "family"]
    terms = ["our_first", "opponent_reply", "our_next"]
    ranked = chosen.groupby(base + terms, as_index=False)[["count", "won", "opponent_exhausted"]].sum()
    ranked["share_of_complete_triplets_pct"] = 100 * ranked["count"] / ranked.groupby(base)["count"].transform("sum")
    ranked["rally_win_pct_per_occurrence"] = 100 * ranked["won"] / ranked["count"]
    ranked = ranked.sort_values([*base, "count", *terms], ascending=[True]*len(base) + [False] + [True]*len(terms))
    return reply_df, motifs, ranked.groupby(base, sort=False).head(5)


def budget_levels(run):
    levels = sorted({row["initial_condition"][side] for row in run["results"] for side in ("a", "b")})
    if len(levels) != 4:
        raise ValueError("Expected four starting-budget levels")
    return {level: index for index, level in enumerate(levels, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regular", type=Path, required=True)
    parser.add_argument("--axelsen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = dict(regular=args.regular, axelsen=args.axelsen)
    args.output.mkdir(parents=True, exist_ok=True)
    ending_rows, paired, action_rows, overlap_rows, replies, triplets, interactions = ([] for _ in range(7))
    for model in MODELS:
        runs = {name: json.loads((root / model / "RUN.json").read_text(encoding="utf-8"))
                for name, root in roots.items()}
        reference = runs["regular"]
        levels = budget_levels(reference)
        n = reference["samples"]
        for condition in range(32):
            pair_starts = None
            policy_differences = []
            context_data = []
            case = reference["results"][condition]["initial_condition"]
            side_a = bool(case["parity"])
            ours, opp = ("a", "b") if side_a else ("b", "a")
            base = dict(model=model, condition=condition, initial_side=ours.upper(),
                        our_budget_level=levels[case[ours]], opponent_budget_level=levels[case[opp]],
                        our_initial_budget=case[ours], opponent_initial_budget=case[opp])
            for opponent, root in roots.items():
                run = runs[opponent]
                receipt = run["results"][condition]
                if (run["seed"] != reference["seed"] or run["samples"] != n or tuple(run["policies"]) != POLICIES
                        or receipt["condition"] != condition or receipt["initial_condition"] != case
                        or case["scenario"] != "nominal"):
                    raise ValueError(f"Runs are not comparable: {model}/{condition}")
                label = f"{model}/{opponent}/{condition}"
                folder = root / model / f"condition_{condition:03d}"
                data = columns(folder / "rallies.parquet", RALLY_FIELDS)
                rows = paired_rallies(data, n, side_a, label)
                if pair_starts is not None and not np.array_equal(rows["initial_state"], pair_starts):
                    raise ValueError(f"Different initial states: {label}")
                pair_starts = rows["initial_state"]
                identifiers = dict(**base, opponent=opponent)
                endings, contrast, delta, wins = outcomes(rows, n, side_a, identifiers)
                ending_rows.extend(endings)
                paired.append(contrast)
                policy_differences.append(delta)
                data = columns(folder / "shots.parquet", STROKE_FIELDS)
                family, reply, motif = stroke_arrays(data, rows, wins, n, side_a, label)
                context_data.append(shot_context(data, family, side_a, case))
                for f, first, next_shot in np.argwhere(reply):
                    replies.append(dict(**identifiers, family=FAMILIES[f], our_shot=SHOTS[first],
                                        opponent_reply=(*SHOTS, "no_reply")[next_shot],
                                        count=int(reply[f, first, next_shot])))
                counts, won_motifs, exhausted_motifs = motif
                for f, first, second, third in np.argwhere(counts):
                    idx = f, first, second, third
                    triplets.append(dict(**identifiers, family=FAMILIES[f], our_first=SHOTS[first],
                                         opponent_reply=SHOTS[second], our_next=SHOTS[third],
                                         count=int(counts[idx]), won=int(won_motifs[idx]),
                                         opponent_exhausted=int(exhausted_motifs[idx])))
            delta = policy_differences[1] - policy_differences[0]
            interactions.append(dict(**base, axelsen_minus_regular_gap_pp=100 * delta.mean(),
                                     se_squared_pp=10000 * delta.var(ddof=1) / n))
            actions, overlap = match_contexts(context_data, model, condition)
            action_rows.extend(actions)
            overlap_rows.extend(overlap)
        print(f"{model}: analyzed 32 conditions for both opponents", flush=True)

    ending, by_role, board, summaries = summarize_win_rates(ending_rows, paired)
    i = pd.DataFrame(interactions)
    interaction = i.groupby("model", as_index=False).agg(
        axelsen_minus_regular_gap_pp=("axelsen_minus_regular_gap_pp", "mean"),
        paired_se_pp=("se_squared_pp", lambda x: np.sqrt(x.sum()) / len(x)),
    )
    margin = 1.96 * interaction["paired_se_pp"]
    interaction["lo_95_pp"] = interaction["axelsen_minus_regular_gap_pp"] - margin
    interaction["hi_95_pp"] = interaction["axelsen_minus_regular_gap_pp"] + margin

    order = board.sort_values(["model", "opponent", "gap_pp", "our_budget_level", "opponent_budget_level"])
    by_model = order.groupby(["model", "opponent"])
    extremes = pd.concat([by_model.head(1).assign(selection="smallest"),
                          by_model.tail(1).assign(selection="largest")], ignore_index=True)
    reply, motif, top = patterns(replies, triplets, extremes)
    actions = pd.DataFrame(action_rows)
    action_average = actions.groupby(["model", "opponent", "family", "shot_type", "target_zone"],
                                     as_index=False)["share_pct"].mean()
    overlap = pd.DataFrame(overlap_rows)
    assert int(ending["rallies"].sum()) == 15_360_000
    assert int(ending["strokes"].sum()) == 60_870_027
    assert np.allclose(action_average.groupby(["model", "opponent", "family"]).share_pct.sum(), 100)
    assert len(extremes) == 8 and len(top) == 80

    for name, frame in (
        ("budget_gaps", board), ("budget_gaps_by_role", by_role),
        ("opponent_effect_on_policy_gap", interaction), ("win_endings", ending),
        ("win_endings_overview", summaries), ("matched_shots", action_average),
        ("matched_shots_by_condition", actions), ("matched_coverage_and_costs", overlap),
        ("representative_budgets", extremes), ("representative_sequences", top),
    ):
        save_csv(frame, args.output / f"{name}.csv")
    reply.to_parquet(args.output / "shot_replies.parquet", index=False)
    motif.to_parquet(args.output / "three_stroke_sequences.parquet", index=False)
    print(f"Verified {int(ending['rallies'].sum()):,} rallies and {int(ending['strokes'].sum()):,} strokes")


if __name__ == "__main__":
    main()
