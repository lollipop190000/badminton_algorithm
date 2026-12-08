"""Compare observed match shots, fitted shot probabilities, and simulated usage."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from compare_integrated_cql import ROOT, load_common_system
from prepare_axelsen_profile import evaluate_matches, parameters, sha256, source_events
from src.estimate_markov_q import MID_RALLY_ACTIONS
from src.estimate_parity_markov import build_parity_events


def visits(folder):
    """Count M3 opponent shots after pooling the five CQL policies."""
    run = json.loads((folder / "RUN.json").read_text(encoding="utf-8"))
    if len(run["results"]) != 32 or run["model"] != "M3":
        raise ValueError("Expected the 32 nominal M3 conditions")
    states = np.zeros((2, 4096), dtype=np.int64)
    actions = np.zeros(len(MID_RALLY_ACTIONS), dtype=np.int64)
    for condition, item in enumerate(run["results"]):
        case = item["initial_condition"]
        if item["condition"] != condition or case["scenario"] != "nominal":
            raise ValueError("Unexpected simulation condition")
        file = folder / f"condition_{condition:03d}" / "shots.parquet"
        table = pq.read_table(file, columns=["state_before", "shot_type"],
                              filters=[("actor_is_our", "=", False), ("policy", "!=", "energy")])
        shot = pc.index_in(table["shot_type"], value_set=pa.array(MID_RALLY_ACTIONS))
        if shot.null_count:
            raise ValueError(f"Unexpected shot labels: {file}")
        states[1 - case["parity"]] += np.bincount(table["state_before"].to_numpy(), minlength=4096)
        actions += np.bincount(shot.to_numpy(), minlength=len(actions))
    if states.sum() != actions.sum():
        raise ValueError("Opponent state and shot counts differ")
    return states, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--regular", type=Path, required=True, help="Directory containing M0 and M3")
    parser.add_argument("--axelsen", type=Path, required=True, help="Directory containing M0 and M3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    repo = ROOT.parent
    source = repo / "03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison"
    train_path = repo / "01_data_16zone/results/splits/train.csv"
    archived = json.loads((source / "profile_provenance.json").read_text(encoding="utf-8"))
    events, matches, preprocessing = source_events(args.archive)
    if matches != archived["matches"] or len(events) != archived["eligible_archival_axelsen_shots"]:
        raise ValueError("Archived match population differs")

    with np.load(source / "profile.npz", allow_pickle=False) as profile:
        axelsen = profile["pi"]
        refit, refit_destination, _ = parameters(events)
        if not np.array_equal(axelsen, refit) or not np.array_equal(profile["target"], refit_destination):
            raise ValueError("Published Axelsen shot and target arrays did not reproduce")
    run = ROOT / "outputs/budget_cql/runs/20261104-budget-cql-integrated-M3-codex"
    _, kernel = load_common_system(ROOT, run)
    regular = kernel.joint.reshape(2, 4096, len(MID_RALLY_ACTIONS), 16).sum(axis=-1)

    train = pd.read_csv(train_path, low_memory=False)
    remaining = build_parity_events(train.loc[~train.match_id.isin(matches)], "nonoverlap").events
    axelsen_count = np.bincount(events.action_index, minlength=len(MID_RALLY_ACTIONS))
    regular_count = np.bincount(remaining.action_index, minlength=len(MID_RALLY_ACTIONS))
    real_state = events.state_i.to_numpy(dtype=int)
    real_role = events.parity.to_numpy(dtype=int)
    observed = pd.DataFrame(dict(
        shot_type=MID_RALLY_ACTIONS,
        axelsen_count=axelsen_count, axelsen_sample=len(events),
        nonoverlap_train_count=regular_count, nonoverlap_train_sample=len(remaining),
        axelsen_pct=100 * axelsen_count / len(events),
        nonoverlap_train_pct=100 * regular_count / len(remaining),
        fitted_axelsen_pct_on_axelsen_states=100 * axelsen[real_state].mean(axis=0),
        fitted_regular_pct_on_axelsen_states=100 * regular[real_role, real_state].mean(axis=0),
    ))
    observed.to_csv(args.output / "observed_shot_shares.csv", index=False, float_format="%.9f")

    actual = []
    weights = []
    for root in (args.regular, args.axelsen):
        state, shot = visits(root / "M3")
        weights.append(state / state.sum())
        actual.append(shot)
    regular_state, axelsen_state = weights
    regular_shots, axelsen_shots = actual
    expected_regular = (regular_state[..., None] * regular).sum(axis=(0, 1))
    expected_axelsen = (axelsen_state[..., None] * axelsen).sum(axis=(0, 1))
    policy_part = (((axelsen_state + regular_state) / 2)[..., None] * (axelsen - regular)).sum(axis=(0, 1))
    state_part = ((axelsen_state - regular_state)[..., None] * ((axelsen + regular) / 2)).sum(axis=(0, 1))
    if not np.allclose(expected_axelsen - expected_regular, policy_part + state_part, atol=1e-12, rtol=0):
        raise ValueError("Shot share decomposition does not close")
    simulated = pd.DataFrame(dict(
        shot_type=MID_RALLY_ACTIONS,
        regular_count=regular_shots, axelsen_count=axelsen_shots,
        regular_observed_pct=100 * regular_shots / regular_shots.sum(),
        axelsen_observed_pct=100 * axelsen_shots / axelsen_shots.sum(),
        regular_expected_pct=100 * expected_regular, axelsen_expected_pct=100 * expected_axelsen,
        expected_difference_pp=100 * (expected_axelsen - expected_regular),
        shot_probability_component_pp=100 * policy_part, visited_state_component_pp=100 * state_part,
    ))
    simulated.to_csv(args.output / "simulated_shot_decomposition.csv", index=False, float_format="%.9f")

    overlap, validation = evaluate_matches(events, matches, train_path)
    for model, scores in validation["summary"].items():
        if not all(np.isclose(value, archived["validation"]["summary"][model][key], atol=1e-12, rtol=0)
                   for key, value in scores.items()):
            raise ValueError("Archived leave-one-match-out scores did not reproduce")
    settings = dict(match_count=len(matches), archive_sha256=sha256(args.archive),
                    profile_sha256=sha256(source / "profile.npz"), matched_profile_arrays=True,
                    preprocessing=preprocessing, excluded_overlapping_train_matches=overlap,
                    validation=validation["summary"])
    (args.output / "validation.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(matches)} matches, {len(events):,} observed Axelsen shots and "
          f"{regular_shots.sum() + axelsen_shots.sum():,} simulated opponent shots")


if __name__ == "__main__":
    main()
