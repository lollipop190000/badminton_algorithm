"""Fit a general opponent response table conditioned on the incoming shot and two zones."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


RUNTIME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNTIME))

from src.estimate_markov_q import MID_RALLY_ACTIONS
from src.estimate_parity_markov import build_parity_events


ZONES = 16
SHOTS = len(MID_RALLY_ACTIONS)
SHOT_INDEX = {name: i for i, name in enumerate(MID_RALLY_ACTIONS)}
KEYS = ["match_id", "set_id", "rally_id", "stroke_no"]
ALPHAS = (1, 3, 5, 10, 20, 30, 50, 80, 120, 200, 400, 800, 1600, None)


@dataclass(frozen=True)
class Observations:
    state: np.ndarray
    incoming: np.ndarray
    response: np.ndarray
    zone: np.ndarray

    def for_destination(self):
        keep = self.zone >= 0
        return Observations(self.state[keep], self.incoming[keep], self.response[keep], self.zone[keep])

    def context(self, depth, condition_on_shot, for_destination):
        code = self.state % ZONES**depth
        if condition_on_shot:
            code = code * SHOTS + self.incoming
        if for_destination:
            code = code * SHOTS + self.response
        return code


def read_observations(path):
    frame = pd.read_csv(path, low_memory=False)
    events = build_parity_events(frame, path.stem).events

    # Shift the prior stroke's key to join it to the immediate reply in the same rally.
    previous = frame[KEYS + ["hitter", "shot_type_standardized", "terminal"]].rename(
        columns={"hitter": "previous_hitter", "shot_type_standardized": "incoming_type",
                 "terminal": "previous_terminal"}
    )
    previous["stroke_no"] += 1
    replies = events.merge(previous, on=KEYS, how="left", validate="one_to_one")
    replies = replies.loc[replies.stroke_no.ge(5) & replies.incoming_type.isin(SHOT_INDEX)]
    if not replies.previous_terminal.eq(0).all() or not replies.hitter.ne(replies.previous_hitter).all():
        raise ValueError(f"Invalid incoming stroke and reply pairs: {path.name}")
    if replies.empty:
        raise ValueError(f"No eligible replies in {path.name}")
    known_zone = replies.terminal.eq(0) & replies.next_zone.between(1, ZONES)
    zone = replies.next_zone.where(known_zone, 0).to_numpy(dtype=np.int64) - 1
    result = Observations(
        replies.state_i.to_numpy(dtype=np.int64),
        replies.incoming_type.map(SHOT_INDEX).to_numpy(dtype=np.int64),
        replies.action_index.to_numpy(dtype=np.int64),
        zone,
    )
    return result, set(frame.match_id), dict(
        matches=int(frame.match_id.nunique()), eligible_replies=len(replies),
        replies_with_destination=int(known_zone.sum()),
    )


def fit_curve(samples, *, condition_on_shot, for_destination):
    train, valid, test = samples
    outcomes = ZONES if for_destination else SHOTS
    train_values, valid_values, test_values = (
        x.zone if for_destination else x.response for x in samples
    )
    root_contexts = SHOTS if for_destination else 1
    index = train.context(0, False, for_destination) * outcomes + train_values
    root = np.bincount(index, minlength=root_contexts * outcomes).reshape(root_contexts, outcomes)
    probability = (root + .5) / (root.sum(axis=1, keepdims=True) + .5 * outcomes)
    result = {}
    for depth in range(0 if condition_on_shot else 1, 4):
        width = SHOTS if condition_on_shot and depth == 0 else ZONES
        parent = np.tile(probability, (width, 1))
        index = train.context(depth, condition_on_shot, for_destination) * outcomes + train_values
        counts = np.bincount(index, minlength=parent.size).reshape(parent.shape)
        totals = counts.sum(axis=1, keepdims=True)
        vi = valid.context(depth, condition_on_shot, for_destination)
        ti = test.context(depth, condition_on_shot, for_destination)
        row = (vi, valid_values)

        def validation_error(alpha):
            target = parent[row] if alpha is None else (counts[row] + alpha * parent[row]) / (totals[vi, 0] + alpha)
            return float(-np.log(target).mean())

        alpha = min(ALPHAS, key=validation_error)
        probability = parent if alpha is None else np.divide(
            counts + alpha * parent, totals + alpha, out=parent.copy(), where=totals > 0
        )
        if not np.allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-12):
            raise ValueError("Estimated probabilities do not normalize")
        metrics = dict(
            alpha=alpha, validation_nll=validation_error(alpha),
            test_nll=float(-np.log(probability[ti, test_values]).mean()),
            test_context_with_20_training_examples_pct=float(100 * (totals[ti] >= 20).mean()),
        )
        if not for_destination:
            incoming_smash = test.incoming == SHOT_INDEX["smash"]
            metrics["predicted_counter_smash_pct"] = float(
                100 * probability[ti[incoming_smash], SHOT_INDEX["smash"]].mean()
            )
        result[depth] = (probability, counts, metrics)
    return result


def save_tables(output, shot, destination):
    pi, shot_counts, _ = shot[2]
    target, destination_counts, _ = destination[2]
    pi = pi.reshape(ZONES**2, SHOTS, SHOTS)
    target = target.reshape(ZONES**2, SHOTS, SHOTS, ZONES)
    shot_counts = shot_counts.reshape(pi.shape)
    destination_counts = destination_counts.reshape(target.shape)
    if (destination_counts.sum(axis=-1) > shot_counts).any():
        raise ValueError("More known destinations than observed replies")
    parent_shot = shot[1][0].reshape(ZONES, SHOTS, SHOTS)
    parent_target = destination[1][0].reshape(ZONES, SHOTS, SHOTS, ZONES)
    newest = np.arange(ZONES**2) % ZONES
    empty_shot = shot_counts.sum(axis=-1) == 0
    empty_destination = destination_counts.sum(axis=-1) == 0
    if (not np.array_equal(pi[empty_shot], parent_shot[newest][empty_shot])
            or not np.array_equal(target[empty_destination], parent_target[newest][empty_destination])):
        raise ValueError("Empty contexts changed the corresponding one-zone parent")
    joint_mass = (pi[..., None] * target).sum(axis=(-1, -2))
    if not np.isfinite(pi).all() or not np.isfinite(target).all() or not np.allclose(joint_mass, 1):
        raise ValueError("Invalid joint action probability")
    np.savez_compressed(output / "opponent_response.npz", pi=pi, target=target, shot_counts=shot_counts,
                        destination_counts=destination_counts, shot_labels=np.array(MID_RALLY_ACTIONS))

    positions, incoming = np.indices((ZONES**2, SHOTS))
    index = {
        "context_id": positions.ravel(),
        "older_zone": (positions // ZONES + 1).ravel(),
        "latest_zone": (positions % ZONES + 1).ravel(),
        "incoming_shot": np.array(MID_RALLY_ACTIONS)[incoming.ravel()],
        "reply_samples": shot_counts.sum(axis=-1).ravel(),
        "known_destination_samples": destination_counts.sum(axis=(-1, -2)).ravel(),
    }
    for reply, name in enumerate(MID_RALLY_ACTIONS):
        index[f"p_{name}"] = pi[:, :, reply].ravel()
    pd.DataFrame(index).to_csv(output / "shot_probability_table.csv", index=False, float_format="%.12g")
    return dict(
        exported_contexts=int(positions.size),
        observed_training_contexts=int(np.count_nonzero(shot_counts.sum(axis=-1))),
        contexts_with_at_least_20_replies=int(np.count_nonzero(shot_counts.sum(axis=-1) >= 20)),
        destination_contexts_with_observations=int(np.count_nonzero(destination_counts.sum(axis=-1))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=RUNTIME / "data/splits")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    names = ("train", "validation", "test")
    blocks = [read_observations(args.splits / f"{name}.csv") for name in names]
    seen = set()
    for _, matches, _ in blocks:
        if seen.intersection(matches):
            raise ValueError("A match occurs in more than one split")
        seen.update(matches)
    shot_samples = [item[0] for item in blocks]
    destination_samples = [item.for_destination() for item in shot_samples]
    report = {}
    for tag, samples, for_destination in (
        ("reply_shot", shot_samples, False), ("target_given_reply_shot", destination_samples, True)
    ):
        conditioned = fit_curve(samples, condition_on_shot=True, for_destination=for_destination)
        baseline = fit_curve(samples, condition_on_shot=False, for_destination=for_destination)
        report[tag] = {
            "incoming_shot_and_zones": {str(k): row[2] for k, row in conditioned.items()},
            "zones_only": {str(k): row[2] for k, row in baseline.items()},
        }
        if for_destination:
            destinations = conditioned
        else:
            shots = conditioned
    args.output.mkdir(parents=True, exist_ok=True)
    supports = save_tables(args.output, shots, destinations)
    test = shot_samples[2]
    mask = test.incoming == SHOT_INDEX["smash"]
    observed = int(np.count_nonzero(test.response[mask] == SHOT_INDEX["smash"]))
    summary = dict(
        splits={name: block[2] for name, block in zip(names, blocks, strict=True)},
        support=supports,
        test_smash_replies=dict(total=int(mask.sum()), counter_smash=observed,
                                observed_counter_smash_pct=100 * observed / int(mask.sum())),
        models=report,
    )
    (args.output / "validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {supports['exported_contexts']:,} contexts with "
          f"{blocks[0][2]['eligible_replies']:,} training replies.")
    print(f"Held-out reply shot NLL: {report['reply_shot']['incoming_shot_and_zones']['2']['test_nll']:.6f}")


if __name__ == "__main__":
    main()
