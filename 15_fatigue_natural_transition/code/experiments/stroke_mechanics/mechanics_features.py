"""Fixed native-stroke mechanisms using the contact-time information set."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mechanics_data import CURRENT_COLUMNS, FLIGHT, GRID_METERS, NATIVE_COLUMNS, PREDICTOR_COLUMNS
from zone_features import _Sequence, _prior, valid_feature_rows

CONTROL = AVAILABILITY_CONTROL = "A_tags"
NATIVE_CONTROL = "N_native"
DIAGNOSTIC_CONTROLS = ("O_time",)
BILATERAL_COLUMNS = {}
ABLATIONS = {
    "swing_form": AVAILABILITY_CONTROL,
    "incoming_profile": "incoming_family",
    "impact_chord": "chord_static",
    "flight_exchange": "exchange_main",
    "forecourt_intercept": "front_main",
    "overhead_delivery": "overhead_main",
    "lateral_redirection": "redirect_main",
    "repeated_attack": "attack_no_dose",
    "between_rally_work": "between_no_work",
    "integrated_exchange": "integrated_main",
}
CANDIDATES = tuple(ABLATIONS)
MEMORY_MODELS = ("repeated_attack", "between_rally_work")
BROAD_GROUPS = {
    "attack": ("smash",),
    "lift": ("high_clear", "under_clear"),
    "flat": ("drive", "push"),
    "touch": ("hairpin", "drop"),
    "block": ("defensive_shot",),
}
EXCHANGES = ("attack_response", "lift_to_attack", "flat_exchange", "soft_exchange")


def _paired_controls(strokes, sequence):
    """Keep availability, positive contact tags, and completed prior tags separate."""
    n = {
        column: strokes.loc[sequence.index, column].to_numpy(dtype=float)
        for column in NATIVE_COLUMNS
    }
    if not np.isfinite(np.column_stack(list(n.values()))).all():
        raise ValueError("Native feature fields must be finite with explicit availability")
    active = n["native_swing_available"].astype(bool)
    available = {
        "current_swing_available": active,
        "prior_swing_available": sequence.link & _prior(active),
        "prior_flight_available": sequence.link & n["prior_flight_available"].astype(bool),
    }
    swing = {column: n[column] * active for column in CURRENT_COLUMNS[:-1]}
    flight = {tag: n["prior_flight_" + tag] * available["prior_flight_available"] for tag in FLIGHT}
    return n, available, swing, flight


def _families(shot):
    return {name: np.isin(shot, labels) for name, labels in BROAD_GROUPS.items()}


def _impact(sequence):
    current = sequence.center * GRID_METERS
    previous = sequence.opponent_center * GRID_METERS
    # Both sides label left/right relative to their own court. The opponent's x-axis is reversed.
    horizontal = current[:, 0] + previous[:, 0]
    longitudinal = 6.70 + current[:, 1] + previous[:, 1]
    length = np.hypot(horizontal, longitudinal)
    lateral = np.where(sequence.link, horizontal / length, 0.)
    rate = np.where(sequence.link, np.log1p(length / sequence.gap), 0.)
    previous_lateral, previous_rate = (np.where(sequence.window(2), _prior(value), 0.)
                                       for value in (lateral, rate))
    return current, length, lateral, rate, previous_lateral, previous_rate


def _interaction_context(past, now, flight, net_attack):
    incoming_attack = past["attack"] | (flight["attack"] > 0)
    incoming_lift = past["lift"] | (flight["high"] > 0)
    incoming_flat = past["flat"] | (flight["flat"] > 0)
    incoming_soft = past["touch"] | (flight["spin"] > 0)
    current_attack = now["attack"] | net_attack
    current_flat = now["flat"] & ~net_attack
    net_family = now["touch"] | net_attack
    complements = (
        incoming_attack & (now["block"] | now["lift"]),
        incoming_lift & current_attack,
        incoming_flat & current_flat,
        incoming_soft & net_family,
    )
    return (incoming_lift, incoming_flat, incoming_soft, current_attack, net_family,
            dict(zip(EXCHANGES, complements, strict=True)))


def _attack_load(sequence, current_attack, jumps):
    change = sequence.change * GRID_METERS
    rate = np.linalg.norm(change, axis=1) / sequence.cycle_time
    challenge = (current_attack.astype(float) + jumps) * (1 + np.log1p(rate))
    challenge = np.where(sequence.cycle_available, challenge, 0.)
    raw = np.column_stack([sequence.cycle_available, challenge])
    actor, receiver = sequence.earlier_cycle_states(raw, 8.)
    actor_n, actor_pressure = actor.T
    receiver_n, receiver_pressure = receiver.T
    return {
        "actor_latest_attack": challenge,
        "receiver_latest_attack": sequence.past_receiver(challenge),
        "actor_attack_opportunity": np.log1p(actor_n),
        "receiver_attack_opportunity": np.log1p(receiver_n),
    }, {
        "actor_earlier_attack_load": np.log1p(actor_pressure / (1. + actor_n)),
        "receiver_earlier_attack_load": np.log1p(receiver_pressure / (1. + receiver_n)),
    }


def _prior_rally_load(sequence, native):
    known = native["between_known"].astype(bool)
    gap = np.where(known, native["between_gap_s"], 0.)
    elapsed = np.where(known, sequence.elapsed, 0.)
    weight = np.exp(-(gap + elapsed) / 20.)
    history = {}
    context = {
        "prior_annotated_rally_available": known,
        "prior_annotated_rally_gap": np.log1p(gap),
        "elapsed_with_known_prior_rally": np.log1p(elapsed),
    }
    for role in ("actor", "receiver"):
        opportunities = np.where(known, native[f"between_{role}_contacts"], 0.)
        distance = np.where(known, native[f"between_{role}_distance_m"], 0.)
        context[f"{role}_prior_rally_contact_count"] = np.log1p(opportunities)
        history[f"{role}_prior_rally_work_recency"] = np.log1p(distance) * weight
    return context, history


def _feature_blocks(strokes, sequence):
    native, availability, swing, flight = _paired_controls(strokes, sequence)
    known_tags = {**availability}
    prior = _families(sequence.lag_category(sequence.shot, 1))
    current = _families(sequence.shot)
    past_family = {f"prior_family_{name}": present for name, present in prior.items()}
    completed_flight = {f"prior_profile_{name}": amplitude for name, amplitude in flight.items()}
    native_context = {**known_tags, **swing, **completed_flight, **past_family}
    time = np.clip(np.log(sequence.gap / .8), -1.5, 1.5)
    position, length, lateral, incoming, previous_lateral, previous_rate = _impact(sequence)
    timed = {"incoming_log_ratio": time}
    common = {**native_context, **timed, "incoming_chord_rate": incoming}
    net_attack = swing["native_net_attack"] > 0
    lift, flat, soft, attack, net_family, exchanges = _interaction_context(prior, current, flight, net_attack)
    exchange_rate = {f"{name}_x_rate": active * incoming for name, active in exchanges.items()}
    front, rear = position[:, 1] < 0., position[:, 1] > 0.
    overhead = np.isin(sequence.shot, ("smash", "high_clear", "drop"))
    net_interaction = front & net_family
    rear_lift = overhead & lift & rear
    reversal = np.maximum(0., lateral * previous_lateral) * np.minimum(incoming, previous_rate)

    features = {
        "O_time": timed,
        AVAILABILITY_CONTROL: known_tags,
        NATIVE_CONTROL: native_context,
        "swing_form": swing,
        "incoming_family": {**known_tags, **past_family},
        "incoming_profile": completed_flight,
        "chord_static": {**known_tags, **timed, "log_impact_chord": np.where(sequence.link, np.log1p(length), 0.),
                         "absolute_chord_lateral_fraction": np.abs(lateral)},
        "impact_chord": {"incoming_chord_rate": incoming},
        "exchange_main": {**common, **exchanges},
        "flight_exchange": exchange_rate,
        "front_main": {**common, "forecourt": front, "net_family": net_family, "forecourt_net_family": net_interaction},
        "forecourt_intercept": {
            "forecourt_net_family_x_short_time": -time * net_interaction,
            "forecourt_net_family_x_flat_soft_speed": net_interaction * (flat | soft) * incoming,
        },
        "overhead_main": {**common, "rear_court": rear, "overhead_family": overhead, "incoming_lift": lift},
        "overhead_delivery": {
            "rear_overhead_from_lift": rear_lift,
            "rear_jump": rear * swing["native_jump"],
            "slice_compact_x_chord_rate": ((swing["native_slice"] > 0) | (swing["native_compact"] > 0)) * incoming,
        },
        "redirect_main": {
            **common, "previous_chord_rate": previous_rate, "absolute_chord_lateral_fraction": np.abs(lateral),
            "previous_absolute_lateral_fraction": np.abs(previous_lateral),
        },
        "lateral_redirection": {
            "opposed_lateral_exchange_rate": reversal,
            "lateral_redirection_rate": np.abs(lateral + previous_lateral) * incoming,
        },
        "integrated_main": {
            **common, **exchanges, "forecourt": front, "net_family": net_family, "rear_court": rear,
            "overhead_family": overhead, "incoming_lift": lift, "previous_chord_rate": previous_rate,
            "absolute_chord_lateral_fraction": np.abs(lateral),
            "previous_absolute_lateral_fraction": np.abs(previous_lateral),
        },
        "integrated_exchange": {
            **exchange_rate, "forecourt_net_family_x_short_time": -time * net_interaction,
            "rear_overhead_from_lift": rear_lift, "opposed_lateral_exchange_rate": reversal,
        },
    }
    attack_control, attack_history = _attack_load(sequence, attack, swing["native_jump"])
    between_control, between_history = _prior_rally_load(sequence, native)
    features.update(attack_no_dose={**common, **attack_control}, repeated_attack=attack_history,
                    between_no_work={**common, **between_control}, between_rally_work=between_history)
    return features


@dataclass(frozen=True)
class FeatureTransformer:
    """No learned state beyond the scoring model's anchor and residual coefficients."""

    def to_state(self):
        return {"version": 1, "grid_meters": GRID_METERS.tolist(), "predictors": list(PREDICTOR_COLUMNS)}

    @classmethod
    def from_state(cls, state):
        if state != cls().to_state():
            raise ValueError("Unknown stroke-mechanics feature state")
        return cls()

    def transform(self, strokes, models=None, crossfit=False):
        available = tuple(dict.fromkeys((AVAILABILITY_CONTROL, NATIVE_CONTROL, *DIAGNOSTIC_CONTROLS,
                                        *CANDIDATES, *ABLATIONS.values())))
        request = available if models is None else tuple(models)
        if unknown := set(request) - set(available):
            raise ValueError(f"Unknown mechanism blocks: {sorted(unknown)}")
        sequence = _Sequence(strokes)
        blocks = _feature_blocks(strokes, sequence)
        return {
            name: pd.DataFrame({**blocks.get(ABLATIONS.get(name), {}), **blocks[name]},
                               index=sequence.index, dtype=float).reindex(strokes.index)
            for name in request
        }


def fit_features(train_strokes, *, groups=None, group_folds=None):
    """Use declared physical constants and tag mappings, with no fitted lookups."""
    return FeatureTransformer()
