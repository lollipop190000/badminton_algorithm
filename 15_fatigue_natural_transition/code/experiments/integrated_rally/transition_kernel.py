"""Train-only shot probabilities and conditional joint movement from real contacts."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

import legacy_kernel as legacy
from rally_data import KEY, RALLY_KEY, SHOT_NAMES, observed_movement, read_budgets

EVENTS = ("L0", "W1", "C2")
N_SHOTS = len(SHOT_NAMES)
N_ZONES = 16
N_STATES = N_ZONES**3
BACKOFF = (1, 16, 256, N_STATES)
MIN_DONORS = 6
STAGES = np.array([4, 8, 15])
GEOMETRY = tuple(f"{role}_{part}_{axis}" for role in ("actor", "receiver") for part in ("start", "end") for axis in "xy")
DELTAS = tuple(f"{role}_d{axis}" for role in ("actor", "receiver") for axis in "xy")


class Movement(NamedTuple):
    zone: np.ndarray
    dt: np.ndarray
    actor_dx: np.ndarray
    actor_dy: np.ndarray
    receiver_dx: np.ndarray
    receiver_dy: np.ndarray
    actor_start_x: np.ndarray
    actor_start_y: np.ndarray
    actor_end_x: np.ndarray
    actor_end_y: np.ndarray
    receiver_start_x: np.ndarray
    receiver_start_y: np.ndarray
    receiver_end_x: np.ndarray
    receiver_end_y: np.ndarray
    actor_cost_m0: np.ndarray
    receiver_cost_m0: np.ndarray
    actor_cost_m3: np.ndarray
    receiver_cost_m3: np.ndarray
    support: np.ndarray


def training_transitions(contacts):
    """Use completed trajectories within whole, contiguous, train-only rallies."""
    if not len(contacts) or not contacts.split.eq("train").all() or contacts.duplicated(KEY).any():
        raise ValueError("Fit only to unique contacts in the released training matches")
    frame = contacts.sort_values(KEY, kind="stable").reset_index(drop=True)
    group = frame.groupby(RALLY_KEY, sort=False)
    shifted = tuple(group.zone.shift(k) for k in (3, 2, 1))
    state = (shifted[0]-1)*256 + (shifted[1]-1)*16 + shifted[2] - 1
    actor = frame.actor_a.fillna(False).to_numpy(bool)
    metadata = frame[KEY + ["zone"]].copy()
    metadata["state_i"] = state
    metadata["action"] = frame.shot.map(dict(zip(SHOT_NAMES, range(N_SHOTS))))
    metadata["event"] = frame.event.map(dict(zip(EVENTS, range(len(EVENTS)))))
    metadata["dt"] = group.time.shift(-1) - frame.time
    metadata["exact_edge"] = (group.stroke_no.shift(-1)-frame.stroke_no).eq(1) & frame.actor_a.ne(
        group.actor_a.shift(-1)).fillna(False)
    for role, own, other in (("actor", "a", "b"), ("receiver", "b", "a")):
        for axis in "xy":
            first, second = f"{own}_{axis}", f"{other}_{axis}"
            start = np.where(actor, frame[first], frame[second])
            end = np.where(actor, group[first].shift(-1), group[second].shift(-1))
            metadata[f"{role}_start_{axis}"] = start
            metadata[f"{role}_end_{axis}"] = end
            metadata[f"{role}_d{axis}"] = end - start
    stage = frame.stroke_no.eq(group.cumcount()+1) & frame.actor_a.notna() & np.isfinite(frame.time)
    stage &= frame.stroke_no.eq(1) | (group.time.diff().gt(0) & frame.actor_a.ne(group.actor_a.shift()).fillna(False))
    usable = stage.groupby([frame[k] for k in RALLY_KEY], sort=False).transform("all")
    usable &= frame.stroke_no.ge(4) & metadata[["action", "event"]].notna().all(axis=1)
    usable &= np.logical_and.reduce([past.between(1, 16) for past in shifted])
    result = metadata.loc[usable].copy()
    result[["state_i", "action", "event"]] = result[["state_i", "action", "event"]].astype(int)
    start, end = (result[[f"{r}_{part}_{axis}" for r in ("actor", "receiver") for axis in "xy"]]
                  .to_numpy(float).reshape(-1,2,2) for part in ("start", "end"))
    observed, _ = observed_movement(start, end, result.dt)
    result["geometry_valid"] = observed
    return result.reset_index(drop=True)


def _positive_table(counts, pseudo_counts):
    augmented = counts + pseudo_counts
    return augmented / augmented.sum(axis=-1, keepdims=True)


def probability_tables(rows):
    shape = (N_STATES, N_SHOTS, len(EVENTS))
    counts = np.zeros(shape, dtype=float)
    np.add.at(counts, (rows.state_i, rows.action, rows.event), 1.)
    current = None
    for width, weight in zip(BACKOFF, (3., 12., 20., 25.)):
        sub = counts.reshape(-1, width, N_SHOTS, len(EVENTS)).sum(axis=0)
        parent = (np.ones_like(sub) / (N_SHOTS * len(EVENTS)) if current is None
                  else current[np.arange(width) % len(current)])
        joint = _positive_table(sub.reshape(width, -1), (weight * parent).reshape(width,-1))
        current = joint.reshape(width, N_SHOTS, len(EVENTS))
    timed_counts = np.zeros((4, *shape), dtype=float)
    levels = np.searchsorted(STAGES, rows.stroke_no, side="left")
    np.add.at(timed_counts, (levels, rows.state_i, rows.action, rows.event), 1.)
    timed_prior = (25. * current).reshape(1, N_STATES, -1)
    timed = _positive_table(timed_counts.reshape(4, N_STATES, -1), timed_prior).reshape(4, *shape)
    return current.sum(axis=-1), _positive_table(current, 0.), timed.sum(axis=-1), _positive_table(timed, 0.)


@dataclass(frozen=True)
class Patches:
    """Vectorized routing from a state/action to a contiguous donor interval."""
    route_start: np.ndarray
    route_size: np.ndarray
    donors: np.ndarray
    zones: np.ndarray

    @classmethod
    def fit(cls, rows, zone_conditioned):
        group_size = N_SHOTS * (N_ZONES if zone_conditioned else 1)
        group = rows.action.to_numpy(int)
        if zone_conditioned:
            group = group * N_ZONES + rows.zone.to_numpy(int) - 1
        state = rows.state_i.to_numpy(int)
        route_start = np.zeros(N_STATES*group_size, dtype=int)
        route_size = np.zeros_like(route_start)
        donor_order, offset = [], 0
        for width in BACKOFF:
            table = (state % width) * group_size + group
            count = np.bincount(table, minlength=width*group_size)
            start = np.cumsum(count)-count+offset
            suffix = np.arange(N_STATES*group_size) % (width*group_size)
            n = count[suffix]
            supported = n >= (1 if width == 1 else MIN_DONORS)
            route_start[supported] = start[suffix][supported]
            route_size[supported] = n[supported]
            order = np.argsort(table, kind="stable")
            donor_order.append(order)
            offset += len(order)
        pool = np.concatenate(donor_order)
        zone_counts = np.zeros((N_STATES * group_size, N_ZONES)) if not zone_conditioned else np.empty((0, 16))
        if not zone_conditioned:
            for begin, n in set(zip(route_start, route_size)):
                if n:
                    matched = (route_start == begin) & (route_size == n)
                    counts = np.bincount(rows.zone.to_numpy(int)[pool[begin:begin+n]]-1, minlength=N_ZONES)
                    zone_counts[matched] = counts / n
            zone_counts = zone_counts.reshape(N_STATES, N_SHOTS, N_ZONES)
        return cls(route_start, route_size, pool, zone_counts)

    def draw(self, keys, u):
        size = self.route_size[keys]
        if np.any(size == 0):
            raise ValueError("No train donor for the requested action/destination")
        return self.donors[self.route_start[keys]+(u*size).astype(int)], size


class TransitionKernel:
    def __init__(self, rows, donors, published):
        self.action, self.event, self.timed_action, self.timed_event = probability_tables(rows)
        self.patches = Patches.fit(donors, False)
        self.by_zone = Patches.fit(donors, True)
        self.donor_data = donors[["zone", "dt", *DELTAS, *GEOMETRY]].to_numpy(float)
        self.training_matches = tuple(sorted(rows.match_id.unique()))
        self.published = published
        self.coverage = {"train_transitions": len(rows), "movement_donors": len(donors),
                         "movement_donors_by_action": donors.groupby("action").size().to_dict()}
        self._typical, self._pressure = {}, np.zeros((N_SHOTS, 2))
        dist = np.linalg.norm(donors[list(DELTAS)].to_numpy().reshape(-1,2,2), axis=2)
        prefix = np.vstack([np.zeros(2), dist[self.by_zone.donors].cumsum(axis=0)])
        start, count = self.by_zone.route_start, self.by_zone.route_size
        means = (prefix[start+count]-prefix[start])/np.maximum(count,1)[:,None]
        self._zone_distance = means.reshape(N_STATES,N_SHOTS,N_ZONES,2)
        self.receiver_distance_median = float(np.median(dist[:,1][dist[:,1]>0])) if np.any(dist[:,1]>0) else 1.
        for action, frame in donors.groupby("action"):
            deltas = frame[list(DELTAS)].to_numpy().reshape(-1,2,2)
            self._pressure[action] = np.median(np.linalg.norm(deltas,axis=2)/frame.dt.to_numpy()[:,None],axis=0)
        self.cstar = 1.
        if published:
            raw = {}
            for mode, environments in published.items():
                cost = legacy.edge_cost(environments["A"], donors.state_i.to_numpy(int), donors.action.to_numpy(int),
                                        donors.zone.to_numpy(int), True)
                raw[mode] = cost
                aggregate = pd.DataFrame(cost).assign(action=donors.action).groupby("action").mean()
                self._typical[mode] = aggregate.reindex(range(N_SHOTS)).to_numpy(float)
            rate = raw["m3"] / (read_budgets()["m3"] * donors.dt.to_numpy()[:,None])
            self.cstar = float(np.median(rate[rate>0]))

    @staticmethod
    def _stage(stage):
        return np.searchsorted(STAGES, stage, side="left")

    def action_prob(self, state_ids, stage=None):
        return self.action[state_ids] if stage is None else self.timed_action[self._stage(stage), state_ids]

    def event_prob(self, state_ids, shots, stage=None):
        return self.event[state_ids, shots] if stage is None else self.timed_event[self._stage(stage), state_ids, shots]

    def typical_cost(self, shots, model_id=None):
        if model_id is None:
            return np.stack([self.typical_cost(shots, model_id=mode) for mode in ("m0","m3")], axis=-1)
        mode = legacy.model_name(model_id)
        if mode not in self._typical:
            return np.zeros(np.shape(shots)+(2,))
        return self._typical[mode][shots]

    def motion_pressure(self, state_ids, shots, stage=None):
        return self._pressure[shots]

    def zone_prob(self, state_ids, shots):
        return self.patches.zones[state_ids, shots]

    def zone_distance(self, state_ids, shots):
        return self._zone_distance[state_ids, shots]

    def _cost(self, mode, states, shots, zones, actor_a=True):
        if self.published:
            return legacy.edge_cost(self.published[mode]["A"], states, shots, zones, actor_a).T
        return np.zeros((2, len(states)))

    def terminal_cost(self, state_ids, shots, model_id="m3", actor_a=True):
        if not self.published:
            return np.zeros(np.shape(shots)+(2,))
        return legacy.swing_cost(self.published[legacy.model_name(model_id)]["A"], state_ids, shots, actor_a)

    def draw_movement(self, state_ids, shots, u, zones=None):
        states, shots, u = np.broadcast_arrays(np.asarray(state_ids, int), np.asarray(shots, int), np.asarray(u, float))
        if (states.ndim != 1 or np.any((states<0)|(states>=N_STATES)) or np.any((shots<0)|(shots>=N_SHOTS))
                or not (np.isfinite(u) & (u>=0) & (u<1)).all()):
            raise ValueError("Movement draws require valid one-dimensional state, action and random arrays")
        key = states*N_SHOTS+shots
        if zones is None:
            index, support = self.patches.draw(key, u)
        else:
            zones = np.broadcast_to(zones, key.shape)
            if not ((zones>=1)&(zones<=N_ZONES)).all():
                raise ValueError("Zones are 1..16")
            key = key*N_ZONES+zones.astype(int)-1
            index, support = self.by_zone.draw(key, u)
        z, dt, *geometry = self.donor_data[index].T
        z = z.astype(int)
        costs = [self._cost(mode, states, shots, z) for mode in ("m0","m3")]
        return Movement(z, dt, *geometry, *costs[0], *costs[1], support)

    def published_action_prob(self, state_ids, actor_a):
        return legacy.policy_joint(self.published["m0"]["A"], state_ids, actor_a).sum(axis=-1)

    def published_event_prob(self, state_ids, shots, actor_a, spent_a, spent_b, model_id="m3", *, environment="A"):
        return self.published[legacy.model_name(model_id)][environment].hazards_at(
            state_ids, np.asarray(actor_a, dtype=int), shots, spent_a, spent_b)

    def published_zone_prob(self, state_ids, shots, actor_a):
        p = legacy.policy_joint(self.published["m0"]["A"], state_ids, actor_a)
        chosen = np.take_along_axis(p, np.asarray(shots)[:,None,None], axis=1)[:,0,:]
        mass = chosen.sum(axis=-1, keepdims=True)
        return np.divide(chosen, mass, out=np.zeros_like(chosen), where=mass>0.)

    def published_draw(self, state_ids, shots, actor_a, u, model_id="m3"):
        probability = self.published_zone_prob(state_ids, shots, actor_a)
        if np.any(probability.sum(axis=-1) <= 0):
            raise ValueError("The selected archived action lies outside its support mask")
        cdf = probability.cumsum(axis=1)
        cdf[:,-1] = 1.
        z = (u[:,None]>=cdf).sum(axis=1)+1
        costs = [self._cost(mode, state_ids, shots, z, actor_a) for mode in ("m0", "m3")]
        nan = np.full(len(z),np.nan)
        return Movement(z, nan, *(nan for _ in range(12)), *costs[0], *costs[1], np.zeros(len(z),int))


def fit_kernel(train, *, include_published=True):
    rows = training_transitions(train)
    support = rows.event.eq(2) & rows.exact_edge & rows.zone.between(1,N_ZONES) & rows.geometry_valid
    donors = rows.loc[support].copy().reset_index(drop=True)
    if donors.action.nunique() != N_SHOTS:
        raise ValueError("Every action needs a training movement donor")
    published = {mode: legacy.environment_pair(mode) for mode in ("m0","m3")} if include_published else {}
    return TransitionKernel(rows, donors, published)
