from base import *
from typing import NamedTuple


class Rule(NamedTuple):
    name: str
    power: float = 0.0  # conditional cumulative hazard
    scale: float = 1.0
    peak: float = 0.0
    width: float = 6.0
    drag: float = 0.0
    cut: float = 52.0
    recovery: float = 34.0
    drop: float = 0.0
    bucket: float = 0.0  # 3-level short debt, tick size
    curve: float = 1.0
    family: float = 0.0
    deep: float = 0.0

    @property
    def m(self):
        return (
            4
            if self.family in (7, 8)
            else (3 if self.bucket > 0 or self.family > 0 else (2 if self.drop > 0 else 1))
        )


hard = Rule("hard", -1.0)
free = Rule("free")


def cap(rule, T):
    if rule.power < 0:
        return T
    if rule.power == 0:
        return T * 2.5
    return T * rule.scale * min(2.4, 16 ** (1 / rule.power))


def hazard(rule, T, d, c, s):
    if rule.power < 0:
        return (d + c >= T).astype(float)
    if rule.power > 0:
        p = rule.power
        r = rule.scale * T
        log_h = np.log(2.0) * (((d + c) / r) ** p - (d / r) ** p)
    else:
        log_h = 0.0 * c
    if rule.peak > 0:
        z = d / T if rule.curve == 1 else (np.minimum(1.0, d / T) ** rule.curve)
        reduction = np.where(s == 2, rule.deep, rule.bucket * s) if rule.deep > 0 else rule.bucket * s
        if rule.family in (7, 8):
            reduction = np.where(s == 3, rule.deep, rule.bucket * s)
        k = (
            rule.peak
            * (1.0 - rule.drop * s)
            * np.maximum(0.4 if rule.curve == 1 else 0.15, 1.0 - rule.drag * z)
            - reduction
        )
        log_h = log_h + np.logaddexp(0.0, (c - k) / rule.width)
    return -np.expm1(-log_h)


def newstate(rule, c, s):
    if rule.m == 1:
        return np.zeros_like(c, dtype=np.int32)
    if rule.family == 1:
        return np.clip(s + np.where(c >= rule.cut, 1, np.where(c <= rule.recovery, -1, 0)), 0, 2).astype(
            np.int32
        )
    if rule.family == 2:
        return np.where(c >= rule.cut, np.minimum(2, s + 1), np.where(c <= rule.recovery, 0, s)).astype(
            np.int32
        )
    if rule.family == 3:
        return np.where(c >= rule.cut, 2, np.maximum(s - 1, 0)).astype(np.int32)
    if rule.family == 4:
        return np.where(c >= rule.cut, 2, np.where(c <= rule.recovery, 0, np.maximum(s - 1, 0))).astype(
            np.int32
        )
    if rule.family in (5, 6):
        loaded = (s > 0) & (c >= rule.recovery)
        return np.where(
            loaded, 2, np.where((c >= rule.cut) | ((s == 2) & (rule.family == 6)), 1, 0)
        ).astype(np.int32)
    if rule.family in (7, 8):
        return np.where(
            c >= rule.cut,
            np.minimum(3, s + 1),
            np.where(c <= rule.recovery, 0 if rule.family == 7 else np.maximum(s - 1, 0), s),
        ).astype(np.int32)
    if rule.m == 3:
        return np.clip(s + np.rint((c - rule.recovery) / rule.bucket), 0, 2).astype(np.int32)
    return ((c >= rule.cut) | ((s > 0) & (c >= rule.recovery))).astype(np.int32)


def setup(d):
    if hasattr(d, "edges"):
        return
    k = d.k
    d.ca = np.ascontiguousarray(k.costs.cost_a.reshape(2, 4096, 128).astype(float))
    d.cb = np.ascontiguousarray(k.costs.cost_b.reshape(2, 4096, 128).astype(float))
    d.cnt = k.counts
    d.smask = k.masks
    d.opp = np.ascontiguousarray(d.joint.transpose(0, 2, 1))
    d.mass = k.terminal_mass.astype(float)
    d.odds = k.log_odds.astype(float)
    d.sa = k.self_slope.copy()
    d.sb = k.opp_slope.copy()
    d.pen = np.ascontiguousarray(d.pen)
    act = np.where(np.vstack((np.ones((4096, 128), bool), k.masks)))
    key, action = act
    off = np.r_[0, np.cumsum(np.bincount(key))]
    x = d.ca.reshape(-1, 128)[key, action]
    y = d.cb.reshape(-1, 128)[key, action]
    costs, idx = np.unique(np.r_[x, y], return_inverse=True)
    assert len(costs) < 65536
    aa, bb = np.split(idx, 2)
    h = key % 4096
    nxt = ((key >= 4096) * 32768 + (h % 256) * 16 + action % 16 + (action // 16) * 4096).astype("int32")
    d.edges = (off, action.astype("int32"), nxt, aa.astype("int32"), bb.astype("int32"))
    d.costs = costs
    d.count = d.mass.shape[1] * 16
    d.modeldata = (d.mass, d.odds, d.sa, d.sb, d.pen, d.opp)
