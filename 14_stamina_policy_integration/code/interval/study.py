# Finite time scenarios are learned on the 62 training matches before policy construction.
from pathlib import Path
import sys, os

folder = Path(__file__).resolve().parent
src = folder.parent / "long_short"
sys.path.insert(0, str(src))
workspace = Path(os.environ["INTERVAL_RUN"]).resolve()
from arena import *
from learn import path as observed_path
from functools import lru_cache

out = workspace / "results"
out.mkdir(exist_ok=True)
save = workspace / "cache"
save.mkdir(exist_ok=True)
K = np.array([102.0, 92.6364, 59.211])


def read_ledger(part):
    q = events("M0", part)
    df = pd.read_csv(folder / "fps.csv").set_index("match_id")
    dt = (q.groupby("rally_id").frame_num.shift(-1) - q.frame_num) / q.match_id.map(df.fps)
    q["delta"] = dt
    assert (
        np.isfinite(dt[q.terminal == 0]).all()
        and ((dt[q.terminal == 0] > 0) & (dt[q.terminal == 0] <= 4)).all()
    )
    return q


def code(h, u):
    # candidate shot, last contact zone and target, then last 2 contact zones
    t = u // 16
    zone = u % 16
    return [
        t,
        ((t * 4 + (h % 16) // 4) * 4 + zone // 4),
        ((t * 16 + h % 16) * 16 + zone),
        ((t * 256 + h % 256) * 16 + zone),
    ]


def fit(q):
    v = q[q.terminal == 0]
    assert set(v.split) == {"train"} and len(v) == 26406
    dt = v.delta.to_numpy(float)
    assert np.isclose(np.median(dt), 0.91)
    h = v.state_i.to_numpy(int)
    a = v.action_index.to_numpy(int) * 16 + v.recorded_target_zone.to_numpy(int) - 1
    cat = code(h, a)
    # 0.1 s bins, empirical mean within each bin. Extreme times are pooled in the two tails.
    b = np.digitize(dt, np.arange(0.4, 1.91, 0.1))
    grid = np.bincount(b, weights=dt) / np.bincount(b)
    assert np.isfinite(grid).all()
    tables = []
    for k, sz in zip(cat, [8, 128, 2048, 32768]):
        counts = np.zeros((sz, len(grid)))
        np.add.at(counts, (k, b), 1.0)
        tables.append(counts)
    return grid, tables


def predict(fitdata, h, a):
    grid, tables = fitdata
    for j, (k, tab) in enumerate(zip(code(h, a), tables)):
        cnt = tab[k]
        if j == 0:
            prior = cnt / cnt.sum(-1, keepdims=True)
        else:
            prior = (cnt + 12.0 * prior) / (cnt.sum(-1, keepdims=True) + 12.0)
    return prior


def validate_times(learned, q):
    v = q[q.terminal == 0]
    dt = v.delta.to_numpy(float)
    a = v.action_index.to_numpy(int) * 16 + v.recorded_target_zone.to_numpy(int) - 1
    prob = predict(learned, v.state_i.to_numpy(int), a)
    est = prob @ learned[0]
    quick = learned[1][0]
    base = (quick / quick.sum(-1, keepdims=True)) @ learned[0]
    return dict(
        split=v.split.iat[0],
        n=len(v),
        mae=np.mean(abs(est - dt)),
        mae_fixed=np.mean(abs(0.91 - dt)),
        mae_type=np.mean(abs(base[a // 16] - dt)),
        rmse=np.mean((est - dt) ** 2) ** 0.5,
        mean=dt.mean(),
    )


@lru_cache(None)
def clock():
    learned = fit(read_ledger("train"))
    h, a = np.indices((256, 128))
    prob = predict(learned, h, a)
    return prob, learned[0]


def base_tables(d):
    assert np.allclose(d.ca[1], d.cb[0]) and np.allclose(d.ca[0], d.cb[1])
    # Hitter and receiver indices stay canonical across both actor parities.
    return np.stack((d.ca[1], d.cb[1]))


# All risks computed given natural continuation. hp and rp are per-role marginal
# probabilities. both integrates over the SAME duration for both players.
def risk(d, kind, alpha=1.0, cap=1.25, extra=0.0):
    C = base_tables(d)
    h, a = np.indices(C.shape[1:])
    lift = (a // 16 == 4) | (a // 16 == 7)
    back = a % 16 < 4
    fast = (a // 16 == 1) | (a // 16 == 5) | (a // 16 == 6)
    if kind in ("integrated", "integrated_all", "integrated_mean", "integrated_light"):
        # A common unknown time T for the two roles. Longer times reduce
        # the pressure of a rapid stroke or of chasing a short target.
        # An overhead or underhand clear can also reduce baseline effort.
        P, G = clock()
        front = (a % 16 >= 12) & ~lift
        m = np.where(fast, alpha - 1.0, 0.0)
        inc = np.stack([m, m, np.where(front, np.maximum(m, cap - 1.0), m)])

        def pair(t):
            scale = np.minimum(1.0, 0.91 / t)
            relief = scale if kind == "integrated_all" else np.where(lift, scale, 1.0)
            if kind == "integrated_light":
                scale = scale**2
            x = expit(C[0, None] * relief - K[:, None, None])
            y = expit(C[1, None] * (relief + inc * scale) - K[:, None, None])
            return (x, y, x[:, None] * y[None, :])

        if kind == "integrated_mean":
            return pair((P @ G)[h % 256, a])
        total = None
        for j, t in enumerate(G):
            s = P[h % 256, a, j]
            pp = pair(t)
            if total is None:
                total = [s * p for p in pp]
            else:
                for w, z in zip(total, pp):
                    w += s * z
        return tuple(total)
    if kind in ("multi", "multi_t", "multi_q"):
        # Reduced pressure on lofted shots. Direct attacks add a fixed
        # reaction load; approaching the net adds load in stage two.
        depth = np.array([11, 8, 4, 1], float)
        span = (depth[h % 16 // 4] + depth[a % 16 // 4]) / 22.0
        relief = np.where(lift, 1.0 / (1.0 + 0.36 * span), 1.0)
        if kind == "multi":
            quick = fast.astype(float)
        else:
            prob, g = clock()
            if kind == "multi_q":
                quick = fast * (prob @ (g <= extra).astype(float))[h % 256, a]
            else:
                quick = fast * np.clip((extra + 0.1 - (prob @ g)[h % 256, a]) / 0.2, 0.0, 1.0)
            relief = np.where(lift, np.minimum(1.0, 0.91 / (prob @ g)[h % 256, a]), 1.0)
        base = relief + (alpha - 1.0) * quick
        tired = np.where((a % 16 >= 12) & ~lift, np.maximum(base, cap), base)
        x = expit(C[0, None] * relief - K[:, None, None])
        y = expit(C[1, None] * np.stack([base, base, tired]) - K[:, None, None])
        return x, y, x[:, None] * y[None, :]
    if kind in ("route", "route_free", "route_soft", "route_lat", "route_turn"):
        # Last contact by today's receiver and proposed next contact are on the
        # same side. Use a change of contact zone, not measured running speed.
        depth = np.array([11, 8, 4, 1], float)
        dz = np.abs(depth[h // 16 % 16 // 4] - depth[a % 16 // 4]) / 10.0
        dx = np.abs(depth[h // 16 % 4] - depth[a % 4]) / 10.0
        dist = np.hypot(6.7 * dz, 5.18 * dx) / 6.7
        if kind == "route_lat":
            dist = dx
        if kind == "route_turn":
            dist = dz
        if kind == "route_free":
            span = (depth[h % 16 // 4] + depth[a % 16 // 4]) / 22.0
            short = np.where(lift, 1.0 / (1.0 + 0.36 * span), 1.0)
            gain = np.where(lift, 0.0, np.minimum(1.0, dist))
        else:
            prob, g = clock()
            t = (prob @ g)[h % 256, a]
            raw = (extra / t) ** 2
            short = np.minimum(1.0, raw)
            gain = np.minimum(1.0, dist) * np.clip((raw - 1.0) / 0.25, 0.0, 1.0)
        base = short + alpha * gain
        tired = short + cap * gain
        w = 2.5 if kind == "route_soft" else 1.0
        x = expit(C[0, None] * short - K[:, None, None])
        y = expit((C[1, None] * np.stack([base, base, tired]) - K[:, None, None]) / w)
        return x, y, x[:, None] * y[None, :]
    if kind in ("tired", "front", "shift", "tired_avg", "tired_dist", "resist"):
        # Extra pressure from quick movements only at the third consecutive effort.
        # Neither player has this penalty in state zero. Limit the extra load to
        # the receiver. The same role rule applies on every turn.
        def stages(factor):
            plain = np.minimum(1.0, factor)
            x = expit(C[0, None] * plain - K[:, None, None])
            multi = np.stack([plain, plain, factor])
            y = expit(C[1, None] * multi - K[:, None, None])
            return x, y, x[:, None] * y[None, :]

        if kind in ("tired", "tired_avg", "tired_dist", "resist"):
            prob, g = clock()
            ref = extra or 0.91
            fac = np.minimum(cap, (ref / g) ** alpha)
            if kind == "tired_avg":
                return stages((prob @ fac)[h % 256, a])
            if kind == "tired_dist":
                res = None
                for i, f in enumerate(fac):
                    pr = prob[h % 256, a, i]
                    v = stages(np.broadcast_to(f, h.shape))
                    if res is None:
                        res = [z * pr for z in v]
                    else:
                        for w, z in zip(res, v):
                            w += pr * z
                return tuple(res)
            factor = np.minimum(cap, (ref / (prob @ g)[h % 256, a]) ** alpha)
            if kind == "resist":
                # Preserve the original limits before the third effort
                # except for relief on clears.
                factor = np.where(lift, np.minimum(1.0, factor), np.maximum(1.0, factor))
            return stages(factor)
        front = a % 16 >= 12
        depth = np.array([11, 8, 4, 1], float)
        span = (depth[h % 16 // 4] + depth[a % 16 // 4]) / 22.0
        reach = np.abs(depth[h // 16 % 16 // 4] - depth[a % 16 // 4]) / 10.0
        press = np.where(front | fast, cap, 1.0) if kind == "front" else (1.0 + (cap - 1.0) * reach)
        return stages(np.where(lift, 1.0 / (1.0 + alpha * span), press))
    if kind in ("pace", "receive", "relief", "pace_dist"):
        prob, g = clock()
        interval = (prob @ g)[h % 256, a]
        ref = extra or 0.91

        def scale(t):
            factor = np.minimum(cap, (ref / t) ** alpha)
            if kind == "receive":
                return C * np.stack((np.minimum(1.0, factor), factor))
            if kind == "relief":
                factor = np.where(lift, np.minimum(1.0, factor), 1.0)
            return C * factor

        if kind == "pace_dist":
            return mix(C, prob[h % 256, a], g, scale)
        return fromcost(scale(interval))
    if kind in ("arc", "pace_free", "band", "boost"):
        # Distance between zone centres in the longitudinal direction,
        # normalized by the deepest pair. Depth weights are 1:2:2:1.
        depth = np.array([11, 8, 4, 1], float)
        span = (depth[h % 16 // 4] + depth[a % 16 // 4]) / 22.0
        if kind == "arc":
            relief = 1.0 / (1.0 + alpha * span)
        elif kind == "band":
            relief = np.where(back, alpha, 1.0)
        else:
            relief = alpha
        # Test an optional urgency multiplier for direct attacking strokes.
        factor = np.where(lift, relief, np.where(fast, cap, 1.0))
        if kind == "boost":
            factor = np.where(lift, relief, cap)
        return fromcost(C * np.stack([np.minimum(1.0, factor), factor]))
    if kind.startswith("time") or kind == "mean":
        p, g = clock()
        pred = p @ g
        if kind == "mean":
            factor = np.minimum(cap, (0.91 / pred[h % 256, a]) ** alpha)
            return fromcost(C * factor)
        # Marginalize time without observing the next contact.
        p = p[h % 256, a]

        def adjust(t):
            factor = np.minimum(cap, (0.91 / t) ** alpha)
            if kind == "time_lift":
                factor = np.where(lift, factor, 1.0)
            if kind == "time_mix":
                factor = 1.0 + extra * (factor - 1.0)
            return C * factor

        return mix(C, p, g, adjust)
    if kind == "base":
        return fromcost(C)
    if kind == "lift":
        return fromcost(C * np.where(lift, alpha, 1.0))
    if kind == "deep":
        return fromcost(C * np.where(lift & back, alpha, 1.0))
    if kind == "levels":
        # Independent of all clock information in the short-term correction.
        # For overhead and underhand clears, the capacity drop in state 2
        # can be less severe and single-stroke baseline allowance can be higher.
        k = K[:, None, None] + np.where(lift, np.array([cap, cap, alpha])[:, None, None], 0.0)
        return fromcost(C, k, 1.0)
    raise ValueError(kind)


def fromcost(eff, k=K[:, None, None], width=1.0):
    pp = expit((eff[:, None] - k) / width)
    return pp[0], pp[1], pp[0, :, None] * pp[1, None, :]


def mix(C, p, g, adjust):
    m = np.zeros((2, 3, 4096, 128))
    both = np.zeros((3, 3, 4096, 128))
    for j, t in enumerate(g):
        pr = p[:, :, j]
        pp = expit(adjust(t)[:, None] - K[:, None, None])
        m += pp * pr
        both += pr * pp[0, :, None] * pp[1, None, :]
    return m[0], m[1], both


def at(tab, r, h, u, sa, sb):
    H, B, J = tab
    return (
        (H[sa, h, u], B[sb, h, u], J[sa, sb, h, u]) if r else (B[sa, h, u], H[sb, h, u], J[sb, sa, h, u])
    )


def packed(d, tab):
    off, act, nxt, ia, ib = d.edges
    h = np.repeat(np.arange(8192), np.diff(off)) % 4096
    n = len(act)
    p = np.empty((9, n, 2), np.float64)
    for a in range(3):
        for b in range(3):
            for r, sl in [(0, slice(0, off[4096])), (1, slice(off[4096], n))]:
                f, g, j = at(tab, r, h[sl], act[sl], a, b)
                p[a * 3 + b, sl, 0] = g - 0.5 * j
                p[a * 3 + b, sl, 1] = np.clip(1.0 - f - g + j, 0.0, 1.0)
    return p


def case(tab, key=(12, 13, 2, 4, 4, 2)):
    x, y, z, t, w, s = key
    i = (x - 1) * 256 + (y - 1) * 16 + z - 1
    return tab[1][s, i, t * 16 + w - 1]
