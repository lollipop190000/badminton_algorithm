from dp import *
from dataclasses import dataclass


@dataclass
class Policy:
    rule: Rule
    v: np.ndarray
    step: float


def train(d, rule, n, linear=False, upper=None, log=False):
    v, step = solve(d, rule, n, linear, upper, log)
    return Policy(rule, v, step)


@njit(cache=True, inline="always")
def qfail(t, c, s, T, p, r, peak, width, drag, drop, bucket, curve, deep, family):
    if p < 0:
        return 1.0 if t + c >= T else 0.0
    base = 1.0
    if p > 0:
        base = np.exp(-0.6931471805599453 * (((t + c) / (r * T)) ** p - (t / (r * T)) ** p))
    if peak > 0:
        z = t / T if curve == 1 else min(1.0, t / T) ** curve
        last = 3 if family == 7 or family == 8 else 2
        mid = peak * (1.0 - drop * s) * max(0.4 if curve == 1 else 0.15, 1.0 - drag * z) - (
            deep if deep > 0 and s == last else bucket * s
        )
        base /= 1.0 + np.exp((c - mid) / width)
    return 1.0 - base


@njit(cache=True, inline="always")
def next3(s, c, cut, recovery, bucket, family):
    if family == 1:
        return min(2, max(0, s + (1 if c >= cut else (-1 if c <= recovery else 0))))
    if family == 2:
        return min(2, s + 1) if c >= cut else (0 if c <= recovery else s)
    if family == 3:
        return 2 if c >= cut else max(0, s - 1)
    if family == 4:
        return 2 if c >= cut else (0 if c <= recovery else max(0, s - 1))
    if family == 5 or family == 6:
        return 2 if s > 0 and c >= recovery else (1 if (c >= cut or (s == 2 and family == 6)) else 0)
    if family == 7 or family == 8:
        return (
            min(3, s + 1)
            if c >= cut
            else ((0 if family == 7 else max(0, s - 1)) if c <= recovery else s)
        )
    return min(2, max(0, s + int(np.rint((c - recovery) / bucket))))


@njit(cache=True, parallel=True)
def decision(v, step, T, history, prev, da, db, sa, sb, md, ed, ca, cb, cnt, par, ta, tb):
    power, scale, peak, width, drag, cut, recovery, drop, bucket, curve, family, deep = par
    mass, odds, bs, gs, pen, prob = md
    off, act, nxt, ia, ib = ed
    n = v.shape[0] - 1
    m = (
        4
        if family == 7 or family == 8
        else (3 if bucket > 0.0 or family > 0.0 else (2 if drop > 0.0 else 1))
    )
    rec = np.empty(len(history), np.int64)
    for j in prange(len(rec)):
        h = history[j]
        z = prev[j]
        x = da[j]
        y = db[j]
        a = sa[j]
        b = sb[j]
        best = -1
        value = -1e10
        bc = 1e10
        old = -1
        for row in range(off[4096 + h], off[4097 + h]):
            u = act[row]
            t = u // 16
            if old != t:
                old = t
                immed = (
                    mass[1, h, t] / (1.0 + np.exp(-odds[1, h, t] + bs[t] * x - gs[t] * y))
                    - pen[h % 16, z, t]
                )
                tail = 1.0 - mass[1, h, t]
            C = ca[1, h, u]
            F = cb[1, h, u]
            fa = qfail(x, C, a, ta, power, scale, peak, width, drag, drop, bucket, curve, deep, family)
            fb = qfail(y, F, b, tb, power, scale, peak, width, drag, drop, bucket, curve, deep, family)
            fut = fb * (1.0 - fa * 0.5)
            if fa < 1.0 and fb < 1.0:
                if power < 0.0:
                    tx = (ta - (x + C)) * n / ta
                    ty = (tb - (y + F)) * n / tb
                else:
                    tx = min((x + C) / step, n)
                    ty = min((y + F) / step, n)
                ix = min(int(tx), n - 1)
                iy = min(int(ty), n - 1)
                ax = tx - ix
                by = ty - iy
                k = nxt[row]
                if m == 2:
                    A = 1 if C >= cut or (a > 0 and C >= recovery) else 0
                    B = 1 if F >= cut or (b > 0 and F >= recovery) else 0
                    k += 65536 * (A * m + B)
                if m >= 3:
                    A = next3(a, C, cut, recovery, bucket, family)
                    B = next3(b, F, cut, recovery, bucket, family)
                    k += 65536 * (A * m + B)
                q = (1.0 - ax) * ((1.0 - by) * v[ix, iy, k] + by * v[ix, iy + 1, k]) + ax * (
                    (1.0 - by) * v[ix + 1, iy, k] + by * v[ix + 1, iy + 1, k]
                )
                fut += (1.0 - fa) * (1.0 - fb) * q
            sc = immed + tail * fut
            if sc > value + 1e-12 or (
                abs(sc - value) <= 1e-12
                and (C < bc - 1e-12 or (abs(C - bc) <= 1e-12 and cnt[h, u] > cnt[h, best]))
            ):
                value = sc
                best = u
                bc = C
        rec[j] = best
    return rec


def choose(d, pol, h, prev, da, db, sa, sb):
    ta, tb = getattr(pol, "limits", (d.T, d.T))
    return decision(
        pol.v,
        pol.step,
        d.T,
        h,
        prev,
        da,
        db,
        sa,
        sb,
        d.modeldata,
        d.edges,
        d.ca,
        d.cb,
        d.cnt,
        tuple(map(float, pol.rule[1:])),
        ta,
        tb,
    )


def init_short(rule, op):
    s = np.zeros(op.shape[:2], dtype=np.int32)
    for t in range(3):
        s = newstate(rule, op[:, :, t], s)
    return s
