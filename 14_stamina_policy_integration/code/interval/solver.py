from study import *


@njit(cache=True, fastmath=True)
def cell(v, i, j, sa, sb, step, md, ed, ht, idx, inc, pr, fr, linear):
    mass, odds, bs, gs, pen, prob = md
    off, act, nxt, ia, ib = ed
    m = 3
    size = 65536
    n = v.shape[0] - 1
    val = v[i, j]
    dmax = 0.0
    ww = np.empty(8)
    best = np.empty(8)
    ev = np.empty(8)
    costbase = (sa * m + sb) * size
    for hs in range(8192):
        turn = hs >> 12
        hist = hs & 4095
        a = i * step if turn == 1 else j * step
        b = j * step if turn == 1 else i * step
        for t in range(8):
            z = odds[turn, hist, t] - bs[t] * a + gs[t] * b
            ww[t] = mass[turn, hist, t] / (1.0 + np.exp(-z if turn == 1 else z))
            best[t] = -100.0
            ev[t] = 0.0
        for e in range(off[hs], off[hs + 1]):
            u = ia[e]
            w = ib[e]
            s = act[e]
            t = s >> 4
            cont, survive = ht[sa * 3 + sb, e, 0], ht[sa * 3 + sb, e, 1]
            if survive > 1e-13:
                k = nxt[e] + idx[sa, u] + inc[sb, w]
                x = min(i + pr[u], n)
                y = min(j + pr[w], n)
                if linear:
                    x1 = min(x + 1, n)
                    y1 = min(y + 1, n)
                    ax = fr[u]
                    by = fr[w]
                    q = (1.0 - ax) * ((1.0 - by) * v[x, y, k] + by * v[x, y1, k]) + ax * (
                        (1.0 - by) * v[x1, y, k] + by * v[x1, y1, k]
                    )
                else:
                    q = v[x, y, k]
                cont += survive * q
            sc = ww[t] + (1 - mass[turn, hist, t]) * cont
            if turn == 1:
                if sc > best[t]:
                    best[t] = sc
            else:
                for l in range(8):
                    ev[l] += prob[hist & 255, s, l] * sc
        if turn == 1:
            for l in range(8):
                acc = -100.0
                for t in range(8):
                    acc = max(acc, best[t] - pen[hist & 15, l, t])
                k = costbase + hist + l * 4096
                dmax = max(dmax, abs(val[k] - acc))
                val[k] = acc
        else:
            for l in range(8):
                k = costbase + hist + (l + 8) * 4096
                dmax = max(dmax, abs(val[k] - ev[l]))
                val[k] = ev[l]
    return dmax


@njit(cache=True, parallel=True)
def diag(v, diagonal, step, md, ed, ht, idx, inc, pr, fr, linear):
    n = v.shape[0] - 1
    m = 3
    low = max(0, diagonal - n)
    high = min(n, diagonal)
    err = np.zeros(high - low + 1)
    for i in prange(low, high + 1):
        j = diagonal - i
        repeat = (i == n and j == n) or (linear and step > 9.5885 and (i == n or j == n or step > 11.64))
        for it in range(400):
            residual = 0.0
            for sa in range(m):
                for sb in range(m):
                    residual = max(
                        residual, cell(v, i, j, sa, sb, step, md, ed, ht, idx, inc, pr, fr, linear)
                    )
            if not repeat or residual < 2e-7:
                break
        if repeat:
            err[i - low] = residual
    return err.max()


def solve(d, ht, n=10, linear=True, upper=None, log=True):
    rule = MAIN
    setup(d)
    b = cap(rule, d.T) if upper is None else upper
    step = b / n
    m = rule.m
    costs = d.costs

    idx = np.empty((m, len(costs)), np.int32)
    for s in range(m):
        idx[s] = newstate(rule, costs, s) * 65536

    if linear:
        pr = (costs / step).astype(np.int32)
        fr = costs / step - pr
    else:
        pr = np.rint(costs / step).astype(np.int32).clip(min=1)
        fr = costs * 0.0
    v = np.full((n + 1, n + 1, 65536 * m * m), 0.5, np.float32)
    ed = d.edges
    md = d.modeldata
    left = idx * m
    st = time.time()
    worst = 0.0
    for l in range(2 * n, -1, -1):
        err = diag(v, l, step, md, ed, ht, left, idx, pr, fr, linear)
        worst = max(err, worst)
        if log and l % 10 == 0:
            print(rule.name, l, round(time.time() - st, 1), flush=True)
    assert worst < 1e-6, (worst, rule)
    return Policy(rule, v, step)


@njit(cache=True, parallel=True)
def decision(v, step, T, history, prev, da, db, sa, sb, md, ed, ca, cb, cnt, par, ta, tb, ht):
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
            fut = ht[a * 3 + b, row, 0]
            survive = ht[a * 3 + b, row, 1]
            if survive > 1e-13:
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
                fut += survive * q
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


def pick(d, pol, ht, h, prev, da, db, sa, sb):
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
        ht,
    )


def residual(d, p, tab, ht, seed=90134):
    u = p.rule
    v = p.v
    n = v.shape[0] - 1
    m = u.m
    rng = np.random.default_rng(seed)
    q = 1024
    h, l, i, j, a, b = [rng.integers(sz, size=q) for sz in (4096, 8, n + 1, n + 1, m, m)]
    err = 0.0
    for turn in [0, 1]:
        A = d.ca[turn, h]
        B = d.cb[turn, h]
        x = i[:, None] * p.step
        y = j[:, None] * p.step
        ah, bh, both = at(tab, turn, h[:, None], np.arange(128)[None, :], a[:, None], b[:, None])
        sx = newstate(u, A, a[:, None])
        sy = newstate(u, B, b[:, None])
        nxt = (
            (h[:, None] % 256) * 16
            + np.arange(128) % 16
            + (np.arange(128) // 16 + 8 * turn) * 4096
            + 65536 * (sx * m + sy)
        )
        xx = np.minimum(n, (x + A) / p.step)
        yy = np.minimum(n, (y + B) / p.step)
        ix = xx.astype(int)
        iy = yy.astype(int)
        z = 0.0
        for di, dj in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            wt = (1.0 - abs(xx - ix - di)) * (1.0 - abs(yy - iy - dj))
            z = z + wt * v[np.minimum(ix + di, n), np.minimum(iy + dj, n), nxt]
        late = (1.0 - ah - bh + both) * z + bh - 0.5 * both
        u1, u2 = (x, y) if turn else (y, x)
        odds = d.odds[turn, h] - d.sa * u1 + d.sb * u2
        mass = d.mass[turn, h]
        raw = mass * expit(odds if turn else -odds)
        vals = np.repeat(raw, 16, 1) + (1.0 - np.repeat(mass, 16, 1)) * late
        if turn:
            vals -= np.repeat(d.pen[h % 16, l], 16, 1)
            vals[~d.smask[h]] = -np.inf
            backup = vals.max(1)
            action = pick(d, p, ht, h, l, x[:, 0], y[:, 0], a.astype(np.int32), b.astype(np.int32))
            assert np.max(abs(vals[np.arange(len(h)), action] - backup)) < 1e-8
        else:
            backup = (d.joint[h % 256, l] * vals).sum(1)
        value = v[i, j, (a * m + b) * 65536 + (l + (1 - turn) * 8) * 4096 + h]
        err = max(err, float(abs(value - backup).max()))
    assert err < 1e-6, err
    return err
