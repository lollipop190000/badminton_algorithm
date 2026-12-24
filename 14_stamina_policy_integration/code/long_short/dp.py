from models import *


@njit(cache=True, fastmath=True)
def cell(v, i, j, sa, sb, step, md, ed, ht, idx, inc, pr, fr, linear):
    mass, odds, bs, gs, pen, prob = md
    off, act, nxt, ia, ib = ed
    m = ht.shape[1]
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
            h1 = ht[i, sa, u]
            h2 = ht[j, sb, w]
            cont = h2 * (1.0 - 0.5 * h1)
            survive = (1.0 - h1) * (1.0 - h2)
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
    m = ht.shape[1]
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


def solve(d, rule, n, linear=False, upper=None, log=False):
    setup(d)
    b = cap(rule, d.T) if upper is None else upper
    step = b / n
    m = rule.m
    costs = d.costs
    ht = np.empty((n + 1, m, len(costs)), np.float64)
    idx = np.empty((m, len(costs)), np.int32)
    for s in range(m):
        idx[s] = newstate(rule, costs, s) * 65536
        for i in range(n + 1):
            ht[i, s] = hazard(rule, d.T, i * step, costs, s)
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
    return v, step
