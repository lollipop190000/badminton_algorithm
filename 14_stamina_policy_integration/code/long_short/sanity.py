"""Compare an independent NumPy backup at nodes, action mask, self/other cost and conditional probability checks."""

from play import *


def residual(d, p, seed):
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
        ah = hazard(u, d.T, x, A, a[:, None])
        bh = hazard(u, d.T, y, B, b[:, None])
        assert (ah >= 0).all() and (ah <= 1).all()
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
        late = (1.0 - ah) * (1.0 - bh) * z + bh * (1.0 - 0.5 * ah)
        u1, u2 = (x, y) if turn else (y, x)
        odds = d.odds[turn, h] - d.sa * u1 + d.sb * u2
        mass = d.mass[turn, h]
        raw = mass * expit(odds if turn else -odds)
        vals = np.repeat(raw, 16, 1) + (1.0 - np.repeat(mass, 16, 1)) * late
        if turn:
            vals -= np.repeat(d.pen[h % 16, l], 16, 1)
            vals[~d.smask[h]] = -np.inf
            backup = vals.max(1)
            action = choose(d, p, h, l, x[:, 0], y[:, 0], a.astype(np.int32), b.astype(np.int32))
            assert np.max(abs(vals[np.arange(len(h)), action] - backup)) < 1e-8
        else:
            backup = (d.joint[h % 256, l] * vals).sum(1)
        value = v[i, j, (a * m + b) * 65536 + (l + (1 - turn) * 8) * 4096 + h]
        err = max(err, float(abs(value - backup).max()))
    assert err < 1e-6, err
    return err
