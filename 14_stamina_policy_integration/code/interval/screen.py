from stationary import *


def cheap(d, ht):
    ids = np.stack([newstate(MAIN, d.costs, s) for s in range(3)])
    x, y = 224.0, 245.0
    w = np.vstack(
        [
            d.mass[t]
            * expit((1 if t else -1) * (d.odds[t] - d.sa * (x if t else y) + d.sb * (y if t else x)))
            for t in range(2)
        ]
    )
    off, act, nxt, ia, ib = d.edges
    h = np.repeat(np.arange(8192), np.diff(off))
    a = act // 16
    tab = ht.astype(np.float32)
    tab *= (1.0 - d.mass.reshape(-1, 8)[h, a])[None, :, None]
    tab[:, :, 0] += w[h, a]
    succ = np.stack([nxt + 65536 * (ids[s // 3, ia] * 3 + ids[s % 3, ib]) for s in range(9)]).astype(
        np.int32
    )
    v = np.full(9 * 65536, 0.6, dtype=np.float32)
    for it in range(10):
        for t in [0, 1]:
            update(v, v, tab, succ, off, act, d.pen, d.opp, t)
    return Policy(MAIN, np.broadcast_to(v, (2, 2, len(v))), 1.0)


def grid():
    yield ("base",)
    yield "mean", 1.0, 1.25
    yield "lift", 0.75
    yield "arc", 0.3, 1.0
    yield "receive", 1.2, 1.45, 0.98
    for a, ref in [(1, 0.96), (1.4, 1), (2, 1.07), (2.5, 1.1), (0.9, 0.91)]:
        for b in (1.25, 1.45, 1.7, 2.0):
            for kind in ("receive", "pace"):
                yield kind, a, b, ref
    for kind, a in [("arc", 0.26), ("arc", 0.36), ("band", 0.79), ("pace_free", 0.8), ("boost", 0.8)]:
        for b in [1.0, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65, 1.8, 2.0]:
            yield kind, a, b
    for a in [0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.95, 1.0]:
        yield "relief", a, 1.0, 0.91
    for b in [4, 8, 12, 16]:
        yield "levels", 16, b


def screen(gr, fil):
    set_num_threads(6)
    d = ready("M0")
    env, rr = held(d, "validation")
    cases = prepare_cases("M0", make_cases("M0", "validation", rep=8))
    li = []
    for a in gr:
        start = time.time()
        tab = risk(d, *a)
        ht = packed(d, tab)
        p = cheap(d, ht)
        name = ":".join(map(str, a))
        r, _, u = test_one(d, name, tab, ht, p, env, rr, cases)
        row = {"spec": name, **r}
        li.append(row)
        print(
            name,
            *[
                round(row[k] * 100, 3)
                for k in ["score", "early", "long", "hc", "uc", "unsupported", "opp0", "opp2"]
            ],
            round(time.time() - start, 2),
            flush=True,
        )
        pd.DataFrame(li).to_csv(out / fil, index=False)


if __name__ == "__main__":
    screen(grid(), "screen.csv")
