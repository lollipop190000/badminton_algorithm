"""Paired-budget grids for the legacy comparison and no-budget grids for the new analysis."""

from sanity import residual
from learn import *
from hard_grid import solve_grid, sampled_residual


def limits(m):
    f = events(m, "train")
    t = f[f.terminal == 1]
    a = np.concatenate([t["state_D_" + s].values + t["state_cost_" + s].values for s in "AB"])
    return dict(zip([25, 50, 75, 90], np.quantile(a, [0.25, 0.5, 0.75, 0.90])))


def save(p, v, metrics):
    np.save(p, v)
    info = dict(bytes=p.stat().st_size, sha256=sha(p), **metrics)
    p.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(p.name, metrics, flush=True)


def hardfile(m, a, b, n):
    return cache / f"{m}_p{a}_p{b}_{n}.npy"


def solve_budgets(m):
    d = data(m)
    L = limits(m)
    assert np.isclose(L[50], d.T)
    d.k.joint = np.broadcast_to(np.ones(128) / 128, (2, 4096, 128))
    for a in L:
        for b in L:
            n = 35
            p = hardfile(m, a, b, n)
            if p.with_suffix(".json").exists():
                continue
            start = time.time()
            grid = solve_grid(d.k, L[a], L[b], d.pen, n, opponent_joint=d.joint)
            err = sampled_residual(d.k, grid, d.pen, 124, 512, opponent_joint=d.joint)
            assert err < 1e-7
            save(
                p,
                grid.base.values[..., 0].astype(np.float32),
                dict(self=L[a], other=L[b], residual=err, sec=round(time.time() - start, 1)),
            )
            del grid


def solve_unbounded(m):
    d = data(m)
    setup(d)
    for rule, n in [(MAIN, 10), (free, 44), (J2, 10)]:
        p = cache / f"{m}_{rule.name}_{n}.npy"
        if p.with_suffix(".json").exists():
            continue
        pol = train(d, rule, n, linear=True)
        err = residual(d, pol, 90134)
        save(p, pol.v, dict(step=pol.step, residual=err))


if __name__ == "__main__":
    set_num_threads(min(8, os.cpu_count()))
    for m in ["M0", "M3"]:
        if "budgets" not in sys.argv:
            solve_unbounded(m)
    for m in ["M0", "M3"]:
        if "main" not in sys.argv:
            solve_budgets(m)
