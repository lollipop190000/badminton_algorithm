from paths_ax import *


def compare_b(d, tab, ht, p):
    r = starts().iloc[1]
    st = (
        int(r.opening_state),
        shots.index(r.opening_incoming),
        r.opening_A,
        r.opening_B,
        int(r.ha),
    )
    result = []
    for b in [0, 1, 2]:
        v = query(d, p, ht, *st, b)
        it = step(d, tab, 1, st[0], 47, *st[2:], b)
        result.append(
            dict(
                stage=b,
                optimal=shot(v),
                drop_opp=float(it[3]),
                continue_drop=float(it[1]),
                cost=d.cb[1, st[0], 47],
            )
        )
    print("second case", result, flush=True)
    return result


def check_against_overlap():
    os.chdir(here)
    set_num_threads(5)
    d = personal(ready("M0"))
    tab, ht = gettab(d)
    p = read_p(d)

    tests = pd.read_csv("openings816.csv")
    group = pd.read_csv("mc_paths.csv.gz")
    s = group.groupby("match_id").agg(
        n=("rally_id", "size"),
        ax=("Axelsen_score", "sum"),
        gen=("General_score", "sum"),
    )
    ix = np.random.default_rng(20261226).integers(0, len(s), size=(10000, len(s)))
    diff = (s.ax - s.gen).values[ix].sum(1) / s.n.values[ix].sum(1)
    rr = dict(
        bootstrap=np.quantile(diff, [0.025, 0.975]).tolist(),
        second=compare_b(d, tab, ht, p),
    )
    cnt, zones = ax_counts(exclude_overlap=True)
    rr.update(n14=int(cnt.sum()), cont14=int(zones.sum()))
    assert (rr["n14"], rr["cont14"]) == (2713, 2477)
    change_joint(d, *fit_respondent(cnt, zones))
    policy = solve(d, ht, n=10, linear=True)
    rr["resid14"] = residual(d, policy, tab, ht, seed=732)
    rr["paths14"] = seq(d, policy, tab, ht)
    print_seq(rr["paths14"])
    # Estimates remain fixed for a matched comparison on the 816 recorded starts.
    env, ref = held(d, "test")
    env.cdf = d.cdf.copy()
    cases = prepare_cases("M0", make_cases("M0", "test", 50))
    ax = rollout(d, env, cases, policy, ht, tab)
    g = rollout(d, env, cases, read_p(d, "generic"), ht, tab)
    rr.update(
        score14=float(ax[:, 0].mean()),
        generic14=float(g[:, 0].mean()),
        change14=int((ax[:, 3] != g[:, 3]).sum() / 50),
        zonly14=int(
            ((ax[:, 3] != g[:, 3]) & (ax[:, 3] // 16 == g[:, 3] // 16)).sum() / 50
        ),
    )
    print({k: v for k, v in rr.items() if k not in ("paths14", "second")})
    (here / "checks.json").write_text(json.dumps(rr, indent=2))


if __name__ == "__main__":
    check_against_overlap()
