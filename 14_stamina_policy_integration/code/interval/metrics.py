from rollout import *


def real(q, d):
    # Only rows where observed play continued contribute to shortening.
    x, s, _, _, _ = observed_path(d, q, MAIN)
    cont = q.terminal.to_numpy(int) == 0
    starts = q.stroke_no == 4
    r = q[cont]
    v = q[starts]
    h = r.state_i.to_numpy(int)
    u = r.action_index.to_numpy(int) * 16 + r.recorded_target_zone.to_numpy(int) - 1
    p = r.parity.to_numpy(int)
    S = s[cont]
    ix = np.arange(len(u))
    sh = S[ix, 1 - p]
    sr = S[ix, p]
    np.testing.assert_allclose(d.ca[p, h, u], r.state_cost_A, atol=1e-5)
    np.testing.assert_allclose(d.cb[p, h, u], r.state_cost_B, atol=1e-5)
    rid = np.cumsum(starts.to_numpy())[cont] - 1
    return SimpleNamespace(
        df=r,
        h=h,
        u=u,
        sh=sh,
        sr=sr,
        rid=rid,
        match=v.match_id.to_numpy(),
        rally=v.rally_id.to_numpy(),
        hits=q.loc[~cont, "stroke_no"].to_numpy(),
    )


def rate(tab, t):
    x, y, b = at(tab, 1, t.h, t.u, t.sh, t.sr)
    joint_survival = (1.0 - x - y + b).clip(0, 1)
    rr = np.ones(len(t.rally))
    np.multiply.at(rr, t.rid, joint_survival)
    group = (t.sr == 2) & (t.u // 16 == 4)
    all_clears = (t.u // 16 == 4) | (t.u // 16 == 7)
    return 1.0 - rr, dict(
        early=(1.0 - rr).mean(),
        long=(1.0 - rr[t.hits >= 20]).mean(),
        n20=int((t.hits >= 20).sum()),
        hi_risk=y[group].mean(),
        n_hi=group.sum(),
        n_hi99=(y[group] > 0.99).sum(),
        n_99=(np.maximum(x, y) > 0.99).sum(),
        n_50=(np.maximum(x, y) > 0.5).sum(),
        n_clear99=(y[all_clears] > 0.99).sum(),
    )


def held(d, part):
    q = read_ledger(part)
    env = estimate(q, part=part)
    return env, real(q, d)


def avg_by_case(cases, values):
    return np.concatenate(
        [
            x.reshape(len(x) // a.rally_id.nunique(), -1).mean(0)
            for x, a in zip(np.split(values, [len(cases[0])]), cases)
        ]
    )


def test_one(d, name, tab, ht, p, env, rr, cases, offset=0):
    trace = []
    u = rollout(d, env, cases, p, ht, tab, offset, trace)
    tr = np.vstack(trace)
    z = tr[tr[:, 5] == 3]
    assert np.isclose(len(z) / len(u), stats(u)["opponent"])
    E, r = rate(tab, rr)
    r.update(stats(u))
    f = tr[tr[:, 0] == 1]
    r.update(
        dict(
            name=name,
            offset=offset,
            hc=case(tab),
            uc=case(tab, (11, 13, 16, 7, 3, 0)),
            opp0=(z[:, 4] == 0).sum() / len(u),
            opp1=(z[:, 4] == 1).sum() / len(u),
            opp2=(z[:, 4] == 2).sum() / len(u),
            opp_high=(z[:, 3] // 16 == 4).sum() / len(u),
            opp_under=(z[:, 3] // 16 == 7).sum() / len(u),
            chosen_high=(f[:, 3] // 16 == 4).mean(),
            chosen_under=(f[:, 3] // 16 == 7).mean(),
            end_hc_group=((z[:, 3] // 16 == 4) & (z[:, 2] % 16 < 4) & (z[:, 3] % 16 < 4)).sum() / len(u),
        )
    )
    return r, avg_by_case(cases, u[:, 0]), u


def load_result(d, name):
    if name == "base":
        args = ["base"]
        p = load_policy(d, MAIN, 10)
    else:
        a = json.loads((save / f"{name}.json").read_text())
        args = a["args"]
        p = Policy(MAIN, np.load(save / f"{name}.npy", mmap_mode="r"), 2.5 * d.T / 10)
    tab = risk(d, *args)
    ht = packed(d, tab)
    return args, p, tab, ht


def check():
    set_num_threads(3)
    d = ready("M0")
    q = read_ledger("train")
    lp = fit(q)
    for part in ["validation", "test"]:
        print("time", validate_times(lp, read_ledger(part)))
    P, G = clock()
    for x, y, z, t, w, s in [(12, 13, 2, 4, 4, 2), (11, 13, 16, 7, 3, 0)]:
        pr = P[(y - 1) * 16 + z - 1, t * 16 + w - 1]
        print(
            "context",
            z,
            "prediction",
            pr @ G,
            "q",
            G[np.searchsorted(pr.cumsum(), [0.1, 0.25, 0.5, 0.75, 0.9])],
        )
    env, rr = held(d, "test")
    cases = prepare_cases("M0", make_cases("M0", "test"))
    for name in sys.argv[1:] or ["base"]:
        args, pol, tab, ht = load_result(d, name)
        print(name, residual(d, pol, tab, ht))
        r, _, u = test_one(d, name, tab, ht, pol, env, rr, cases)
        print(name, {k: round(float(v), 6) for k, v in r.items() if k not in ("name", "offset")})
        if name == "base":
            np.testing.assert_allclose(
                [r["score"], r["early"]], [0.7972303921568628, 0.06499023457605027], atol=1e-10
            )
            assert np.array_equal(u, simulate(d, env, cases, pol))


if __name__ == "__main__":
    check()
