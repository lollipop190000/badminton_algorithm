from arena import *


def trial(m):
    d = ready(m)
    q = events(m, "test")
    assert set(q.match_id).isdisjoint(events(m, "train").match_id)
    te = estimate(q)
    (R / f"{m}_environment.json").write_text(
        json.dumps(
            dict(
                matches=q.match_id.nunique(),
                shots=len(q),
                responses=int((q.stroke_no > 4).sum()),
                fitted=te.coef,
            ),
            indent=2,
        )
    )
    starts = prepare_cases(m, make_cases(m, "test"))
    ref = prepare_cases(m, make_cases(m, "reference"))
    assert sum(map(len, starts)) == 40800 and sum(map(len, ref)) == 40000
    pols = [
        ("Bellman", 0, load_policy(d, MAIN, 10)),
        ("NoStop", 0, load_policy(d, free, 44)),
        ("J2", 0, load_policy(d, J2, 10)),
    ]
    for k in ["BC", "CQL", "CQL_high"]:
        pols.extend([(k, s, load_net(m, k, s)) for s in SEEDS])
    rows = []
    bystart = []
    for name, env, cases, rule in [
        ("test_refit", te, starts, MAIN),
        ("reference", d, ref, MAIN),
        ("test_start", d, starts, MAIN),
        ("test_refit_no_stop", te, starts, free),
        ("refit_J2", te, starts, J2),
        ("refit_5", estimate(q, 5), starts, MAIN),
        ("refit_80", estimate(q, 80), starts, MAIN),
    ]:
        x = pd.DataFrame(
            {k: np.concatenate([a[k].values for a in cases]) for k in ["match_id", "rally_id"]}
        )
        for method, seed, pol in pols:
            if method == "J2" and rule != J2 and name != "test_refit":
                continue
            if rule == J2 and method != "J2":
                continue
            t = time.time()
            u = simulate(d, env, cases, pol, rule)
            s = stats(u)
            if name == "reference" and method == "Bellman" and m == "M0":
                assert np.isclose(s["score"], 0.810825)
            rows.append(dict(model=m, environment=name, method=method, seed=seed, **s))
            x[method + "_" + str(seed)] = u[:, 0]
            print(
                m, name, method, seed, round(100 * s["score"], 4), round(time.time() - t, 2), flush=True
            )
        y = x.groupby(["match_id", "rally_id"], as_index=False).mean()
        y["environment"] = name
        bystart.append(y)
        pd.DataFrame(rows).to_csv(R / f"{m}_scores.csv", index=False)
        pd.concat(bystart, ignore_index=True).to_parquet(R / f"{m}_paired.parquet", index=False)


if __name__ == "__main__":
    set_num_threads(3)
    for m in sys.argv[1:] or ["M0", "M3"]:
        trial(m)
