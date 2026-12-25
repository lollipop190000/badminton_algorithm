from diagnostics import *
import gc


def runset(names, suffix):
    set_num_threads(5)
    d = ready("M0")
    splits = {key: read_ledger(key) for key in ["train", "validation", "test"]}
    assert len(set.union(*(set(z.match_id) for z in splits.values()))) == 91
    fitted = fit(splits["train"])
    times = [validate_times(fitted, splits[key]) for key in ["validation", "test"]]
    pd.DataFrame(times).to_csv(out / "time_errors.csv", index=False)
    pd.concat(
        [
            q.groupby("shot_type_standardized").delta.describe().reset_index().assign(split=k)
            for k, q in splits.items()
        ]
    ).to_csv(out / "time_by_shot.csv", index=False)
    caseid = "ShuttleSet22:21:3:6"
    X = splits["validation"].query("rally_id==@caseid").copy()
    X["predicted_time"] = np.nan
    P, G = clock()
    for i, x in X[X.terminal == 0].iterrows():
        X.loc[i, "predicted_time"] = (
            P[int(x.state_i) % 256, int(x.action_index * 16 + x.recorded_target_zone - 1)] @ G
        )
    X[
        [
            "rally_id",
            "stroke_no",
            "hitter",
            "z1",
            "z2",
            "z3",
            "shot_type_standardized",
            "recorded_target_zone",
            "frame_num",
            "delta",
            "predicted_time",
            "state_cost_A",
            "state_cost_B",
            "actual_rally_winner",
        ]
    ].to_csv(out / "case_rally.csv", index=False)
    assert np.isclose(X.loc[X.stroke_no == 8, "delta"].iat[0], 5 / 3)
    h0 = (12 - 1) * 256 + 12 * 16 + 1
    u0 = 4 * 16 + 3
    pr = P[h0 % 256, u0]
    pd.DataFrame(
        dict(
            typical_seconds=G,
            prob=pr,
            cum=pr.cumsum(),
            risk=np.array([expit(d.cb[1, h0, u0] * min(1.25, 0.91 / z) - K[2]) for z in G]),
        )
    ).to_csv(out / "case_time_mass.csv", index=False)
    A = load_result(d, "base")
    rows = []
    by = []
    paired = []
    shots_actual = []
    for part in ["test", "validation"]:
        env, rr = held(d, part)
        cases = prepare_cases("M0", make_cases("M0", part))
        ids = np.concatenate([a.rally_id.unique() for a in cases])
        assert set(ids) == set(rr.rally) and len(ids) == len(rr.rally)
        if part == "test":
            q = estimate(splits[part])
            for k in ["cdf", "odds", "mass", "sa", "sb"]:
                np.testing.assert_array_equal(getattr(env, k), getattr(q, k))
        for name in names:
            arg, p, tab, ht = load_result(d, name)
            if part == "test":
                err = residual(d, p, tab, ht)
            trace = []
            u = rollout(d, env, cases, p, ht, tab, trace=trace)
            tr = np.vstack(trace)
            E, r = rate(tab, rr)
            r.update(stats(u))
            if name == "base" and part == "test":
                np.testing.assert_allclose(
                    [r["score"], r["early"]], [0.7972303921568628, 0.06499023457605027], atol=1e-10
                )
                np.testing.assert_array_equal(u, simulate(d, env, cases, p))
            ff = byshot(d, rr, tr, len(u))
            by.append(ff.assign(split=part, model=name))
            z = tr[tr[:, 5] == 3]
            assert np.isclose(len(z) / len(u), r["opponent"])
            sv = avg_by_case(cases, u[:, 0])
            so = avg_by_case(cases, (u[:, 1] == 3).astype(float))
            paired.append(
                pd.DataFrame(
                    dict(
                        split=part,
                        model=name,
                        match=rr.match,
                        rally=rr.rally,
                        early=E,
                        length=rr.hits,
                        score=pd.Series(sv, index=ids).loc[rr.rally].values,
                        opponent=pd.Series(so, index=ids).loc[rr.rally].values,
                    )
                )
            )
            x, y, b = at(tab, 1, rr.h, rr.u, rr.sh, rr.sr)
            for j in range(8):
                m = rr.u // 16 == j
                shots_actual.append(
                    dict(
                        split=part,
                        model=name,
                        shot=shots[j],
                        n=int(m.sum()),
                        avg=y[m].mean(),
                        n99=int((y[m] > 0.99).sum()),
                        n50=int((y[m] > 0.5).sum()),
                        n0_99=int((m & (rr.sr == 0) & (y > 0.99)).sum()),
                        n_high=int(((rr.sr == 2) & m).sum()),
                        maxrisk=y[m].max(),
                    )
                )
            val0 = (
                stats(rollout(d, env, cases, A[1], A[3], tab))["score"]
                if name != "base" and part == "test"
                else (r["score"] if name == "base" else np.nan)
            )
            r.update(
                dict(
                    model=name,
                    args=":".join(map(str, arg)),
                    split=part,
                    residual=err if part == "test" else np.nan,
                    n_rallies=len(E),
                    old_policy_new_rule=val0,
                    hc=case(tab),
                    uc=case(tab, (11, 13, 16, 7, 3, 0)),
                    opp0=(z[:, 4] == 0).sum() / len(u),
                    opp2=(z[:, 4] == 2).sum() / len(u),
                    dominant=ff.iloc[ff.score.argmax()].shot,
                    maxshot=ff.score.max(),
                )
            )
            rows.append(r)
            print(
                part,
                name,
                *[
                    round(r[k] * 100, 3)
                    for k in ["score", "early", "long", "hc", "old_policy_new_rule", "opp0", "maxshot"]
                ],
                r["dominant"],
                r["n_99"],
                flush=True,
            )
            pd.DataFrame(rows).to_csv(out / f"main{suffix}.csv", index=False)
            pd.concat(by).to_csv(out / f"sim_shots{suffix}.csv", index=False)
            pd.concat(paired).to_csv(out / f"paired{suffix}.csv", index=False)
            pd.DataFrame(shots_actual).to_csv(out / f"real_shots{suffix}.csv", index=False)
            del tab, p, ht, trace, tr, u
            gc.collect()


if __name__ == "__main__":
    runset(sys.argv[2:], sys.argv[1])
