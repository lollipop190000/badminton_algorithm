"""Evaluate fixed policies with the interval rule and two stop-rule sensitivity checks."""

from metrics import *


def compare():
    d = ready("M0")
    env, rr = held(d, "test")
    cases = prepare_cases("M0", make_cases("M0", "test"))
    ids = np.concatenate([a.rally_id.unique() for a in cases])
    args, policy, tab, ht = load_result(d, "Tmix2")
    zeros = tuple(np.zeros_like(z) for z in tab)
    observed = tuple(z * (d.obs > 0) for z in tab)
    refs = pd.read_csv(R / "learned.csv")
    rows = []
    match = pd.Series(rr.match, index=rr.rally).loc[ids].values
    per = []

    def add(method, seed, pol):
        for key, t in [("interval", tab), ("no_stop", zeros), ("observed_only", observed)]:
            u = rollout(d, env, cases, pol, ht, t)
            st = stats(u)
            if key == "interval":
                if method == "Bellman":
                    np.testing.assert_allclose(st["score"], 0.8064583333333334, atol=1e-12)
                else:
                    np.testing.assert_allclose(
                        st["score"],
                        refs[(refs.method == method) & (refs.seed == seed)].score.iat[0],
                        atol=1e-12,
                    )
            rows.append(dict(method=method, seed=seed, evaluation=key, **st))
            per.append(
                pd.DataFrame(
                    dict(
                        method=method,
                        seed=seed,
                        evaluation=key,
                        match=match,
                        rally=ids,
                        score=avg_by_case(cases, u[:, 0]),
                    )
                )
            )

    add("Bellman", 0, policy)
    for seed in SEEDS:
        for method in ["BC", "CQL", "CQL_high"]:
            add(method, seed, load_net("M0", method, seed))
    scores = pd.DataFrame(rows)
    scores.to_csv(R / "comparison.csv", index=False)
    starts = pd.concat(per, ignore_index=True)
    starts.to_parquet(R / "comparison.parquet", index=False)
    avg = starts.groupby(["method", "evaluation", "match", "rally"]).score.mean().reset_index()
    result = []
    W = np.random.default_rng(95821).multinomial(15, [1 / 15] * 15, size=10000)
    for label, df in avg.groupby("evaluation"):
        raw = df.pivot(index=["match", "rally"], columns="method", values="score")
        assert len(raw) == 816 and not raw.isna().any().any()
        n = raw.groupby(level=0).size().values
        boot = (W @ raw.groupby(level=0).sum().values) / (W @ n)[:, None]
        for j, method in enumerate(raw):
            q = boot[:, raw.columns.get_loc("Bellman")] - boot[:, j]
            result.append(
                dict(
                    evaluation=label,
                    method=method,
                    mean=raw[method].mean(),
                    gap=raw.Bellman.mean() - raw[method].mean(),
                    lo=np.quantile(q, 0.025),
                    hi=np.quantile(q, 0.975),
                )
            )
    tbl = pd.DataFrame(result)
    tbl.to_csv(R / "gaps.csv", index=False)
    print(tbl.to_string(index=False))


if __name__ == "__main__":
    set_num_threads(4)
    compare()
