"""Repeat the fixed-policy comparison without using a match to fit its own evaluation model."""

from arena import *


def run():
    d = ready("M0")
    cases = make_cases("M0", "test")
    q = events("M0", "test")
    pols = [("Bellman", 0, load_policy(d, MAIN, 10)), ("NoStop", 0, load_policy(d, free, 44))]
    for k in ["BC", "CQL", "CQL_high"]:
        pols.extend([(k, s, load_net("M0", k, s)) for s in SEEDS])
    rows = []
    for j, match in enumerate(sorted(q.match_id.unique())):
        fitted = q[q.match_id != match]
        assert fitted.match_id.nunique() == 14
        env = estimate(fitted)
        starts = [f[f.match_id == match].copy() for f in cases]
        starts = [f for f in starts if len(f)]
        for f in starts:
            f["path_seed"] += 300007 * (j + 1)
        prepare_cases("M0", starts)
        for method, seed, p in pols:
            rows.append(
                dict(match=match, method=method, seed=seed, **stats(simulate(d, env, starts, p)))
            )
        print(j, match, rows[-len(pols)]["score"], flush=True)
    pd.DataFrame(rows).to_csv(R / "crossfit.csv", index=False)
    # Restrict the decision at execution, without changing the cached continuation values.
    # If the intersection is empty, keep the ordinary mask for all policies.
    tight = d.k.masks & (d.obs > 0)
    ok = tight.any(1)
    d.k.masks[ok] = tight[ok]
    del d.edges
    setup(d)
    te = estimate(q)
    prepare_cases("M0", cases)
    rows = []
    for method, seed, p in pols:
        rows.append(
            dict(
                method=method,
                seed=seed,
                restricted_states=int(ok.sum()),
                **stats(simulate(d, te, cases, p)),
            )
        )
    pd.DataFrame(rows).to_csv(R / "support.csv", index=False)


if __name__ == "__main__":
    set_num_threads(3)
    run()
