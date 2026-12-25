from metrics import *


def byshot(d, rr, tr, n):
    a = tr[:, 3].astype(int)
    h = tr[:, 2].astype(int)
    stops = tr[:, 5] == 3
    P, G = clock()
    t_hat = (P @ G)[h % 256, a]
    rows = []
    for j in range(8):
        iy = (a // 16 == j) & (tr[:, 0] == 1)
        f = iy & stops
        q = rr.df[rr.u // 16 == j]
        rows.append(
            dict(
                shot=shots[j],
                n=int(f.sum()),
                score=f.sum() / n,
                stage0=(f & (tr[:, 4] == 0)).sum() / n,
                chosen=iy.sum() / (tr[:, 0] == 1).sum(),
                opponent_self=(stops & (a // 16 == j) & (tr[:, 0] == 0)).sum() / n,
                avg_predicted_time=t_hat[f].mean() if f.any() else np.nan,
                unseen_end=(d.obs[h[f], a[f]] == 0).mean() if f.any() else np.nan,
                deep_end=(a[f] % 16 < 4).mean() if f.any() else np.nan,
                seen_n=len(q),
                time=q.delta.mean(),
            )
        )
    return pd.DataFrame(rows)


def detail(d, name, env, rr, cases):
    args, p, tab, ht = load_result(d, name)
    trace = []
    u = rollout(d, env, cases, p, ht, tab, trace=trace)
    tr = np.vstack(trace)
    f = byshot(d, rr, tr, len(u))
    r = rate(tab, rr)[1]
    print(
        name,
        round(stats(u)["score"], 5),
        round(r["early"], 5),
        round(r["long"], 5),
        round(stats(u)["unsupported"], 5),
        r["n_99"],
        flush=True,
    )
    print(f.sort_values("score", ascending=False).head(3).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    set_num_threads(4)
    d = ready("M0")
    env, rr = held(d, "test")
    cases = prepare_cases("M0", make_cases("M0", "test"))
    for name in sys.argv[1:]:
        detail(d, name, env, rr, cases)
