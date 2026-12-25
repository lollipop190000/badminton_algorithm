"""Train the three comparison methods in a separate STAMINA_OUT, using only the 62 training matches."""

from metrics import *
import learn
import gc


def timed_path(d, q, rule):
    assert set(q.split) == {"train"} and rule == MAIN
    x, s, _, _, _ = observed_path(d, q, rule)
    tab = risk(d, "integrated", 1.5, 1.30)
    mask = q.terminal.to_numpy() == 0
    i = np.flatnonzero(mask)
    h = q.state_i.to_numpy(int)[i]
    u = q.action_index.to_numpy(int)[i] * 16 + q.recorded_target_zone.to_numpy(int)[i] - 1
    p = q.parity.to_numpy(int)[i]
    # The receiver is B (index 1) on A's stroke. Conditional on T both
    # risks share the same duration, so joint survival uses E[pA*pB].
    sh = s[i, 1 - p]
    sr = s[i, p]
    first, other, both = at(tab, 1, h, u, sh, sr)
    fail = np.zeros((len(q), 2))
    fail[i, 1 - p] = first
    fail[i, p] = other
    survival = np.zeros(len(q))
    survival[i] = np.clip(1 - first - other + both, 0.0, 1.0)
    reach = (
        pd.Series(np.where(mask, survival, 1.0))
        .groupby(q.rally_id)
        .cumprod()
        .shift(1, fill_value=1.0)
        .to_numpy()
    )
    reach = np.where(q.stroke_no.to_numpy() == 4, 1.0, reach)
    assert np.all((reach >= 0) & (reach <= 1.0))
    return x, s, fail, survival, reach


def train():
    assert R.name == "interval-learning", "Use a dedicated STAMINA_OUT ending in interval-learning"
    learn.prepare("M0", timed_path)
    gc.collect()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(learn.run, [("M0", k) for k in SEEDS]))


def assess():
    set_num_threads(4)
    d = ready("M0")
    env, rr = held(d, "test")
    cases = prepare_cases("M0", make_cases("M0", "test"))
    ids = np.concatenate([a.rally_id.unique() for a in cases])
    tab = risk(d, "integrated", 1.5, 1.30)
    scores = []
    by = []
    for seed in SEEDS:
        for method in ["BC", "CQL", "CQL_high"]:
            net = load_net("M0", method, seed)
            u = rollout(d, env, cases, net, None, tab)
            scores.append(dict(seed=seed, method=method, **stats(u)))
            avg = pd.Series(avg_by_case(cases, u[:, 0]), index=ids)
            by.append(
                pd.DataFrame(
                    dict(
                        seed=seed,
                        method=method,
                        rally=rr.rally,
                        match=rr.match,
                        score=avg.loc[rr.rally].values,
                    )
                )
            )
    pd.DataFrame(scores).to_csv(R / "learned.csv", index=False)
    pd.concat(by).to_parquet(R / "learned_rallies.parquet", index=False)
    print(pd.DataFrame(scores).groupby("method").score.agg(["mean", "std", "min", "max"]))


if __name__ == "__main__":
    if "--evaluate-only" not in sys.argv:
        train()
    assess()
