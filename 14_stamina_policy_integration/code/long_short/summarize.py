"""Recompute tables from trial summaries and paired per-opening simulation means."""

from arena import *


def boot(v, g, seed=975331):
    _, key = np.unique(g, return_inverse=True)
    n = np.bincount(key)
    sums = np.bincount(key, weights=v)
    rng = np.random.default_rng(seed)
    i = rng.integers(len(n), size=(10000, len(n)))
    return np.quantile(sums[i].sum(1) / n[i].sum(1), [0.025, 0.975])


def summaries(m):
    s = pd.read_csv(R / f"{m}_scores.csv")
    s["net"] = s.score - s.penalty
    means = s.groupby(["model", "environment", "method"], as_index=False).mean(numeric_only=True)
    means["seed_sd"] = s.groupby(["model", "environment", "method"]).score.std().values
    means = means.drop(columns=["seed"])
    np.testing.assert_allclose(means.score, means.natural + means.opponent + 0.5 * means.tie, atol=1e-12)
    p = pd.read_parquet(R / f"{m}_paired.parquet")
    intervals = []
    for e in ["test_start", "test_refit", "test_refit_no_stop", "refit_5", "refit_80"]:
        x = p[p.environment == e].copy()
        assert len(x) == 816 and x.match_id.nunique() == 15
        for k in ["BC", "CQL", "CQL_high", "NoStop", "Bellman"]:
            avg = x[[c for c in x if c.rsplit("_", 1)[0] == k]].mean(axis=1).values
            b = x.Bellman_0.values
            assert np.isclose(
                avg.mean(), means[(means.environment == e) & (means.method == k)].score.item()
            )
            lo, hi = boot(avg, x.match_id)
            gap = b - avg
            gl, gh = boot(gap, x.match_id)
            intervals.append(
                dict(
                    model=m,
                    environment=e,
                    method=k,
                    mean=avg.mean(),
                    lo=lo,
                    hi=hi,
                    gap=gap.mean(),
                    gap_lo=gl,
                    gap_hi=gh,
                    positive_matches=int(
                        (pd.Series(gap, index=x.match_id).groupby(level=0).mean() > 0).sum()
                    ),
                )
            )
    d = data(m)
    rates = []
    for split in ["train", "validation", "test"]:
        q = events(m, split)
        end = q.terminal.astype(bool)
        for k in [
            hard,
            J2,
            MAIN,
            MAIN._replace(name="mean_loss", bucket=102 * 0.1178, deep=102 * 0.3549),
            MAIN._replace(name="wide", width=0.22 * 19.985 * 0.91 * np.sqrt(3) / np.pi),
            free,
        ]:
            reach = path(d, q, k)[-1]
            sample = q.loc[end, ["rally_id", "match_id", "stroke_no"]].copy()
            sample["early"] = 1.0 - reach[end]
            lo, hi = boot(sample.early.values, sample.match_id)
            rates.append(
                dict(
                    model=m,
                    split=split,
                    rule=k.name,
                    n=len(sample),
                    early=sample.early.mean(),
                    lo=lo,
                    hi=hi,
                    n20=int((sample.stroke_no >= 20).sum()),
                    long20=sample.loc[sample.stroke_no >= 20, "early"].mean(),
                )
            )
    return means, pd.DataFrame(intervals), pd.DataFrame(rates)


def write():
    for name, dfs in zip(["policies", "intervals", "early"], zip(*(summaries(m) for m in ["M0", "M3"]))):
        pd.concat(dfs, ignore_index=True).to_csv(R / (name + ".csv"), index=False)
    if (R / "crossfit.csv").exists() and (R / "support.csv").exists():
        x = pd.read_csv(R / "crossfit.csv")
        x["pay"] = x.n * x.score
        z = x.groupby(["method", "seed"], as_index=False)[["n", "pay"]].sum()
        assert (z.n == 40800).all()
        z["score"] = z.pay / z.n
        z.groupby("method").score.mean().rename("crossfit").to_frame().join(
            pd.read_csv(R / "support.csv")
            .groupby("method")[["score", "unsupported"]]
            .mean()
            .rename(columns={"score": "restricted"})
        ).to_csv(R / "checks.csv")
    if all((R / f"{m}_legacy.csv").exists() for m in ["M0", "M3"]):
        frame = pd.concat([pd.read_csv(R / f"{m}_legacy.csv") for m in ["M0", "M3"]])
        t = frame.groupby(["model", "condition", "qa", "qb", "focal", "method"], as_index=False).mean(
            numeric_only=True
        )
        table = t.pivot(
            index=["model", "condition", "qa", "qb", "focal"], columns="method", values="score"
        ).reset_index()
        assert len(table) == 64 and (frame.n == 20000).all()
        table["gap"] = table.Bellman - table.CQL53
        table.to_csv(R / "conditions.csv", index=False)
        anchor = pd.read_csv(cfg.parent / "20261130-confirmed-validation-codex/comparison_recheck.csv")
        anchor["model"] = anchor.model.str[:2]
        v = table.groupby("model")[["Bellman", "CQL53", "gap"]].mean()
        v.join(anchor.set_index("model")).to_csv(R / "legacy_summary.csv")
        for m in ("M0", "M3"):
            x = table[(table.model == m) & (table.qa == 50) & (table.qb == 50)]
            ctrl = pd.read_csv(cfg / (m + "_v2") / "summary.csv")
            assert np.isclose(x.CQL53.mean(), ctrl.win_value.iloc[1])
            assert abs(x.Bellman.mean() - ctrl.win_value.iloc[0]) < 0.01
        print(v)
        info = {p.stem: json.loads(p.read_text()) for p in sorted(cache.glob("*.json"))}
        assert len(info) == 38 and max(j["residual"] for j in info.values()) < 1e-6
        (R / "grids.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    write()
