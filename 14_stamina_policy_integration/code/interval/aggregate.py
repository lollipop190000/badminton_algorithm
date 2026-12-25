from pathlib import Path
import pandas as pd
import numpy as np
import json
import os

root = Path(os.environ["INTERVAL_RUN"]).resolve()
out = root / "results"


def combine():
    for key in ["main", "sim_shots", "real_shots", "paired"]:
        df = pd.read_csv(out / (key + "_replay.csv"))
        df.to_csv(out / (key + ".csv"), index=False)
    a = pd.read_csv(out / "main.csv")
    assert not a.duplicated(["model", "split"]).any()
    assert a.groupby("model").size().eq(2).all()
    q = pd.read_csv(out / "paired.csv")
    m = q[q.split == "test"]
    v = a[a.split == "test"].set_index("model")
    for k in ["score", "early", "opponent"]:
        np.testing.assert_allclose(m.groupby("model")[k].mean().loc[v.index].values, v[k].values)
    rng = np.random.default_rng(95821)
    w = rng.multinomial(15, [1 / 15] * 15, size=10000)
    base = m[m.model == "base"].groupby("match")[["score", "early"]].sum().values
    inc = m[m.model == "base"].groupby("match").size().values
    report = []
    per = []
    for name, g in m.groupby("model", sort=False):
        by = g.groupby("match")[["score", "early"]].sum()
        assert len(by) == 15 and np.array_equal(inc, g.groupby("match").size().values)
        dat = by.values
        boot = (w @ dat) / (w @ inc)[:, None]
        diff = (w @ (dat - base)) / (w @ inc)[:, None]
        row = {"model": name}
        part = (by / np.array(inc)[:, None]).assign(n=inc, model=name)
        per.append(part.reset_index())
        for j, k in enumerate(["score", "early"]):
            row[k] = dat[:, j].sum() / inc.sum()
            row[k + "_lo"], row[k + "_hi"] = np.quantile(boot[:, j], [0.025, 0.975])
            row[k + "_delta"] = (dat - base)[:, j].sum() / inc.sum()
            row[k + "_dlo"], row[k + "_dhi"] = np.quantile(diff[:, j], [0.025, 0.975])
            row[k + "_higher_matches"] = int((dat[:, j] > base[:, j]).sum())
            loo = (dat[:, j].sum() - dat[:, j]) / (inc.sum() - inc)
            row[k + "_min14"] = loo.min()
            row[k + "_max14"] = loo.max()
        report.append(row)
    pd.DataFrame(report).to_csv(out / "bootstrap.csv", index=False)
    pd.concat(per).to_csv(out / "by_match.csv", index=False)
    seeds = sorted(out.glob("seeds_*.csv"))
    if seeds:
        pd.concat([pd.read_csv(f) for f in seeds]).to_csv(out / "random_seeds.csv", index=False)
    screens = ["screen", "refine", "routes", "two"]
    if all((out / (n + ".csv")).is_file() for n in screens):
        pd.concat([pd.read_csv(out / (n + ".csv")).assign(batch=n) for n in screens]).to_csv(
            out / "screening.csv", index=False
        )
    print(
        v[
            [
                "score",
                "early",
                "long",
                "hc",
                "hi_risk",
                "opp0",
                "n_99",
                "unsupported",
                "dominant",
                "maxshot",
            ]
        ]
    )


if __name__ == "__main__":
    combine()
