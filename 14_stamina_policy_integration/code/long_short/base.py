"""Inputs for the previous-stroke response and two-timescale load experiment."""

from pathlib import Path
import os, sys, hashlib, time, json, io, zipfile
from types import SimpleNamespace
import numpy as np
import pandas as pd
from numba import set_num_threads, njit, prange
from scipy.special import expit

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
R = Path(os.environ.get("STAMINA_OUT", str(Path.cwd() / ".stamina-run"))).resolve()
R.mkdir(exist_ok=True, parents=True)
cache = R / "cache"
cache.mkdir(exist_ok=True)

runs = ROOT / "14_stamina_policy_integration/results/runs"
cfg = runs / "20261209-pr41-p50-paired-rallies"
ledger = runs / "20261125-opening-cost-ledger-codex"
refit = ROOT / "12_integrated_stamina_refit/results/runs/20261104-integrated-cost-fixed-q-refit"
shots = ["defensive_shot", "drive", "drop", "hairpin", "high_clear", "push", "smash", "under_clear"]


def sha(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def external(name):
    spec = json.loads((cfg / "config.json").read_text())
    if name == "opponent_response.npz":
        url = spec["profile_source"]
        want = "f7f36cb537d8a7a99e674d917a9ae9d56adf7e84eb8225179992565877973987"
    else:
        url = (
            "https://github.com/lollipop190000/badminton_algorithm/releases/download/pr41-p50-rallies-20261209/"
            + name
        )
        want = json.loads((cfg / "release-assets.json").read_text())[name[:2].upper() + "_v2"]["sha256"]
    dest = cache / name

    if not dest.exists():
        import urllib.request

        with urllib.request.urlopen(url, timeout=180) as src:
            raw = src.read()
        assert hashlib.sha256(raw).hexdigest() == want
        dest.write_bytes(raw)
    assert sha(dest) == want
    return dest


def data(model="M0"):
    sup = ROOT / f"03_cql_v2_policy/results/budget_cql/runs/20261104-budget-cql-integrated-{model}-codex"
    op = np.load(external("opponent_response.npz"))
    params = json.loads((refit / "config.json").read_text())
    assert op["shot_labels"].tolist() == params["shot_order"] == shots
    joint = (op["pi"][..., None] * op["target"]).reshape(256, 8, 128)
    cdf = joint.cumsum(-1)
    cdf[:, :, -1] = 1.0
    prob = np.load(ROOT / "05_energy_budget/results/fatigue_terminal" / "baseline_train.npz")[
        "probability"
    ]
    mass = prob[..., 16:].sum(-1) / prob.sum(-1)
    tbl = pd.read_csv(refit / "coefficients.csv", float_precision="round_trip")
    tbl = tbl[tbl.model == model].set_index("shot_type").loc[shots]
    w, l = prob[..., 16].copy(), prob[..., 17].copy()
    w[0], l[0] = l[0].copy(), w[0].copy()
    odds = np.log(w / l) + tbl.a.to_numpy()
    beta = tbl.beta.to_numpy() / params["d_star_J_per_kg"]
    gamma = tbl.gamma.to_numpy() / params["d_star_J_per_kg"]
    c = np.load(sup / "costs.npz")
    ca, cb = c["cost_a"], c["cost_b"]
    z = np.load(sup / "support.npz")
    mask = z["levels"].reshape(4096, -1) > 0
    cnt = z["counts"].reshape(4096, -1)
    meta = json.loads((cfg / (model + "_v2") / "grid.json").read_text())
    f = cfg.parent / "20261209-response-strengths-v1/calibration/high/penalties.npz"
    assert sha(f) == meta["penalty_sha256"]
    pen = np.load(f)["context"].copy()
    assert np.array_equal(ca[0], cb[1]) and mask.any(1).all()
    k = SimpleNamespace(
        masks=mask,
        counts=cnt,
        terminal_mass=mass,
        log_odds=odds,
        self_slope=beta,
        opp_slope=gamma,
        costs=SimpleNamespace(cost_a=ca, cost_b=cb),
    )
    return SimpleNamespace(
        T=meta["total_budgets"][0], pen=pen, k=k, joint=joint, meta=meta, model=model, cdf=cdf
    )


def events(m, part):
    inp = ledger
    f = (
        pd.read_parquet(
            inp / "ledger_events.parquet", filters=[("model_id", "=", m + "_v2"), ("split", "=", part)]
        )
        .sort_values(["rally_id", "stroke_no"])
        .reset_index(drop=True)
    )
    path = ROOT / "01_data_16zone/results/processed"
    g = pd.read_csv(
        path / "merged_elite_QF_SF_F.csv", usecols=["rally_id", "stroke_no", "shot_type_standardized"]
    )
    prev = f.groupby("rally_id").action_index.shift()
    first = f.stroke_no == 4
    prev.loc[first] = (
        f.loc[first, "rally_id"]
        .map(g[g.stroke_no == 3].set_index("rally_id").shot_type_standardized)
        .map(dict(zip(shots, range(8))))
    )
    f["prev"] = prev.astype(int)
    assert f.match_id.nunique() == {"train": 62, "validation": 14, "test": 15}[part]
    assert first.sum() == f.terminal.sum() == f.rally_id.nunique()
    assert np.array_equal(f.rally_id.shift(-1).eq(f.rally_id), f.terminal.eq(0))
    assert np.array_equal(f.hitter.eq("A"), f.parity.eq(1))
    return f


def opencost(m, ids):
    g = pd.read_parquet(
        ledger / "ledger_records.parquet",
        columns=["model_id", "rally_id", "stroke_no", "event_cost_A", "event_cost_B"],
        filters=[("stroke_no", "<=", 3)],
    )
    g = g[g.model_id == m + "_v2"].pivot(
        index="rally_id", columns="stroke_no", values=["event_cost_A", "event_cost_B"]
    )
    return g.loc[ids].to_numpy().reshape(-1, 2, 3)
