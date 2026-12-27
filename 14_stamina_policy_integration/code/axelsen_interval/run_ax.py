import os
import hashlib
import sys
from pathlib import Path
import json

AX_SOURCE = Path(__file__).resolve().parent
repo = AX_SOURCE.parents[2]
here = Path(os.environ["AXELSEN_OUT"]).resolve()
if here.is_relative_to(repo):
    raise ValueError("Use a scratch directory outside the repository")
here.mkdir(parents=True, exist_ok=True)
os.environ["INTERVAL_RUN"] = str(here)
os.environ["STAMINA_OUT"] = str(here / "reference")
sys.path.insert(0, str(AX_SOURCE.parent / "interval"))
from metrics import *  # noqa: F403
from cohort import refit as fit_respondent, profile as ax_counts

recorded = AX_SOURCE.parents[1] / "results/runs/20261225-interval-short"


def change_joint(d, pi, target):
    assert pi.shape == (256, 8, 8) and target.shape == (256, 8, 8, 16)
    d.joint = (pi[..., None] * target).reshape(256, 8, 128)
    np.testing.assert_allclose(d.joint.sum(-1), 1.0, rtol=0, atol=2e-13)
    d.cdf = d.joint.cumsum(2)
    d.cdf[:, :, -1] = 1
    d.opp = np.ascontiguousarray(d.joint.transpose(0, 2, 1))
    d.modeldata = (d.mass, d.odds, d.sa, d.sb, d.pen, d.opp)
    return d


def personal(d):
    return change_joint(d, *fit_respondent(*ax_counts()))


def gettab(d):
    assert np.isclose(d.T, 348.25612593448403)
    tab = risk(d, *json.loads((AX_SOURCE / "settings.json").read_text())["risk_args"])
    return tab, packed(d, tab)


def read_p(d, source="personal"):
    path = here / "value.npy" if source == "personal" else save / "Tmix2.npy"
    return Policy(MAIN, np.load(path, mmap_mode="r"), 2.5 * d.T / 10)


def starts():
    refs = json.loads((AX_SOURCE / "high43.json").read_text())
    a = make_cases("M0", "reference")[1]
    r = (
        a.set_index("trial")
        .loc[[int(x["row"]["trial"]) for x in refs]]
        .copy()
        .reset_index()
    )
    assert r.focal.eq("A").all() and r.condition.eq(11).all()
    op = opencost("M0", r.rally_id)
    s = init_short(MAIN, op)
    r["ha"], r["hb"] = s[:, 0], s[:, 1]
    for i, z in enumerate(refs):
        t = z["row"]
        assert (
            t["incoming_shot"] == r.opening_incoming[i]
            and t["state"] == r.opening_state[i]
        )
        np.testing.assert_allclose(
            [t["budget_a"], t["budget_b"]],
            348.25612593448403 - op[i].sum(1),
            atol=0.00001,
            rtol=0.0,
        )
    a = r[
        [
            "trial",
            "rally_id",
            "opening_A",
            "opening_B",
            "opening_incoming",
            "opening_state",
            "ha",
            "hb",
        ]
    ].copy()
    for j in range(3):
        for k in range(2):
            a["c" + ("A", "B")[k] + str(j + 1)] = op[:, k, j]
    a.to_csv(here / "starts.csv", index=False)
    return a


if __name__ == "__main__":
    set_num_threads(6)
    print(starts().iloc[:, :8].to_string(index=False), flush=True)
    d = personal(ready("M0"))
    tab, ht = gettab(d)
    t = time.time()
    print("personal grid M0 10x10 Tmix2", flush=True)
    p = solve(d, ht, n=10, linear=True)
    np.save(here / "value.npy", p.v)
    r = residual(d, p, tab, ht)
    print("residual", r, "runtime", time.time() - t, flush=True)
    (here / "solve.json").write_text(
        json.dumps(
            dict(
                residual=r,
                seconds=time.time() - t,
                hash=hashlib.sha256((here / "value.npy").read_bytes()).hexdigest(),
                n=10,
            )
        )
    )
