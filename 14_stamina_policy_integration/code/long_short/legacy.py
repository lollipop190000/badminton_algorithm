"""Recompute the 32 historical hard-budget conditions using the exact archived starts."""

from arena import *
from solve import hardfile, limits


class Prior:
    def __init__(self, d, seed):
        m = d.model.lower()
        f = runs / f"20261125-stamina-cql-{m}-training/stamina_cql_policy_seed{seed}.pt"
        p = torch.load(f, map_location="cpu", weights_only=True)
        cfg = json.loads(
            (runs / f"20261125-stamina-cql-{m}-replay/stamina_cql_dataset_contract.json").read_text()
        )
        assert p["state_dimension"] == 53 and cfg["cost_fingerprint"] == p["cost_fingerprint"]
        assert p["mask_sha256"] == hashlib.sha256(d.smask.tobytes()).hexdigest()
        self.scale = np.array(
            [1.0, p["budget_scale"], p["budget_scale"], p["spent_scale"], p["spent_scale"]]
        )
        layers = []
        n = 53
        for dim in p["hidden_layers"]:
            layers.extend((nn.Linear(n, dim), nn.ReLU()))
            n = dim
        layers.append(nn.Linear(n, 128))
        self.net = nn.Sequential(*layers)
        self.net.load_state_dict(
            {k.removeprefix("network."): v for k, v in p["model_state_dict"].items()}
        )
        self.net.eval()

    def legacy(self, d, h, parity, x, y, capacity):
        a, b = capacity[0] - x, capacity[1] - y
        if parity == 0:
            a, b, x, y = b, a, y, x
        assert (a > 0).all() and (b > 0).all()
        state = np.column_stack(
            [
                np.eye(16)[h // 256],
                np.eye(16)[h // 16 % 16],
                np.eye(16)[h % 16],
                np.column_stack([np.full(len(h), parity), a, b, x, y]) / self.scale,
            ]
        ).astype("float32")
        q = self.net(torch.from_numpy(state)).numpy()
        return np.where(d.smask[h], q, -np.inf).argmax(1)


def original_cases(m, a, b, prev):
    cases = []
    for r in (0, 1):
        qa, qb = (a, b) if r else (b, a)
        L = [25, 50, 75, 90]
        cid = 8 * L.index(qa) + 2 * L.index(qb) + r
        src = runs / f"20261125-frozen-stamina-paired-full-codex/{m}_v2/condition_{cid:02d}.npz"
        with np.load(src) as v:
            f = pd.DataFrame(
                {
                    "rally_id": v["rally_id"],
                    "opening_state": v["state"].astype(int),
                    "opening_A": v["opening_a"],
                    "opening_B": v["opening_b"],
                    "path_seed": 20261126 + 1000 * cid,
                    "focal": "A" if r else "B",
                }
            )
        assert len(f) == 20000
        f["opening_incoming"] = f.rally_id.map(prev)
        f["condition"] = cid
        f["qa"], f["qb"] = qa, qb
        cases.append(f)
    return prepare_cases(m, cases)


def evaluate(m):
    f = events(m, "train")
    prev = f[f.stroke_no == 4].set_index("rally_id").prev.map(dict(enumerate(shots)))
    d = ready(m)
    L = limits(m)
    nets = [(s, Prior(d, s)) for s in SEEDS]
    for a in L:
        for b in L:
            out = cache / f"legacy_{m}_{a}_{b}.csv"
            if out.exists():
                continue
            p = hardfile(m, a, b, 35)
            if not p.with_suffix(".json").exists():
                if "--ready" in sys.argv:
                    continue
                raise FileNotFoundError(p)
            cases = original_cases(m, a, b, prev)
            pol = Policy(hard, np.load(p, mmap_mode="r"), float(L[a] / 35))
            pol.limits = (L[a], L[b])
            rows = []
            for seed, k in [(0, pol)] + nets:
                u = simulate(d, d, cases, k, hard, pol.limits)
                for frame, z in zip(cases, np.split(u, 2)):
                    q = frame.iloc[0]
                    rows.append(
                        dict(
                            model=m,
                            condition=q.condition,
                            qa=q.qa,
                            qb=q.qb,
                            focal=q.focal,
                            method="CQL53" if seed else "Bellman",
                            seed=seed,
                            **stats(z),
                        )
                    )
            pd.DataFrame(rows).to_csv(out, index=False)
            print(
                m,
                a,
                b,
                np.mean([k["score"] for k in rows[:2]]),
                np.mean([k["score"] for k in rows[2:]]),
                flush=True,
            )
    files = list(cache.glob("legacy_" + m + "_*.csv"))
    if len(files) == 16:
        table = pd.concat([pd.read_csv(p) for p in files]).sort_values(["condition", "seed"])
        assert (table.groupby("condition").size() == 6).all() and len(table) == 192
        table.to_csv(R / f"{m}_legacy.csv", index=False)


if __name__ == "__main__":
    set_num_threads(3)
    for m in ["M0", "M3"]:
        evaluate(m)
