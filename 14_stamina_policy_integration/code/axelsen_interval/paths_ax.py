from run_ax import *


def shot(u):
    return shots[int(u) // 16] + " Z" + str(int(u) % 16 + 1)


def query(d, p, ht, h, l, x, y, a, b):
    return int(
        pick(
            d,
            p,
            ht,
            *[
                np.array([v], dtype=t)
                for v, t in zip(
                    (h, l, x, y, a, b), (int, int, float, float, np.int32, np.int32)
                )
            ],
        )[0]
    )


def step(d, tab, r, h, act, x, y, a, b):
    ca = d.ca[r, h, act]
    cb = d.cb[r, h, act]
    qa, qb, ab = at(tab, r, h, act, a, b)
    joint = np.clip(1.0 - qa - qb + ab, 0.0, 1.0)
    w = 1.0 - d.mass[r, h, act // 16]
    return (
        (
            h % 256 * 16 + act % 16,
            act // 16,
            x + ca,
            y + cb,
            newstate(MAIN, ca, a),
            newstate(MAIN, cb, b),
        ),
        w * joint,
        qa,
        qb,
        ab,
    )


def seq(d, p, tab, ht, first=None):
    data = []
    ref = json.loads((AX_SOURCE / "high43.json").read_text())
    for i, t in starts().iterrows():
        h = int(t.opening_state)
        state = (
            h,
            shots.index(t.opening_incoming),
            t.opening_A,
            t.opening_B,
            int(t.ha),
            int(t.hb),
        )
        u = query(d, p, ht, *state) if first is None else int(first[i])
        (j, l, x, y, a, b), s1, qa, qb, ab = step(d, tab, 1, h, u, *state[2:])
        allu = np.arange(128)
        _, s2, *_ = step(d, tab, 0, j, allu, x, y, a, b)
        raw = d.joint[j % 256, l].copy()
        q = raw * s2
        assert q.sum() > 0
        cond = q / q.sum()
        assert abs(cond.sum() - 1) < 1e-12
        resp = []
        ids = np.argsort(-cond)
        for v in ids[:3]:
            nex, prob, *_ = step(d, tab, 0, j, int(v), x, y, a, b)
            reply = query(d, p, ht, *nex)
            resp.append(
                dict(
                    action=int(v),
                    shot=shot(v),
                    p=float(cond[v]),
                    raw=float(raw[v]),
                    next=shot(reply),
                    nextaction=reply,
                    follow_support=int(d.obs[nex[0], reply]),
                    reach6=float(prob * s1 * raw[v]),
                )
            )
        old = ref[i]
        entry = dict(
            id=i + 1,
            history=old["row"]["history"],
            incoming=t.opening_incoming,
            stages=[int(t.ha), int(t.hb)],
            rally=t.rally_id,
            first=shot(u),
            action=u,
            prior=old["row"]["shot"] + " Z" + str(old["row"]["target"]),
            first_support=int(d.obs[h, u]),
            arrival5=float(s1),
            arrival6=float(s1 * q.sum()),
            opponent_stop=float(qb),
            responses=resp,
        )
        data.append(entry)
    return data


def print_seq(result):
    for t in result:
        first = t["responses"][0]
        print(
            t["id"],
            t["prior"],
            "->",
            t["first"],
            "support",
            t["first_support"],
            "reach5+6",
            round(t["arrival5"], 6),
            round(t["arrival6"], 6),
            first["shot"],
            round(first["p"] * 100, 3),
            first["next"],
            "support",
            first["follow_support"],
        )


if __name__ == "__main__":
    set_num_threads(5)
    d = ready("M0")
    tab, ht = gettab(d)
    gp = read_p(d, "generic")
    print("generic value check", residual(d, gp, tab, ht))
    generic = seq(d, gp, tab, ht)
    personal(d)
    p = read_p(d)
    specific = seq(d, p, tab, ht)
    for filename, results in [("generic", generic), ("ax", specific)]:
        print(filename)
        print_seq(results)
        (here / (filename + ".json")).write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
