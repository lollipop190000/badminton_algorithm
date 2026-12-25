"""Offline two-stroke targets. Both recorded players contribute as decision makers."""

from play import *
import torch
from torch import nn
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor

torch.set_num_threads(1)
SEEDS = list(range(42, 47))
MAIN = Rule(
    "long_short",
    peak=102.0,
    width=1.0,
    cut=50.7399165,
    recovery=46.7389195,
    bucket=9.3636,
    family=2.0,
    deep=42.789,
)
J2 = Rule("J2", peak=102.0, width=1.0, cut=50.0, recovery=46.0, bucket=9.0, family=2.0, deep=42.0)


def features(h, prev, x, y, a, b, T):
    return np.column_stack(
        (
            np.eye(16)[h // 256],
            np.eye(16)[h // 16 % 16],
            np.eye(16)[h % 16],
            np.eye(8)[prev],
            np.minimum(x / T, 2.5),
            np.minimum(y / T, 2.5),
            np.eye(3)[a],
            np.eye(3)[b],
        )
    ).astype("float32")


def path(d, q, rule):
    first = q.stroke_no.to_numpy() == 4
    op = opencost(d.model, q.rally_id[first])
    s = np.zeros((len(q), 2), np.int32)
    s[first] = init_short(rule, op)
    cost = q[["state_cost_A", "state_cost_B"]].to_numpy(float)
    D0 = q[["state_D_A", "state_D_B"]].to_numpy(float)
    np.testing.assert_allclose(D0[first], op.sum(2), atol=1.0e-4)
    cont = q.terminal.to_numpy() == 0
    np.testing.assert_allclose(D0[1:][cont[:-1]], (D0 + cost)[cont], atol=1.0e-4)
    for k in range(4, int(q.stroke_no.max())):
        i = np.flatnonzero((q.stroke_no.to_numpy() == k) & cont)
        s[i + 1] = newstate(rule, cost[i], s[i])
    fail = hazard(rule, d.T, D0, cost, s)
    survival = np.where(cont, (1.0 - fail).prod(1), 0.0)
    reach = (
        pd.Series(np.where(cont, survival, 1.0))
        .groupby(q.rally_id)
        .cumprod()
        .shift(1, fill_value=1.0)
        .to_numpy()
    )
    reach = np.where(first, 1.0, reach)
    return D0, s, fail, survival, reach


def prepare(m, path_fn=path):
    d = data(m)
    setup(d)
    q = events(m, "train")
    x, s, fail, surv, reach = path_fn(d, q, MAIN)
    n = len(q)
    i = np.arange(n)
    a = q.action_index.to_numpy(int)
    h = q.state_i.to_numpy(int)
    z = q.prev.to_numpy(int)
    t = q.recorded_target_zone.to_numpy(int)
    role = q.parity.to_numpy(int)
    side = 1 - role
    terminal = q.terminal.to_numpy(bool)
    u = a * 16 + t - 1
    row = ~terminal
    assert (t[row] > 0).all()
    for j, cost in enumerate((d.ca, d.cb)):
        np.testing.assert_allclose(
            cost[role[row], h[row], u[row]], q["state_cost_" + "AB"[j]][row], atol=1e-5
        )
    state = features(h, z, x[i, side], x[i, role], s[i, side], s[i, role], d.T)
    # Current hitter's +/-1 payoff. Convert the next recorded hitter's payoff to this player's sign.
    reward = np.where(
        terminal, np.where(q.hitter.eq(q.actual_rally_winner), 1.0, -1.0), fail[i, role] - fail[i, side]
    )
    j = np.minimum(i + 1, n - 1)
    r = reward - surv * reward[j]
    future = surv * surv[j]
    k = np.where(future > 0, i + 2, i)
    assert (role == role[k]).all() and (q.rally_id.values == q.rally_id.values[k]).all()
    assert np.max(np.abs(r) + future) < 1.00000001
    penalty = d.pen[h % 16, z, a]
    w = np.zeros((n, 128), "float32")
    known = t > 0
    w[i[known], u[known]] = 1.0
    b = ~known
    assert terminal[b].all()
    w[b] = d.cnt[h[b]] * (np.arange(128)[None, :] // 16 == a[b, None])
    w *= d.smask[h]
    ok = w.sum(1) > 0
    w[ok] /= w[ok].sum(1, keepdims=True)
    assert np.isfinite(state).all() and np.allclose(w[ok].sum(1), 1.0)
    report = dict(
        model=m,
        rows=n,
        used=int(ok.sum()),
        missing=int(b.sum()),
        soft=int((b & ok).sum()),
        dropped_known=int((known & ~ok).sum()),
        dropped_missing=int((~known & ~ok).sum()),
        weighted=float(reach[ok].sum()),
        training_matches=q.match_id.nunique(),
    )
    (R / f"{m}_dataset.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    np.savez(
        cache / f"{m}.npz",
        state=state[ok],
        nextstate=state[k[ok]],
        mask=d.smask[h[ok]],
        mask2=d.smask[h[k[ok]]],
        r=r[ok].astype("float32"),
        cont=future[ok].astype("float32"),
        penalty=penalty[ok].astype("float32"),
        reach=reach[ok].astype("float32"),
        w=w[ok],
    )


def network():
    return nn.Sequential(
        nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128)
    )


def run(pair):
    m, seed = pair
    v = {k: torch.from_numpy(a) for k, a in np.load(cache / f"{m}.npz").items()}
    logs = []
    for mode in ["BC", "CQL", "CQL_high"]:
        torch.manual_seed(seed)
        net = network()
        tgt = deepcopy(net)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        ix = torch.multinomial(v["reach"], 2400 * 256, replacement=True).reshape(-1, 256)
        for step, j in enumerate(ix, 1):
            pred = net(v["state"][j])
            masked = pred.masked_fill(~v["mask"][j], -1e6)
            w = v["w"][j]
            reg = (masked.logsumexp(1) - (w * pred).sum(1)).mean()
            if mode == "BC":
                loss = reg
            else:
                with torch.no_grad():
                    tv = tgt(v["nextstate"][j]).masked_fill(~v["mask2"][j], -1e6).amax(1)
                    y = v["r"][j] + v["cont"][j] * tv
                    if mode == "CQL_high":
                        y -= 2 * v["penalty"][j]
                td = ((pred - y[:, None]).square() * w).sum(1).mean()
                loss = td + 0.1 * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            if mode != "BC":
                with torch.no_grad():
                    for p, t in zip(net.parameters(), tgt.parameters()):
                        t.lerp_(p, 0.01)
            if step % 200 == 0:
                logs.append(
                    dict(
                        model=m,
                        method=mode,
                        seed=seed,
                        step=step,
                        loss=float(loss.detach()),
                        reg=float(reg.detach()),
                    )
                )
        assert np.isfinite([v["loss"] for v in logs]).all()
        torch.save(net.state_dict(), R / f"{m}_{mode}_{seed}.pt")
        print(logs[-1], flush=True)
    pd.DataFrame(logs).to_csv(R / f"{m}_{seed}_log.csv", index=False)


if __name__ == "__main__":
    for m in ("M0", "M3"):
        prepare(m)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(run, [(m, s) for m in ("M0", "M3") for s in SEEDS]))
