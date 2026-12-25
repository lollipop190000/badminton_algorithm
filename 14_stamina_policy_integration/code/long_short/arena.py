"""Policy-blind evaluation model. None of these estimates are used to train policies."""

from learn import *
from scipy.optimize import minimize


def make_cases(m, part, rep=50):
    if part == "reference":
        with zipfile.ZipFile(external(f"{m.lower()}-pr41-p50-rallies.zip")) as z:
            return [
                pd.read_parquet(io.BytesIO(z.read(f"incoming/condition_{c}/rallies.parquet")))
                for c in (10, 11)
            ]
    q = events(m, part)
    q = q[q.stroke_no == 4].copy()
    opening = pd.read_parquet(
        (ledger) / "ledger_opening.parquet", filters=[("model_id", "=", m + "_v2"), ("split", "=", part)]
    )
    q = q.set_index("rally_id").loc[opening.rally_id].reset_index()
    q["opening_incoming"] = np.array(shots)[q.prev]
    q["opening_state"] = q.state_i
    q["focal"] = q.hitter
    q["path_seed"] = 20292472 + 1000 * q.parity.astype(int)
    return [pd.concat([q[q.parity == r]] * rep, ignore_index=True) for r in (0, 1)]


def pooled(h, context, y, width, k, alpha, prior):
    for n in [1, 16, 256] + ([4096] if width == 4096 else []):
        count = np.zeros((n, k, prior.shape[-1]))
        np.add.at(count, (h % n, context, y), 1.0)
        prior = (count + alpha * prior[np.arange(n) % len(prior)]) / (
            count.sum(2, keepdims=True) + alpha
        )
    return prior


def estimate(f, alpha=20, *, part="test"):
    # Training-format empirical transitions: shot-specific win/loss/continue given three zones.
    assert part in ("test", "validation") and set(f.split) == {part}
    h = f.state_i.to_numpy(int)
    a = f.action_index.to_numpy(int)
    prev = f.prev.to_numpy(int)
    end = f.terminal.to_numpy(bool)
    win = f.hitter.eq(f.actual_rally_winner).to_numpy()
    y = np.where(end, 1 - win.astype(int), 2)
    prior = np.bincount(y, minlength=3) + 0.5
    prob = pooled(h, a, y, 4096, 8, alpha, (prior / prior.sum())[None, None, :])
    mass = prob[..., 0] + prob[..., 1]
    off = np.log(prob[..., 0] / prob[..., 1])
    # Regularized conditional log odds. Refit only from the evaluation population.
    D = f[["state_D_A", "state_D_B"]].to_numpy(float)
    side = 1 - f.parity.to_numpy(int)
    ix = np.flatnonzero(end)
    X = np.column_stack([np.ones(len(ix)), -D[ix, side[ix]] / 400, D[ix, 1 - side[ix]] / 400])

    def obj(x):
        z = off[h[ix], a[ix]] + X @ x
        v = np.logaddexp(0, z) - win[ix] * z
        return v.sum() + 5 * (x @ x), X.T @ (expit(z) - win[ix]) + 10 * x

    fit = minimize(
        obj, np.zeros(3), jac=True, method="L-BFGS-B", bounds=[(None, None), (0, None), (0, None)]
    )
    assert fit.success
    c, b, g = fit.x
    # Opponent response after controlled fourth or later stroke. Pool in previous-stroke context.
    valid = f.stroke_no.to_numpy() >= 5
    base = np.bincount(a[valid], minlength=8) + 0.5
    pi = pooled(h[valid], prev[valid], a[valid], 256, 8, alpha, (base / base.sum())[None, None, :])
    v = valid & ~end
    target = f.recorded_target_zone.to_numpy(int)[v] - 1
    assert (target >= 0).all()
    prior = np.zeros((8, 16)) + 0.5
    np.add.at(prior, (a[v], target), 1.0)
    prior = prior / prior.sum(1, keepdims=True)
    dest = pooled(h[v], prev[v] * 8 + a[v], target, 256, 64, alpha, np.tile(prior, (8, 1))[None, :])
    joint = (pi[:, :, :, None] * dest.reshape(256, 8, 8, 16)).reshape(256, 8, 128)
    np.testing.assert_allclose(joint.sum(2), 1.0)
    cdf = joint.cumsum(2)
    cdf[:, :, -1] = 1.0
    return SimpleNamespace(
        cdf=cdf,
        mass=np.stack([mass] * 2),
        odds=np.stack([off + c] * 2),
        sa=np.full(8, b / 400.0),
        sb=np.full(8, g / 400.0),
        coef=fit.x.tolist(),
    )


def load_policy(d, rule, n):
    v = np.load(cache / f"{d.model}_{rule.name}_{n}.npy", mmap_mode="r")
    return Policy(rule, v, 2.5 * d.T / n)


def load_net(m, method, seed):
    net = network()
    net.load_state_dict(torch.load(R / f"{m}_{method}_{seed}.pt", map_location="cpu", weights_only=True))
    return net.eval()


@torch.inference_mode()
def simulate(d, env, cases, policy, judge=MAIN, limits=None):
    # Choose from the frozen training model d, use env only for the simulated outcomes.
    out = []
    history_rule = policy.rule if isinstance(policy, Policy) and policy.rule.m > 1 else MAIN
    for a in cases:
        seed = int(a.path_seed.iat[0])
        rng = np.random.default_rng(seed)
        extra = np.random.default_rng(20000053 + seed)
        n = len(a)
        hst = a.opening_state.to_numpy(dtype=np.int64, copy=True)
        prev = a.opening_incoming.map(dict(zip(shots, range(8)))).to_numpy(dtype=np.int64, copy=True)
        parity = int(a.focal.iloc[0] == "A")
        da = a["opening_A" if parity else "opening_B"].to_numpy(copy=True)
        db = a["opening_B" if parity else "opening_A"].to_numpy(copy=True)
        op = a.attrs["opening"]
        f = init_short(history_rule, op)
        g = init_short(judge, op)
        status = np.full(n, -1, dtype=int)
        count = np.zeros(n, int)
        costpen = np.zeros(n)
        plan = np.zeros(n, int)
        unseen = np.zeros(n, int)
        for t in range(1000):
            ids = np.flatnonzero(status < 0)
            if len(ids) == 0:
                break
            au = rng.random(n)[ids]
            tu = rng.random(n)[ids]
            ea = extra.random(n)[ids]
            eb = extra.random(n)[ids]
            r = 1 - t % 2
            i = hst[ids]
            incoming = prev[ids]
            x = da[ids]
            y = db[ids]
            if r:
                if isinstance(policy, Policy):
                    chosen = choose(d, policy, i, incoming, x, y, f[ids, 0], f[ids, 1])
                elif hasattr(policy, "legacy"):
                    chosen = policy.legacy(d, i, parity, x, y, limits)
                else:
                    z = features(i, incoming, x, y, f[ids, 0], f[ids, 1], d.T)
                    q = policy(torch.from_numpy(z)).numpy()
                    chosen = np.where(d.smask[i], q, -np.inf).argmax(1)
                assert d.smask[i, chosen].all()
                costpen[ids] += d.pen[i % 16, incoming, chosen // 16]
                unseen[ids] += d.obs[i, chosen] == 0
                if t == 0:
                    plan[:] = chosen
            else:
                low = np.zeros(len(ids), int)
                high = low + 127
                for _ in range(7):
                    mid = (low + high) // 2
                    greater = au >= env.cdf[i % 256, incoming, mid]
                    low = np.where(greater, mid + 1, low)
                    high = np.where(greater, high, mid)
                chosen = low
            C = d.ca[r, i, chosen]
            F = d.cb[r, i, chosen]
            sh = chosen // 16
            own, opp = (x, y) if r else (y, x)
            mass = env.mass[r, i, sh]
            p = mass * expit(env.odds[r, i, sh] - env.sa[sh] * own + env.sb[sh] * opp)
            loss = tu < (mass - p)
            nat = tu < ((mass - p) + p)
            win = loss != (r == 1)
            if judge.power < 0:
                badx = x + C >= limits[0]
                bady = y + F >= limits[1]
            else:
                badx = ea < hazard(judge, d.T, x, C, g[ids, 0])
                bady = eb < hazard(judge, d.T, y, F, g[ids, 1])
            status[ids] = np.select(
                [nat & win, nat, badx & bady, badx, bady], [0, 1, 4, 2, 3], default=-1
            )
            da[ids] += C
            db[ids] += F
            f[ids, 0] = newstate(history_rule, C, f[ids, 0])
            f[ids, 1] = newstate(history_rule, F, f[ids, 1])
            if judge.m > 1:
                g[ids, 0] = newstate(judge, C, g[ids, 0])
                g[ids, 1] = newstate(judge, F, g[ids, 1])
            hst[ids] = i % 256 * 16 + chosen % 16
            prev[ids] = sh
            count[ids] += 1
        assert (status >= 0).all()
        payoff = np.array([1.0, 0.0, 0.0, 1.0, 0.5])[status]
        out.append(np.column_stack((payoff, status, count, plan, costpen, unseen)))
    return np.vstack(out)


def prepare_cases(m, cases):
    for a in cases:
        op = opencost(m, a.rally_id)
        np.testing.assert_allclose(op.sum(2), a[["opening_A", "opening_B"]].to_numpy(), atol=1.0e-4)
        a.attrs["opening"] = op if a.focal.iloc[0] == "A" else op[:, ::-1].copy()
    return cases


def ready(m):
    d = data(m)
    setup(d)
    train = events(m, "train")
    f = train[train.terminal == 0]
    d.obs = np.zeros((4096, 128), int)
    np.add.at(d.obs, (f.state_i, f.action_index * 16 + f.recorded_target_zone - 1), 1)
    return d


def stats(u):
    st = u[:, 1]
    return dict(
        n=len(u),
        score=u[:, 0].mean(),
        natural=(st == 0).mean(),
        loss=(st == 1).mean(),
        own=(st == 2).mean(),
        opponent=(st == 3).mean(),
        tie=(st == 4).mean(),
        length=u[:, 2].mean() + 3,
        penalty=u[:, 4].mean(),
        unsupported=u[:, 5].sum() / np.ceil(u[:, 2] / 2).sum(),
    )
