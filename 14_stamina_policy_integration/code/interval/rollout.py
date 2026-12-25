from solver import *


@torch.inference_mode()
def rollout(d, env, cases, policy, ht, tab, offset=0, trace=None):
    judge = MAIN
    # Choose from the frozen training model d, use env only for the simulated outcomes.
    out = []
    history_rule = policy.rule if isinstance(policy, Policy) and policy.rule.m > 1 else MAIN
    for a in cases:
        seed = int(a.path_seed.iat[0]) + offset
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
                    chosen = pick(d, policy, ht, i, incoming, x, y, f[ids, 0], f[ids, 1])
                else:
                    z = features(i, incoming, x, y, f[ids, 0], f[ids, 1], d.T)
                    values = policy(torch.from_numpy(z)).numpy()
                    chosen = np.where(d.smask[i], values, -np.inf).argmax(1)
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
            pa, pb, both = at(tab, r, i, chosen, g[ids, 0], g[ids, 1])
            badx = ea < pa
            cond = np.divide(
                np.where(badx, both, pb - both),
                np.where(badx, pa, 1 - pa),
                out=np.zeros(len(i)),
                where=np.where(badx, pa, 1 - pa) > 0,
            )
            bady = eb < cond
            status[ids] = np.select(
                [nat & win, nat, badx & bady, badx, bady], [0, 1, 4, 2, 3], default=-1
            )
            if trace is not None:
                trace.append(
                    np.column_stack(
                        (
                            np.full(len(ids), r),
                            np.full(len(ids), t + 4),
                            i,
                            chosen,
                            g[ids, 1],
                            status[ids],
                            F,
                            pb,
                            da[ids],
                            db[ids],
                        )
                    )
                )
            da[ids] += C
            db[ids] += F
            f[ids, 0] = newstate(history_rule, C, f[ids, 0])
            f[ids, 1] = newstate(history_rule, F, f[ids, 1])
            g = f
            hst[ids] = i % 256 * 16 + chosen % 16
            prev[ids] = sh
            count[ids] += 1
        assert (status >= 0).all()
        payoff = np.array([1.0, 0.0, 0.0, 1.0, 0.5])[status]
        out.append(np.column_stack((payoff, status, count, plan, costpen, unseen)))
    return np.vstack(out)
