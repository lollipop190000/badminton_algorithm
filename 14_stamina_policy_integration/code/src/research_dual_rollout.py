"""Exact-cost rollouts with optional opponent control and placement error."""
import numpy as np


def dual_rollout(kernel, policy, states, parity, total_a, total_b, opening_a, opening_b, seed,
            max_steps=10000, trace=None, other_policy=None, landing=None):
    """Pair draws by trial and hit, and retain signed terminal balances."""
    i = np.asarray(states, dtype=int).copy()
    n = len(i)
    r = np.full(n, parity, dtype=int)
    da, db = np.broadcast_to(opening_a, (n,)).astype(float), np.broadcast_to(opening_b, (n,)).astype(float)
    if (not n or not np.isfinite([total_a, total_b]).all() or not np.isfinite([da, db]).all()
            or (da < 0).any() or (db < 0).any() or (da >= total_a).any() or (db >= total_b).any()):
        raise ValueError('Invalid or ineligible fourth-hit entry')
    initial_a, initial_b = da.copy(), db.copy()
    rng = np.random.default_rng(seed)
    landing_rng = np.random.default_rng(np.random.SeedSequence([seed, 1])) if landing is not None else None
    outcome = np.full(n, np.nan)
    reason = np.full(n, -1, dtype=np.int8)
    steps, recommendations = np.zeros(n, dtype=np.int32), np.zeros(128, dtype=np.int64)
    support_sum, own_actions = 0, 0
    first = np.full(n, -1, dtype=np.int16)
    for _ in range(max_steps):
        ids = np.flatnonzero(reason < 0)
        if not len(ids):
            break
        action_u, terminal_u = rng.random(n)[ids], rng.random(n)[ids]
        ii, rr = i[ids], r[ids]
        aa, bb = total_a - da[ids], total_b - db[ids]
        own = rr == parity
        actions = np.empty(len(ids), dtype=int)
        for focal_turn, controller in ((True, policy), (False, other_policy)):
            mask = own if focal_turn else ~own
            if not mask.any():
                continue
            if controller is None:
                actions[mask] = kernel.sample(ii[mask], rr[mask], action_u[mask])
                continue
            chosen = np.asarray(controller(ii[mask], rr[mask], aa[mask], bb[mask], da[ids[mask]], db[ids[mask]], action_u[mask]))
            if (not np.issubdtype(chosen.dtype, np.integer) or (chosen < 0).any() or (chosen >= 128).any()
                    or not kernel.masks[ii[mask], chosen].all()):
                raise ValueError('Controller violated common action mask')
            actions[mask] = chosen
            if focal_turn:
                recommendations += np.bincount(chosen, minlength=128)
                support_sum += int(kernel.counts[ii[mask], chosen].sum())
                own_actions += int(mask.sum())
        if not steps.any():
            first[:] = actions
        executed = actions if landing is None else landing(actions, own, landing_rng.random(n)[ids])
        out = kernel.step(ii, rr, aa, bb, executed, terminal_u, da[ids], db[ids])
        if trace is not None:
            trace(ids, ii, rr, aa, bb, actions, da[ids], db[ids], out)
        i[ids], r[ids] = out['i'], out['r']
        da[ids] += out['cost_a']
        db[ids] += out['cost_b']
        steps[ids] += 1
        done = out['reason'] >= 0
        reason[ids[done]] = out['reason'][done]
        outcome[ids[done]] = (out['reward_A'][done] + 1.) / 2.
    if (reason < 0).any():
        raise RuntimeError('Censored rollouts; report failure without imputing winners')
    return dict(outcome_A=outcome, reason=reason, steps=steps, first_action=first,
                cost_a=da-initial_a, cost_b=db-initial_b, total_cost_a=da, total_cost_b=db,
                remaining_a=total_a-da, remaining_b=total_b-db, recommendations=recommendations,
                mean_support=support_sum/own_actions)
