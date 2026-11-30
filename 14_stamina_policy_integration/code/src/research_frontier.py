"""Optimize natural-end wins against mean consumption in a fixed Markov model."""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.stamina_environment import rollout


def nondominated(points, tolerance=1e-9):
    ordered = sorted(range(len(points)), key=lambda j: (points[j][0], -points[j][1]))
    accepted = []
    best = -np.inf
    for index in ordered:
        if points[index][1] > best + tolerance:
            accepted.append(index)
            best = points[index][1]
    return accepted


class NaturalEndModel:
    """Two-turn Bellman equations with no reward or stop at budget exhaustion."""

    def __init__(self, kernel):
        if kernel.strict_hazards is None:
            raise ValueError('The natural-end solver requires stationary hazards')
        hazard = kernel.strict_hazards
        cost = kernel.costs
        continuation = hazard[..., 2, None]
        terminal = 1 - continuation
        self.cont = np.broadcast_to(continuation, (2, 4096, 8, 16)).reshape(2, 4096, 128)
        self.win = np.repeat(np.stack([hazard[0, :, :, 0], hazard[1, :, :, 1]]), 16, axis=2)
        self.a = (terminal * cost.terminal_a[..., None] + continuation * cost.cost_a).reshape(2, 4096, 128)
        self.b = (terminal * cost.terminal_b[..., None] + continuation * cost.cost_b).reshape(2, 4096, 128)
        self.joint = kernel.joint
        self.mask = kernel.masks
        self.follow_zone = (np.arange(4096)[:, None] % 256) * 16 + np.arange(16)
        self.follow = np.tile(self.follow_zone, (1, 8))
        self.opponent_cont = (self.joint[0]*self.cont[0]).reshape(4096, 8, 16).sum(axis=1)
        self.row = np.arange(4096)

    def solve(self, reward, policy=None, tolerance=2e-11):
        fixed = policy is not None
        opponent = (reward[0] * self.joint[0]).sum(axis=1)
        va = np.zeros(4096)
        if fixed:
            own = reward[1, self.row, policy]
            after = self.follow[self.row, policy]
            continuation = self.cont[1, self.row, policy]
        for _ in range(10000):
            vb = opponent + (self.opponent_cont * va[self.follow_zone]).sum(axis=1)
            if fixed:
                new = own + continuation * vb[after]
            else:
                q = np.where(self.mask, reward[1] + self.cont[1]*vb[self.follow], -np.inf)
                new = q.max(axis=1)
            residual = np.max(np.abs(new - va))
            va = new
            if residual < tolerance:
                return va, vb, (policy if fixed else q.argmax(axis=1)), float(residual)
        raise RuntimeError('Natural-end Bellman iteration did not converge')


def evaluate_frontier(model_id, kernel, opening, trials, seed):
    model = NaturalEndModel(kernel)
    kernel = replace(kernel, exhaust=False)
    side = opening[opening.model_id.eq(model_id) & opening.split.eq('train')]
    max_opening = side[['opening_A', 'opening_B']].max().max() + 1
    raw = []
    cohorts = {p: side[side.parity.eq(p)] for p in (0, 1)}
    weights = [0., .00005, .0001, .0002, .0004, .0008, .0012, .0018, .0025,
               .0035, .005, .0075, .01, .02]
    for weight in weights:
        _, _, policy, residual = model.solve(model.win - weight * model.a)
        win = model.solve(model.win, policy)[0]
        cost_own = model.solve(model.a, policy)[0]
        cost_opp = model.solve(model.b, policy)[0]
        length = model.solve(np.ones_like(model.win), policy)[0]
        rows = []
        for parity, cohort in cohorts.items():
            state = cohort.state_i.to_numpy(int)
            own = 'A' if parity else 'B'
            opp = 'B' if parity else 'A'
            exact = [win[state].mean(), (cost_own[state] + cohort[f'opening_{own}']).mean(),
                     (cost_opp[state] + cohort[f'opening_{opp}']).mean(), length[state].mean() + 3]
            samples = cohort.iloc[np.random.default_rng(seed + parity).integers(len(cohort), size=trials)]
            sample_states = samples.state_i.to_numpy(int)
            trial_win = win[sample_states]
            trial_cost = cost_own[sample_states] + samples[f'opening_{own}'].to_numpy()
            trial_opp = cost_opp[sample_states] + samples[f'opening_{opp}'].to_numpy()
            result = rollout(kernel, lambda i, r, a, b, da, db, u: policy[i], sample_states, parity,
                             max_opening, max_opening, samples.opening_A.to_numpy(), samples.opening_B.to_numpy(),
                             seed + 100 + parity)
            mc_win = result['outcome_A'] if parity else 1-result['outcome_A']
            mc_cost = result[f'total_cost_{own.lower()}']
            mc_opp = result[f'total_cost_{opp.lower()}']
            discrepancies = [real - predicted for real, predicted in [(mc_win, trial_win), (mc_cost, trial_cost),
                                                                         (mc_opp, trial_opp)]]
            z = [abs(d.mean()) / max(d.std(ddof=1)/np.sqrt(len(d)), 1e-10) for d in discrepancies]
            if max(z) > 5 or not np.isin(result['reason'], [0, 1]).all():
                raise ValueError(f'Natural-end model disagrees with exact-cost simulation: {z}')
            rows.append(dict(win=exact[0], cost=exact[1], opponent_cost=exact[2], full_length=exact[3],
                             mc_win_error=discrepancies[0].mean(), mc_cost_error=discrepancies[1].mean(),
                             max_mc_z=max(z)))
        averaged = pd.DataFrame(rows).mean().to_dict()
        averaged['max_mc_z'] = max(row['max_mc_z'] for row in rows)
        raw.append(dict(model=model_id, weight=weight, residual=residual, **averaged))
    accepted = set(nondominated([(row['cost'], row['win']) for row in raw]))
    for j, row in enumerate(raw):
        row['nondominated'] = j in accepted
    return raw
