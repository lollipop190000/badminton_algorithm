"""Recompute #40 HIGH for the archived #30 Axelsen three-zone opponent, p50/p50."""
from pathlib import Path
import sys, json, time
from dataclasses import replace
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / 'm0-high-pr41-source'
RUNTIME = REPO / '.runtime'
sys.path.insert(0, str(RUNTIME))
import numpy as np
import numba
from scripts.solve_high_pr41_p50 import (archive_grid, file_sha, report, player_symmetric,
    pairs_for_grid, start_values, load_ledger, StrengthCohort, solve_grid, sampled_residual,
    TOPIC, MID_RALLY_ACTIONS, build_environments)
from src.axelsen_opponent import load_profile
PROFILE = REPO / '03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison/profile.npz'
HIGH = TOPIC / 'results/runs/20261209-response-strengths-v1/calibration/high/penalties.npz'

def inputs(model):
    if file_sha(PROFILE) != 'c494a8bbd5c08173b6be7007cf4be5547b99a6c8b1992059d176a828449e1612' or file_sha(HIGH) != '22322e72b7451bd9633f006bc9da3985454424115ed6116a4fdc3d803ed5b774':
        raise ValueError('Unexpected opponent profile or HIGH table')
    system, strict, env, _ = build_environments(RUNTIME, model)
    k = env['C']
    if not player_symmetric(system,strict) or any(not np.allclose(v[0],v[1],atol=1e-12,rtol=0)
            for v in (k.terminal_mass,k.log_odds)):
        raise ValueError('A/B exchange symmetry failed')
    pi, target = load_profile(PROFILE)
    # Canonical focal turn is 1. Opponent is always 0 during recursion.
    joint = k.joint.copy()
    joint[0] = (pi[...,None]*target).reshape(4096,128)
    k = replace(k,joint=joint)
    with np.load(HIGH,allow_pickle=False) as f:
        penalty = f['context']
    assert penalty.shape == (16,8,8)
    cohort = StrengthCohort(RUNTIME,load_ledger(REPO,model,k.costs),model)
    cases = pairs_for_grid(cohort,50,50)
    assert len(cases)==2 and all(len(c.entries)==20000 and c.total_a==c.total_b==cases[0].total_a for c in cases)
    return k,penalty,cases

def solve(model):
    numba.set_num_threads(8)
    out = ROOT/model
    out.mkdir(exist_ok=True)
    report(f'{model} loading inputs; 8 CPU threads')
    k,penalty,cases = inputs(model)
    budget = cases[0].total_a
    attempts = []
    previous = None
    for n in (35,70):
        path = out/f'grid-{n}x{n}.npy'
        t = time.perf_counter()
        report(f'{model} {n}x{n} starting, budget={budget}')
        grid = solve_grid(k,budget,budget,penalty,(n,n),path,
            progress=lambda i,m: report(f'{model} {n}x{n} diagonal {i}/{m} elapsed={time.perf_counter()-t:.1f}s'))
        try:
            checks = np.array([start_values(grid,c)[1] for c in cases])
            residual = sampled_residual(k,grid,penalty,20261209,samples=512)
            assert np.isfinite(checks).all() and residual < 1e-10 and grid.opponent_contexts==1
            delta = None if previous is None else float(np.max(abs(checks-previous)))
            previous = checks
            shape = grid.base.values.shape
            attempts.append(dict(intervals=[n,n],seconds=time.perf_counter()-t,query_values=checks.tolist(),
                max_query_change=delta,sampled_residual=residual,solver_residual=grid.base.max_residual))
            grid.base.values.flush()
            report(f'{model} {n}x{n} residual={residual} change={delta}')
        finally:
            grid.base.values._mmap.close()
        if n==35:
            path.unlink()
    archive = out/'grid-70x70.npy.zst'
    info = archive_grid(path,archive)
    record = dict(model=model,environment='C',strength='high',policy='incoming',opponent_pr=30,
        opponent='Axelsen, last three landing zones',budget_quantiles=[50,50],total_budgets=[budget,budget],
        intervals=[70,70],threads=8,query_mode='bilinear',shape=shape,dtype='float64',
        state_layout='8 own incoming shots + 1 opponent plane, each 4096 histories',
        shot_order=list(MID_RALLY_ACTIONS),profile_sha256=file_sha(PROFILE),penalty_sha256=file_sha(HIGH),
        refinement_within_0_02=delta<=.02,archive=archive.name,attempts=attempts,**info)
    record['lambda']=0.05477573561641061
    (out/'grid.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf8')
    report(f'{model} grid verified')

if __name__=='__main__':
    for model in sys.argv[1:] or ['M0_v2','M3_v2']:
        solve(model)
