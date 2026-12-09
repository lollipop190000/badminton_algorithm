"""Run one fixed-strength M0/M3 response-policy family on its historical start cases."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np
import pandas as pd

from src.budget_policy_comparison import player_symmetric
from src.incoming_experiment import PAIRS, sha, solve_pair
from src.ledger import load_ledger
from src.stamina_environment import REPO, TOPIC, build_environments
from src.strength_rollout import MODELS, POLICIES, STRENGTHS, StrengthCohort


@lru_cache(maxsize=24)
def validation(run):
    return pd.read_csv(TOPIC / 'results/runs' / run / 'stamina_bellman_validation.csv')


def accepted(cohort, pair, parity):
    condition = 2 * PAIRS.index(pair) + parity
    for source in cohort.by_condition[condition].config['bellman_run']:
        rows = validation(source)
        subset = rows.loc[(rows.model_id == cohort.model) & (rows.p_A == pair[0]) & (rows.p_B == pair[1])
                          & (rows.parity == parity) & rows.passed]
        if subset.empty:
            continue
        if len(subset) != 1:
            raise ValueError(f'Ambiguous accepted baseline for {pair} {parity}')
        row = subset.iloc[0]
        if (row.get('environment','C') != 'C' or max(row.grid_residual,row.sampled_residual) > 1e-10
                or row.max_query_difference > .02 or abs(row.exact_cost_minus_grid) > .02):
            raise ValueError(f'Invalid accepted historical diagnostics in {source}')
        sizes = [tuple(int(x) for x in row[k].split('x')) for k in ('coarse_intervals','intervals')]
        return source, *sizes, row.get('query_mode','bilinear'), row.grid_file
    raise ValueError(f'Missing accepted M0/M3 validation for {cohort.model} {pair} {parity}')


def already_validated(local, pair):
    focal, other = pair
    name = f'{local.policy}_p{focal}_p{other}'
    marker = local.results / 'numerical' / (name + '.json')
    if not marker.exists():
        return False
    record = json.loads(marker.read_text(encoding='utf-8'))
    expected = {2*PAIRS.index(pair)+1, 2*PAIRS.index(pair[::-1])}
    if (record['policy'] != local.policy or record['focal_budget_quantile'] != focal
            or record['other_budget_quantile'] != other or {c['condition'] for c in record['cases']} != expected):
        raise ValueError(f'Incompatible completion marker {marker}')
    logged = local.results / 'logged' / (name + '.parquet')
    if not logged.is_file():
        raise FileNotFoundError(logged)
    for cid in expected:
        condition = f'condition_{cid:02d}'
        summary = local.results / 'rollout' / local.policy / (condition+'.json')
        metadata = json.loads(summary.read_text(encoding='utf-8'))
        for part in ('hits.parquet','rallies.parquet'):
            path = local.raw / local.policy / condition / part
            sizes = metadata['files'][part]
            if path.stat().st_size != sizes['bytes'] or sha(path) != sizes['sha256']:
                raise ValueError(f'Completed raw output failed checksum: {path}')
    return True


def run(args):
    if args.model == 'M0_v2' and args.strength == 'middle':
        raise ValueError('M0 middle is the previously published policy; use its checked archive')
    numba.set_num_threads(args.threads or min(8,numba.config.NUMBA_NUM_THREADS))
    args.scratch.mkdir(parents=True,exist_ok=True)
    system, strict, envs, _ = build_environments(REPO / '.runtime', args.model)
    kernel=envs['C']
    if not player_symmetric(system,strict) or any(not np.allclose(arr[0],arr[1],atol=1e-12,rtol=0.)
                                                 for arr in (kernel.joint,kernel.terminal_mass,kernel.log_odds)):
        raise ValueError('Cost and hazard exchange symmetry required')
    ledger=load_ledger(REPO,args.model,kernel.costs)
    cohort=StrengthCohort(REPO / '.runtime',ledger,args.model)
    frame=pd.read_parquet(args.results/'calibration'/args.model/'observed.parquet')
    with np.load(args.results/'calibration'/args.strength/'penalties.npz',allow_pickle=False) as data:
        penalty=data['context' if args.policy=='incoming' else 'zone']
    local=SimpleNamespace(scratch=args.scratch,policy=args.policy,raw=args.raw/args.model/args.strength,
                          results=args.results/args.model/args.strength)
    for pair in args.pairs:
        if already_validated(local,pair):
            continue
        first=accepted(cohort,pair,1)
        second=accepted(cohort,pair[::-1],0)
        if first[1:] != second[1:]:
            raise ValueError(f'Asymmetric numerical grid or query convention {first} {second}')
        levels={pair:first[:3]}
        if first[3]=='bilinear':
            solve_pair(local,kernel,frame,cohort,levels,pair,penalty)
        elif first[3]=='exact-boundary':
            from src.strength_boundary import solve_boundary_pair
            solve_boundary_pair(local,kernel,frame,cohort,levels,pair,penalty)
        else:
            raise ValueError(f'Unknown historical query mode {first[3]}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--strength',choices=STRENGTHS,required=True)
    parser.add_argument('--policy',choices=POLICIES,required=True)
    for key in ('results','raw','scratch'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--threads',type=int)
    parser.add_argument('--pairs',nargs='+',default=[f'{a},{b}' for a,b in PAIRS])
    args=parser.parse_args()
    args.pairs=[tuple(map(int,x.split(','))) for x in args.pairs]
    if len(set(args.pairs)) != len(args.pairs) or not set(args.pairs) <= set(PAIRS):
        raise ValueError('Invalid or duplicated budget pairs')
    run(args)


if __name__=='__main__':
    main()
