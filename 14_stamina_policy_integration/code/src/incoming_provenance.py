"""Record numerical checks, source versions, and exact input/output bindings."""
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.incoming_experiment import BASE_RUNS
from src.ledger import source_files
from src.stamina_environment import FROZEN_DATASETS, REFIT, REPO, TOPIC
from src.incoming_rollout import ARCHIVE


def record(path, root):
    with path.open('rb') as f:
        checksum = hashlib.file_digest(f, 'sha256').hexdigest()
    return {'path':path.relative_to(root).as_posix(), 'sha256':checksum, 'bytes':path.stat().st_size}


def save_run(run, source_commit=None):
    runtime = REPO/'.runtime'
    runs = TOPIC/'results/runs'
    cost = runtime/'outputs/budget_cql/runs'/FROZEN_DATASETS['M0_v2']
    sources = sorted((TOPIC/'code/src').glob('incoming_*.py'))
    inputs = {*source_files(REPO,'M0_v2').values(), REFIT/'RUN.json', REFIT/'config.json',
              REFIT/'coefficients.csv', runtime/'outputs/fatigue_terminal/baseline_train.npz',
              cost/'costs.npz',cost/'common_mask.npy',cost/'dataset_contract.json',
              runs/ARCHIVE/'RUN.json',runs/ARCHIVE/'config.json',
              runs/'20261125-stamina-domain-figures-codex'/'stamina_bellman_matched_summary.csv'}
    for rid in BASE_RUNS:
        for name in ['stamina_bellman_grid_artifacts.json','stamina_bellman_validation.csv','RUN.json']:
            inputs.add(runs/rid/name)
    calibration = json.loads((run/'calibration/calibration.json').read_bytes())
    config = {'model':'M0_v2', 'environment':'C', 'cohort':'domain', 'focal':'fourth hitter',
              'penalty_strength':calibration['strength'], 'training_matches':62, 'validation_matches':14,
              'test_matches':15, 'budgets':[25,50,75,90], 'trials_per_condition':20000,
              'policies':['baseline','zone','incoming'], 'independent_residual_tolerance':1e-10,
              'max_selected_query_change':0.02,'max_mc_objective_difference':0.02,
              'paired_match_bootstrap_replicates':2000,'match_bootstrap_seed':20261209}
    config_path=run/'config.json'
    config_path.write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    checks=[json.loads(p.read_bytes()) for p in sorted((run/'numerical').glob('*.json'))]
    if len(checks)!=32 or sum(len(check['cases']) for check in checks)!=64:
        raise ValueError('Incomplete numerical verification across models and starting parities')
    numerical = []
    for check in checks:
        last=check['attempts'][-1]
        for case in check['cases']:
            numerical.append({'policy':check['policy'],'focal_quantile':check['focal_budget_quantile'],
                              'opponent_quantile':check['other_budget_quantile'],
                              **{k:last[k] for k in ('grid_bytes','sha256','sampled_residual','max_query_change')},**case})
    pd.DataFrame(numerical).to_csv(run/'numerical_validation.csv',index=False)
    if source_commit is None:
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    raw = pd.read_csv(run/'rollout_summary.csv')
    if set(raw.policy)!=set(config['policies']) or not raw.rallies.eq(640000).all():
        raise ValueError('Incomplete rollout')
    metrics=dict(raw_trials=int(raw.rallies.sum()),simulated_strokes=int(raw.strokes.sum()),
                 policy_metrics=raw.to_dict('records'),grids_verified=32,conditions_verified=64,
                 max_sampled_residual=max(r['sampled_residual'] for r in numerical),
                 max_coarse_fine_difference=max(r['max_query_change'] for r in numerical),
                 max_abs_mc_objective_error=max(abs(r['error']) for r in numerical))
    outputs=[record(p,run) for p in sorted(run.rglob('*')) if p.is_file() and p.name!='RUN.json'
             and 'logged' not in p.relative_to(run).parts]
    obj=dict(schema_version=1,run_id=run.name,status='completed',code_commit=source_commit,
             command='python run.py exec -m src.incoming_study --run-id NEW_RUN_ID --work-dir ABSOLUTE_WORK_DIR',
             seed=20261125,environment=dict(platform=platform.platform(),python=platform.python_version(),
             **{name:version(name) for name in ('numpy','pandas','numba','pyarrow','scipy')}),
             split='62 training / 14 validation / 15 test matches. Monte Carlo starts use archived training openings.',
             config=record(config_path,run),inputs=[record(p,REPO) for p in sorted(inputs)],
             executed_policy_sources=[record(p,REPO) for p in sources],outputs=outputs,metrics=metrics,
             limitations=['Simulation reward includes unilateral exhaustion; observed shot agreement is descriptive.',
                          'CQL uses its previously published information set. No M3 inference.',
                          'MC intervals condition on fitted kernels and starting population.'])
    (run/'RUN.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

