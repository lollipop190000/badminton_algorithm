"""Reproduce the M0 response correction from the frozen inputs and baseline grids."""
import argparse
import re
import subprocess
import sys
from pathlib import Path

from src.incoming_logged_summary import analyze
from src.incoming_discovery_audit import audit as audit_discovery
from src.incoming_provenance import save_run
from src.incoming_observed import prepare_observed
from src.incoming_results import export_decisions, figure
from src.incoming_rollout import ARCHIVE, run_baseline
from src.incoming_rollout_summary import audit_baseline, summarize_all
from src.ledger import load_ledger
from src.stamina_environment import REPO, TOPIC, build_environments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--work-dir', type=Path, required=True, help='directory for generated grids and raw Parquet')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,88}', args.run_id):
        raise ValueError('Invalid run ID')
    results = TOPIC/'results/runs'/args.run_id
    work = args.work_dir.resolve()/args.run_id
    if work.exists() or results.exists():
        raise FileExistsError('Use a new run ID for both results and work files')
    runtime = REPO/'.runtime'
    raw, scratch, observed = work/'rollouts', work/'grids', results/'calibration'
    work.mkdir(parents=True)
    results.mkdir(parents=True)
    scratch.mkdir()
    model = 'M0_v2'
    kernel = build_environments(runtime, model)[2]['C']
    ledger = load_ledger(runtime, model, kernel.costs)
    prepare_observed(REPO,runtime,observed,kernel,ledger)
    audit_discovery(REPO,observed,observed)
    subprocess.run([sys.executable,'-m','src.incoming_equivalence','--runtime',str(runtime),
                    '--scratch',str(scratch),'--output',str(results/'lambda_zero_audit.json')],check=True)
    run_baseline(runtime,raw,results,range(32))
    audit_baseline(raw,results,TOPIC/'results/runs'/ARCHIVE).to_csv(
        results/'rollout_baseline_reproduction.csv',index=False)
    for policy in ('baseline','zone','incoming'):
        subprocess.run([sys.executable,'-m','src.incoming_experiment','--policy',policy,'--raw',str(raw),
                        '--results',str(results),'--observed',str(observed),'--scratch',str(scratch)],check=True)
    analyze(results)
    for name, table in summarize_all(raw,results).items():
        table.to_csv(results/(name+'.csv'),index=False)
    export_decisions(results)
    figure(results)
    save_run(results)
    print(f'Completed M0 scientific outputs: {results}\nRaw trials: {raw}')


if __name__ == '__main__':
    main()

