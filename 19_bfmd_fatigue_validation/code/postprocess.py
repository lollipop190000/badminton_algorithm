"""Dependency-aware continuation after each outer-fold freeze and evaluation."""
import concurrent.futures
import subprocess
import sys
import time
from pathlib import Path
from engine import DEFAULT_RUN

CODE=Path(__file__).resolve().parent


def command(script,*args):
    p=subprocess.run([sys.executable,str(CODE/script),*map(str,args)],check=False)
    if p.returncode:raise RuntimeError(f'{script} failed with exit {p.returncode}')


def fold_job(fold):
    command('validation.py','--stage','auxiliary','--fold',fold)
    command('diagnostics.py','--stage','controls','--fold',fold)
    command('ablation.py','--fold',fold)
    return fold


def main():
    run=DEFAULT_RUN;started=set();pending={};finished=set()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        while len(finished)<6:
            for fold in range(6):
                if fold not in started and (run/f'fold{fold}/DONE.json').exists():
                    pending[pool.submit(fold_job,fold)]=fold;started.add(fold)
            for future in list(pending):
                if future.done():
                    fold=future.result();finished.add(fold);del pending[future];print('postprocess fold completed',fold,flush=True)
            if len(finished)<6:time.sleep(5)
    for stage in ('aggregate','kinematic'):command('validation.py','--stage',stage)
    for stage in ('states','profile','synthetic'):command('diagnostics.py','--stage',stage)
    while len(list((run/'complete_case').glob('fold*/DONE.json')))<6:time.sleep(5)
    # Same aggregation routine; this cohort has its own six held-out matches.
    from validation import aggregate
    aggregate(run/'complete_case')
    print('postprocess completed',flush=True)


if __name__=='__main__':main()
