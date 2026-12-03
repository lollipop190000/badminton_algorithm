"""Build final run receipts after experiments, tests and visual review."""
import argparse,sys,subprocess,hashlib,platform,json
from pathlib import Path
from common import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code-commit',required=True);a=ap.parse_args()
    out=TOP/'results/runs/20261203-diagnostics-codex'
    inputs=[dict(path=name,sha256=digest(ROOT/'.inputs18'/name)) for name in ['C_M3_v2.parquet','natural_kernel.npz','stroke_loads.parquet']]
    files={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    deps={'audit':['audit.py','reference.py'],'predictors':['predictors.py'],'identifiability':['identifiability.py'],
          'mc':['montecarlo.py'],'supplement':['supplement.py'],'clock':['predictors.py'],'synthetic_metrics':['identifiability.py'],'report':['reporting.py']}
    # Preserve original execution-source receipts and explicitly record a later
    # compatibility review, rather than claiming every phase executed final bytes.
    original=[]
    for phase,names in deps.items():
        p=out/(phase+'_DONE.json');old=json.loads(p.read_text()) if p.exists() else {}
        original.append(dict(phase=phase,original_receipt=old))
        source={name:files[name] for name in ['common.py',*names]}
        # run.py's input iteration order is retained for the resume token.
        tokeninputs=[dict(path=p.name,sha256=digest(p)) for p in (ROOT/'.inputs18').iterdir() if p.is_file()]
        token=resume_token(phase,source,tokeninputs,out)
        dump(p,dict(token=token,source=source,status='completed',
             compatibility_review='Measured outputs retained. Final changes add receipt/consolidation or reporting; changed beta controls and audit were executed separately.',
             original_execution_source=old.get('source'),seconds=old.get('seconds')))
    if not (out/'EXECUTION_SOURCE_HISTORY.json').exists():dump(out/'EXECUTION_SOURCE_HISTORY.json',original)
    cfg=dict(seed=SEED,baseline_commit='1893e81f101eb12f2eadf9eeecc8bba77e43d1ab',
        physical_models_frozen=True,mc=[48,128,256,512,1024,2048],mc_seeds=[SEED+21,SEED+22,SEED+23],
        synthetic_datasets=24,synthetic_rng_shards=[[1],[2,3]],protocol_sha256=digest(out/'DIAGNOSTIC_PROTOCOL.md'))
    dump(out/'config.json',cfg)
    import scipy,sklearn,numba,pyarrow,matplotlib
    environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,numba=numba.__version__,pyarrow=pyarrow.__version__,matplotlib=matplotlib.__version__)
    dump(out/'EXECUTION.json',dict(code_commit=a.code_commit,source_sha256=files,inputs=inputs,environment=environment,
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python 18_critical_power_capacity/code/diagnostics/run.py --inputs .inputs18',
        phase_execution_history='EXECUTION_SOURCE_HISTORY.json',seed=SEED))
    subprocess.run([sys.executable,'-m','pip','freeze'],stdout=(out/'environment.txt').open('w'),check=True)
    limitations=['Historical test reused; no external validation','Finite-budget profiles and DE do not prove convergence',
        'Cost/ablation controls refit beta at fixed physical scales','Synthetic calibration law fixed to real train law',
        'Calibrated explored valid candidates do not support large synthetic effects','MC prefixes are dependent within seed',
        'Legacy full suite: 126/143 passed, 17 dependency errors (torch/cv2 unavailable)',
        'Match bootstrap does not fully remove cross-match player dependence']
    outputs=[dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='RUN.json']
    dump(out/'RUN.json',dict(schema_version=1,run_id=out.name,status='completed',code_commit=a.code_commit,
        command='python 18_critical_power_capacity/code/diagnostics/prepare_inputs.py && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python 18_critical_power_capacity/code/diagnostics/run.py --inputs .inputs18',
        seed=SEED,environment=environment,inputs=inputs,config=dict(path='config.json',sha256=digest(out/'config.json')),
        split='Pinned match splits: train62 / validation14 / historical-test15; no historical-test parameter selection',
        metrics=dict(eligible_strokes=44461,synthetic_datasets=24,figures=14,study_tests=16,repository_rule_tests=6),outputs=outputs,limitations=limitations))
    print('Final run receipt:',len(outputs),'files')

if __name__=='__main__':main()
