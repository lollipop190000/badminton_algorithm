"""Stage entrypoint; all results go to an explicit unique topic16 run."""
from pathlib import Path
import sys,argparse,json,subprocess,platform,time,hashlib,importlib.metadata

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'PUBLICATION_MANIFEST.json').is_file())
TOPIC=ROOT/'16_recoverable_movement_capacity'
sys.path.insert(0,str(TOPIC/'code/src'))
from data_audit import audit,donors,write_json


def main():
    a=argparse.ArgumentParser();a.add_argument('--run-id',required=True);a.add_argument('--stage',required=True,choices=['audit','fit','policy','full-history','diagnostics','upstream','external','figures','report','verify']);a.add_argument('--cache',type=Path);a.add_argument('--resume',action='store_true');args=a.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ['.','..']:a.error('Use a single unique run directory name')
    p=json.loads((TOPIC/'code/configs/protocol.json').read_text());out=TOPIC/'results/runs'/args.run_id
    start=time.time()
    if args.stage=='audit':
        f=audit(out);donors(f,out)
    else:
        if not (out/'stroke_loads.parquet').is_file():a.error('Run audit first')
        import pandas as pd,numpy as np
        f=pd.read_parquet(out/'stroke_loads.parquet');d=np.load(out/'donor_kernel.npz')
        if args.stage=='fit':
            if (out/'C_selection_frozen.json').exists():raise FileExistsError('Fitting already frozen; choose a new run ID')
            from fitting import fitting
            fitting(f,list(d['shots']),d['loads'],p,out)
        elif args.stage=='policy':
            from policy import run_policies
            run_policies(f,d['loads'],p,json.loads((out/'training_scales.json').read_text()),out,resume=args.resume)
        elif args.stage=='full-history':
            from full_history import run
            run(out)
        elif args.stage=='diagnostics':
            from diagnostics import postprocess
            postprocess(out,p)
        elif args.stage=='upstream':
            from upstream_audit import run
            if args.cache is None:a.error('--cache is required for original raw CSV downloads')
            run(out,args.cache)
        elif args.stage=='external':
            from external_validation import evaluate
            if args.cache is None:a.error('--cache points to original raw CSV cache')
            # Frozen source preprocessing; no original source files are edited.
            sys.path.insert(0,str(ROOT/'01_data_16zone/code'))
            from src.merge_datasets import canonicalize_dataset
            parts=[canonicalize_dataset(name,args.cache/name)[0] for name in ['ShuttleSet','ShuttleSet22']]
            q=pd.concat(parts,ignore_index=True)
            q=q[~q.video.isin(f.video)]
            tmp=args.cache/'external_canonical.parquet';q.to_parquet(tmp,index=False);evaluate(out,tmp)
        elif args.stage=='figures':
            from figures import make_figures
            make_figures(out)
        elif args.stage=='report':
            from report import report
            report(out,p)
        elif args.stage=='verify':
            from verify_results import verify
            verify(out)
    history_path=out/'execution_history.json'
    history=json.loads(history_path.read_text()) if history_path.exists() else []
    history.append(dict(stage=args.stage,seconds=time.time()-start,code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),result='completed'))
    write_json(history_path,history)
    print('Completed',args.stage,out)


if __name__=='__main__':main()
