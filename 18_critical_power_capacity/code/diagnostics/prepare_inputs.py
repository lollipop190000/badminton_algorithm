"""Materialize three pinned public upstream files, then verify all SHA256s."""
import argparse,subprocess,shutil
from pathlib import Path
from common import ROOT
from stage1 import verify

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'.inputs18');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    sources={
        'C_M3_v2.parquet':('fc71bc99aaf52489ee43b2271128c23f0734fcb1','11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon/C_M3_v2.parquet'),
        'natural_kernel.npz':('fc71bc99aaf52489ee43b2271128c23f0734fcb1','15_fatigue_natural_transition/results/runs/20261201-natural-v3/natural_kernel.npz'),
        'stroke_loads.parquet':('b92d041a0809e6608c83b6a4ba76036d32759604','16_recoverable_movement_capacity/results/runs/20261202-capacity-v2/stroke_loads.parquet')}
    for name,(ref,path) in sources.items():
        dest=a.out/name
        if not dest.exists():
            available=subprocess.run(['git','cat-file','-e',ref],cwd=ROOT,capture_output=True)
            if available.returncode:subprocess.run(['git','fetch','origin',ref],cwd=ROOT,check=True)
            with dest.open('wb') as stream:subprocess.run(['git','show',ref+':'+path],cwd=ROOT,stdout=stream,check=True)
        print(name,verify(dest))
if __name__=='__main__':main()
