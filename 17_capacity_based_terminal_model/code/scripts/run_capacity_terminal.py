"""Repository or assembled-runtime entry point; checkpoint stages are idempotent."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve()
sys.path.insert(0,str(HERE.parents[1]))
from src.capacity_terminal import TOPIC,ROOT,write_json,digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',default='20261202-replace-v1')
    p.add_argument('--stage',choices=['demand','fit','grids','analysis','report','verify','unpack','request-audit','all'],default='all')
    a=p.parse_args();out=TOPIC/'results/runs'/a.run_id;out.mkdir(parents=True,exist_ok=True)
    if a.stage=='unpack':
        from src.capacity_terminal.artifacts import unpack
        unpack(out);return
    import platform,subprocess,importlib.metadata
    write_json(out/('environment_'+a.stage+'.json'),dict(command=[sys.executable,*sys.argv],python=platform.python_version(),platform=platform.platform(),
      packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','pyarrow','numba','matplotlib']},
      code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      source_hashes={str(p.relative_to(ROOT)):digest(p) for p in (TOPIC/'code').rglob('*.py') if '__pycache__' not in p.parts}))
    if a.stage in ['demand','all']:
        from src.capacity_terminal.demand import estimate
        if not (out/'stage0_audit.json').exists():estimate(out)
    if a.stage in ['fit','all']:
        from src.capacity_terminal.fitting import run
        if not (out/'fit_completed.json').exists():run(out)
    if a.stage in ['grids','all']:
        from src.capacity_terminal.numerics import run_grids
        run_grids(out)
        from src.capacity_terminal.refinement import run
        if not (out/'refinement_completed.json').exists():run(out)
        from src.capacity_terminal.refinement import mc_highest
        mc_highest(out)
    if a.stage in ['analysis','all']:
        from src.capacity_terminal.analysis import run
        if not (out/'analysis_completed.json').exists():run(out)
    if a.stage in ['request-audit','all']:
        from src.capacity_terminal.completion import run
        run(out)
    if a.stage in ['report','all']:
        from src.capacity_terminal.source_fields import run
        if not (out/'raw_field_audit_completed.json').exists():run(out)
        from src.capacity_terminal.supplement import run
        if not (out/'supplement_completed.json').exists():run(out)
        from src.capacity_terminal.supplement import coordinate_extension
        coordinate_extension(out)
        from src.capacity_terminal.artifacts import package
        package(out)
        from src.capacity_terminal.reporting import run
        run(out)
    if a.stage in ['verify','all']:
        from src.capacity_terminal.verification import run
        run(out)

if __name__=='__main__':main()
