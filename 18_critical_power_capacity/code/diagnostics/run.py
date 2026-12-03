"""Execute resumable Research18-D diagnostics, preserving stage1/2 inputs."""
import argparse, subprocess, time, shutil
from common import *

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=TOP/'results/runs/20261203-diagnostics-codex')
    ap.add_argument('--phases',default='audit,predictors,identifiability,mc,supplement,clock,synthetic_metrics,report')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cfg={'seed':SEED,'baseline':'1893e81f101eb12f2eadf9eeecc8bba77e43d1ab','phases':a.phases,
         'protocol_sha256':digest(Path(__file__).with_name('DIAGNOSTIC_PROTOCOL.md'))}
    if not (a.out/'config.json').exists():dump(a.out/'config.json',cfg)
    if not (a.out/'DIAGNOSTIC_PROTOCOL.md').exists():shutil.copyfile(Path(__file__).with_name('DIAGNOSTIC_PROTOCOL.md'),a.out/'DIAGNOSTIC_PROTOCOL.md')
    source={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    inputs=[dict(path=p.name,sha256=digest(p)) for p in a.inputs.iterdir() if p.is_file()]
    ex=None;changed=False
    for phase in a.phases.split(','):
        deps={'audit':['audit.py','reference.py'],'predictors':['predictors.py'],
              'identifiability':['identifiability.py'],'mc':['montecarlo.py'],'supplement':['supplement.py'],
              'clock':['predictors.py'],'synthetic_metrics':['identifiability.py'],'report':['reporting.py']}[phase]
        phase_source={name:source[name] for name in ['common.py',*deps]}
        token=resume_token(phase,phase_source,inputs,a.out)
        done=a.out/(phase+'_DONE.json')
        if done.exists() and json.loads(done.read_text()).get('token')==token:
            print('RESUME: retained',phase,flush=True);continue
        print('START',phase,flush=True);t=time.time()
        changed=True
        if phase!='report' and ex is None: ex=context(a.inputs)
        if phase=='audit':
            import audit; audit.run(ex,a.out)
        elif phase=='predictors':
            import predictors;predictors.run(ex,a.out)
        elif phase=='identifiability':
            import identifiability;identifiability.run(ex,a.out)
        elif phase=='mc':
            import montecarlo;montecarlo.run(ex,a.out)
        elif phase=='supplement':
            import supplement;supplement.run(ex,a.out)
        elif phase=='clock':
            import predictors;predictors.clock_control(ex,a.out)
        elif phase=='synthetic_metrics':
            import identifiability;identifiability.synthetic_metrics(ex,a.out)
        elif phase=='report':
            import reporting;reporting.run(a.out)
        else:raise ValueError('Unknown phase '+phase)
        dump(done,dict(token=token,source=source,seconds=time.time()-t))
        print('DONE',phase,round(time.time()-t,1),flush=True)
    if not changed and (a.out/'EXECUTION.json').exists():return
    dump(a.out/'EXECUTION.json',dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256=source,inputs=inputs,environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        command='python 18_critical_power_capacity/code/diagnostics/run.py --inputs .inputs18',seed=SEED))

if __name__=='__main__':main()
