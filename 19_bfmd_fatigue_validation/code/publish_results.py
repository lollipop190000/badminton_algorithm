"""Race-safe checkpoint publication through an alternate Git index.
Run only in an Actions checkout named github_publish. No source worktree reset.
"""
import argparse,hashlib,json,os,subprocess,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BRANCH='research/19-bfmd-fatigue-validation'
RUN=ROOT/'19_bfmd_fatigue_validation/results/runs/20261203-bfmd-v1'
def git(*args,env=None,input=None):
 return subprocess.run(['git',*args],cwd=ROOT,env=env,input=input,capture_output=True,check=True).stdout.decode().strip()
def snapshot(paths,final=False):
 files={}
 for prefix in paths:
  p=ROOT/prefix
  if not p.exists():continue
  for f in ([p] if p.is_file() else p.rglob('*')):
   if not f.is_file() or f.suffix in ('.lock','.tmp','.pyc') or '__pycache__' in f.parts or 'matches' in f.parts:continue
   if not final and 'evaluation' in f.parts:
    parent=f.parent
    if not (parent/'DONE.json').exists():continue
   b=f.read_bytes()
   if f.suffix=='.jsonl' and not b.endswith(b'\n'):
    end=b.rfind(b'\n');b=b[:end+1] if end>=0 else b''
   if len(b)>50*1024*1024:raise ValueError('File over repository limit: '+str(f))
   name=f.relative_to(ROOT).as_posix()
   files[name]=git('hash-object','-w','--stdin',input=b)
 return files
def publish(paths,final=False):
 if Path(git('rev-parse','--show-toplevel')).name!='github_publish':raise ValueError('Incorrect Git root')
 files=snapshot(paths,final)
 if not files:return
 for attempt in range(12):
  try:
   git('fetch','origin',BRANCH)
   parent=git('rev-parse','FETCH_HEAD')
   with tempfile.TemporaryDirectory() as tmp:
    env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/'index'))
    git('read-tree',parent,env=env)
    for name,sha in files.items():git('update-index','--add','--cacheinfo','100644,'+sha+','+name,env=env)
    tree=git('write-tree',env=env)
   if tree==git('rev-parse',parent+'^{tree}'):return
   sha=git('commit-tree',tree,'-p',parent,input=('research(19): recovery result checkpoint\n').encode())
   git('push','origin',sha+':refs/heads/'+BRANCH)
   print('published checkpoint',sha,len(files),flush=True);return
  except subprocess.CalledProcessError as e:
   print('checkpoint retry',attempt,e.stderr.decode()[-300:],flush=True);time.sleep(min(10,attempt+1))
 raise RuntimeError('Could not publish checkpoint; workflow artifact remains required')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('paths',nargs='+');ap.add_argument('--final',action='store_true');a=ap.parse_args();publish(a.paths,a.final)
if __name__=='__main__':main()
