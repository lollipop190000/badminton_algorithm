"""Compare the complete M3 zero-penalty p25/p25 grid and exact-boundary policies to the archive."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numba
import numpy as np

from src.incoming_bellman import sampled_residual, solve_grid
from src.ledger import load_ledger
from src.stamina_bellman import StaminaBellmanPolicy
from src.stamina_bellman_validate import load_validated_grid, policy_for_grid
from src.stamina_environment import REPO, build_environments
from src.strength_boundary import BoundaryIncomingPolicy
from src.strength_experiment import accepted
from src.strength_rollout import StrengthCohort


def audit(scratch,threads):
    numba.set_num_threads(threads)
    kernel=build_environments(REPO/'.runtime','M3_v2')[2]['C']
    cohort=StrengthCohort(REPO/'.runtime',load_ledger(REPO,'M3_v2',kernel.costs),'M3_v2')
    run,_,fine,mode,path=accepted(cohort,(25,25),1)
    if mode!='exact-boundary':
        raise AssertionError('Expected M3 boundary-validated pilot')
    a=load_validated_grid(run,'M3_v2',25,25,1)
    b=load_validated_grid(run,'M3_v2',25,25,0)
    ta,tb=a.budget_a,a.budget_b
    seed=20261209
    rng=np.random.default_rng(seed)
    penalty=np.zeros((16,8,8))
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        target=Path(temp)/'expanded.npy'
        start=time.perf_counter()
        result=solve_grid(kernel,ta,tb,penalty,fine,target)
        seconds=time.perf_counter()-start
        try:
            reference=a.values
            maximum=0.
            for i in range(reference.shape[0]):
                for plane in range(9):
                    start_hist=0 if plane==8 else 4096
                    original=reference[i,:,start_hist:start_hist+4096,0]
                    expanded=result.base.values[i,:,plane*4096:(plane+1)*4096,0]
                    delta=float(np.max(np.abs(expanded-original)))
                    if not np.isfinite(delta):
                        raise ValueError('Nonfinite grid difference')
                    maximum=max(maximum,delta)
            comparisons=[]
            for parity,archived in ((1,a),(0,b)):
                case=cohort.case(parity)
                selected=case.entries.sample(2048,random_state=seed+parity)
                n=2048
                h=np.r_[selected.state_i.to_numpy(int),rng.integers(4096,size=n)]
                prev=np.r_[selected.incoming.to_numpy(int),rng.integers(8,size=n)]
                # Exercise observed starts and budgets nearer exhaustion.
                ra=np.r_[ta-selected.opening_A.to_numpy(),.01+rng.random(n)*min(170.,ta-.01)]
                rb=np.r_[tb-selected.opening_B.to_numpy(),.01+rng.random(n)*min(170.,tb-.01)]
                r=np.full(len(h),parity)
                new=BoundaryIncomingPolicy(kernel,result,penalty,parity)
                old=policy_for_grid(kernel,archived)
                old_action=old(h,r,ra,rb,None)
                new_action=new.choose(h,r,ra,rb,prev)
                own,other=(ra,rb) if parity else (rb,ra)
                value=new.entry_objective(h,own,other,prev)
                old_value=[]
                action_difference=0.
                correction_difference=0.
                supported_count=0
                corrected_count=0
                for j in range(0,len(h),128):
                    sl=slice(j,j+128)
                    scores=old.action_values(h[sl],r[sl],ra[sl],rb[sl])
                    mask=kernel.masks[h[sl]]
                    old_value.extend(np.where(mask,scores,-np.inf).max(axis=-1))
                    new_scores=new._scores(h[sl],np.ones_like(r[sl]),own[sl],other[sl],prev[sl])
                    plain=StaminaBellmanPolicy.action_values(old,h[sl],r[sl],ra[sl],rb[sl])
                    changed=mask & (np.abs(plain-scores)>1e-12)
                    delta=np.abs(new_scores-scores)
                    supported_count+=int(mask.sum())
                    corrected_count+=int(changed.sum())
                    action_difference=max(action_difference,float(delta[mask].max()))
                    if changed.any():
                        correction_difference=max(correction_difference,float(delta[changed].max()))
                comparisons.append(dict(parity=parity,observed_queries=len(selected),near_boundary_queries=n,
                                        changed_actions=int(np.sum(old_action!=new_action)),
                                        supported_action_scores=supported_count,
                                        boundary_modified_supported_scores=corrected_count,
                                        max_supported_action_score_difference=action_difference,
                                        max_boundary_modified_score_difference=correction_difference,
                                        max_supported_value_difference=float(np.max(np.abs(value-old_value)))))
            residual=sampled_residual(kernel,result,penalty,seed,samples=512)
            if (maximum>1e-10 or not np.isfinite(residual) or residual>1e-10
                    or any(c['changed_actions'] or not c['max_supported_value_difference']<=1e-10
                           or c['boundary_modified_supported_scores']==0
                           or not c['max_supported_action_score_difference']<=1e-10 for c in comparisons)):
                raise AssertionError((maximum,residual,comparisons))
            with (REPO/path).open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
            return dict(model='M3_v2',environment='C',focal_budget_quantile=25,other_budget_quantile=25,
                        penalty_strength=0.,query_mode=mode,threads=threads,seed=seed,
                        reference_run=run,reference_sha256=digest,grid_bytes=target.stat().st_size,
                        compared_grid_values=int(result.base.values.size),max_absolute_grid_difference=maximum,
                        max_independent_residual=residual,policy_comparisons=comparisons,solver_seconds=seconds)
        finally:
            result.base.values._mmap.close()
            a.values._mmap.close()
            b.grid.values._mmap.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--threads',type=int,default=min(4,numba.config.NUMBA_NUM_THREADS))
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.scratch.mkdir(parents=True,exist_ok=True)
    data=audit(args.scratch,args.threads)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(data),flush=True)


if __name__=='__main__':
    main()
