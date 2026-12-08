"""Incoming-shot Bellman policy with exact evaluation of an exhausted successor's final hit."""
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.incoming_bellman import IncomingPolicy, sampled_residual, solve_grid
from src.incoming_experiment import PAIRS, pairs_for_grid, publish_shard, save, sha
from src.incoming_observed import evaluate_logged
from src.strength_rollout import run_strength_case


class BoundaryIncomingPolicy(IncomingPolicy):
    """Use the same positive-successor boundary condition as the archived M3 policy."""

    def __init__(self, kernel, grid, penalty, focal_parity=1):
        super().__init__(kernel,grid,penalty,focal_parity)
        self.min_a=kernel.costs.cost_a.min(axis=(-2,-1))
        self.min_b=kernel.costs.cost_b.min(axis=(-2,-1))

    def _last_hit(self,h,r,a,b,prev):
        k,g=self.kernel,self.grid
        ca,cb=k.costs.cost_a[r,h],k.costs.cost_b[r,h]
        ea,eb=a[:,None,None]<=ca,b[:,None,None]<=cb
        payoff=np.where(ea & eb,.5,~ea)
        da,db=g.base.budget_a-a,g.base.budget_b-b
        own,other=np.where(r==1,da,db),np.where(r==1,db,da)
        odds=k.log_odds[r,h]-own[:,None]*k.self_slope+other[:,None]*k.opp_slope
        mass=k.terminal_mass[r,h]
        natural=mass*expit(np.where((r==1)[:,None],odds,-odds))
        values=natural[:,:,None]+(1.-mass[:,:,None])*payoff
        zones=ca.shape[-1]
        pen=self.penalty[h%zones,prev if g.contexts>1 else 0]
        controlled=(values-pen[:,:,None]).reshape(len(h),-1)
        return np.where(r==1,np.where(k.masks[h],controlled,-np.inf).max(axis=-1),
                        (k.joint[r,h]*values.reshape(len(h),-1)).sum(axis=-1))

    def _scores(self,h,r,a,b,prev):
        k,g=self.kernel,self.grid
        scores=super()._scores(h,r,a,b,prev)
        ca,cb=k.costs.cost_a[r,h],k.costs.cost_b[r,h]
        aa,bb=a[:,None,None]-ca,b[:,None,None]-cb
        zones=ca.shape[-1]
        dest=(h%(zones**2))[:,None,None]*zones+np.arange(zones)
        next_turn=(1-r)[:,None,None]
        last=((aa>0.) & (bb>0.) & ((aa<=self.min_a[next_turn,dest]) | (bb<=self.min_b[next_turn,dest])))
        trials,shots,targets=np.where(last)
        for start in range(0,len(trials),512):
            s=slice(start,start+512)
            j,shot,z=trials[s],shots[s],targets[s]
            nh,nr=dest[j,0,z],next_turn[j,0,0]
            na,nb=aa[j,shot,z],bb[j,shot,z]
            exact=self._last_hit(nh,nr,na,nb,shot)
            raw=g.query(nh,nr==1,shot,na,nb)
            scores[j,shot*zones+z]+=(1.-k.terminal_mass[r[j],h[j],shot])*(exact-raw)
        return scores

    def choose(self,history,parity,remaining_a,remaining_b,previous_shot):
        h,r,a,b,p=np.broadcast_arrays(history,parity,remaining_a,remaining_b,previous_shot)
        if (not np.issubdtype(h.dtype,np.integer) or not np.issubdtype(p.dtype,np.integer)
                or (r!=self.focal_parity).any()):
            raise ValueError('Invalid focal history, turn or incoming shot')
        keys=np.column_stack([v.ravel() for v in (h,a,b,p)])
        unique,inv=np.unique(keys,axis=0,return_inverse=True)
        h1,a1,b1,p1=unique.T
        actions=super().choose(h1.astype(int),self.focal_parity,a1,b1,p1.astype(int))
        return actions[inv].reshape(h.shape)

    def entry_objective(self,h,own,opp,prev):
        keys=np.column_stack((h,own,opp,prev))
        unique,inv=np.unique(keys,axis=0,return_inverse=True)
        vals=np.empty(len(unique))
        for start in range(0,len(unique),128):
            s=slice(start,start+128)
            hh,aa,bb,pp=unique[s].T
            hi=hh.astype(int)
            scores=self._scores(hi,np.ones_like(hi),aa,bb,pp.astype(int))
            vals[s]=np.where(self.kernel.masks[hi],scores,-np.inf).max(axis=1)
        return vals[inv]


def entry_checks(policy,case):
    e=case.entries
    a=case.total_a-e.opening_A.to_numpy()
    b=case.total_b-e.opening_B.to_numpy()
    own,other=(a,b) if case.parity else (b,a)
    h=e.state_i.to_numpy(int)
    values=policy.entry_objective(h,own,other,e.incoming.to_numpy(int))
    selected=[values.mean()]
    histories,n=np.unique(h,return_counts=True)
    for history in histories[np.argsort(-n,kind='stable')[:3]]:
        idx=np.flatnonzero(h==history)
        d=(own[idx]-np.median(own[idx]))**2+(other[idx]-np.median(other[idx]))**2
        selected.append(values[idx[np.argmin(d)]])
    return values,selected


def solve_boundary_pair(args,kernel,frame,cohort,levels,pair,penalty):
    fp,op=pair
    cases=pairs_for_grid(cohort,fp,op)
    ta,tb=cases[0].total_a,cases[0].total_b
    marker=args.results/'numerical'/f'{args.policy}_p{fp}_p{op}.json'
    if marker.exists():
        raise FileExistsError(marker)
    _,coarse,fine=levels[pair]
    old=None
    attempts=[]
    for level in (coarse,fine,tuple(2*n for n in fine)):
        with tempfile.TemporaryDirectory(dir=args.scratch,prefix=f'boundary-{args.policy}-{fp}-{op}-') as directory:
            tmp=Path(directory)
            path=tmp/'value.npy'
            start=time.perf_counter()
            grid=solve_grid(kernel,ta,tb,penalty,level,path)
            try:
                seconds=time.perf_counter()-start
                policies=[BoundaryIncomingPolicy(kernel,grid,penalty,c.parity) for c in cases]
                entries,checks=zip(*(entry_checks(pol,c) for pol,c in zip(policies,cases)))
                checks=np.asarray(checks)
                change=None if old is None else float(np.max(np.abs(checks-old)))
                old=checks
                residual=sampled_residual(kernel,grid,penalty,20261209)
                record=dict(intervals=level,seconds=seconds,grid_bytes=path.stat().st_size,
                            sampled_residual=residual,solver_residual=grid.base.max_residual,
                            max_query_change=change,query_values=checks.tolist())
                attempts.append(record)
                if (not np.isfinite(checks).all() or not np.isfinite(residual)
                        or max(residual,grid.base.max_residual)>1e-10):
                    raise ArithmeticError(f'Nonfinite values or residual violation {record}')
                if change is None or change>.02:
                    continue
                cases_report=[]
                for policy,case,expected in zip(policies,cases,entries):
                    run_strength_case(kernel,case,args.policy,policy.choose,tmp/'raw',tmp/'results',
                                      penalty=np.swapaxes(penalty,0,1))
                    d=tmp/'raw'/args.policy/f'condition_{case.condition:02d}'/'rallies.parquet'
                    rallies=pd.read_parquet(d).sort_values('trial')
                    if not np.array_equal(rallies.trial.to_numpy(),np.arange(len(expected))):
                        raise ValueError('Missing or duplicated paired trial')
                    observed=rallies.payoff_minus_penalty.to_numpy()
                    diff=observed-expected
                    cases_report.append(dict(condition=case.condition,samples=len(diff),grid=float(expected.mean()),
                                             mc=float(observed.mean()),error=float(diff.mean()),
                                             mc_se=float(diff.std(ddof=1)/np.sqrt(len(diff)))))
                if any(not np.isfinite(c['error']) or abs(c['error'])>.02 for c in cases_report):
                    record['rejected_mc_cases']=cases_report
                    continue
                pol=policies[0]
                def choose(h,a,b,p):
                    return pol.choose(h,np.ones_like(h),a,b,p)
                evaluate_logged(frame,fp,op,ta,tb,choose,args.policy,tmp/'results')
                record['sha256']=sha(path)
                for stage,dest in ((tmp/'raw',args.raw),(tmp/'results',args.results)):
                    for item in sorted(stage.rglob('*')):
                        if item.is_file():
                            publish_shard(item,dest/item.relative_to(stage))
                save(marker,dict(policy=args.policy,query_mode='exact-boundary',focal_budget_quantile=fp,
                                 other_budget_quantile=op,attempts=attempts,cases=cases_report))
                print('Passed',marker.name,seconds,flush=True)
                return
            finally:
                grid.base.values._mmap.close()
    raise ArithmeticError(f'All exact-boundary resolutions failed for {pair}: {attempts}')
