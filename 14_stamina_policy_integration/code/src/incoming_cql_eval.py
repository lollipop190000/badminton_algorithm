"""Evaluate the 61-feature CQL on matched test receipts and environment C trials."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from src.budget_cql_contract import digest
from src.incoming_cql_train import BASE_FIELDS, SHOTS, SEEDS, VERSION, TOPIC, MODELS, append_shot
from src.incoming_rollout import SEED
from src.ledger import load_ledger
from src.rare_simulation import ARCHIVE, check_starts, checked, checkpoint_policy, outputs
from src.stamina_cql import _reference_root, encode_states
from src.stamina_environment import build_environments, rollout
from src.stamina_policy_compare import summarize
from src.strength_rollout import StrengthCohort


PRIOR_RUN = '20261209-cql-response-comparison-v1'
SMASH = SHOTS.index('smash')


class IncomingCQL:
    def __init__(self, path, masks, fingerprint, device):
        import torch
        from src.cql_model import DiscreteCQLNetwork
        from src.budget_cql_contract import mask_digest

        cfg=torch.load(path,map_location='cpu',weights_only=True)
        if (cfg['contract_version']!=VERSION or cfg['state_dimension']!=61
                or cfg['cost_fingerprint']!=fingerprint or cfg['mask_sha256']!=mask_digest(masks)
                or tuple(cfg['incoming_shot_order'])!=SHOTS):
            raise ValueError(f'Checkpoint does not match the 61-feature contract: {path}')
        self.device=device
        self.mask=np.asarray(masks,dtype=bool)
        self.budget_scale,self.spent_scale=cfg['budget_scale'],cfg['spent_scale']
        self.model=DiscreteCQLNetwork(61,128,cfg['hidden_layers']).to(device)
        self.model.load_state_dict(cfg['model_state_dict'])
        self.model.eval()

    def __call__(self,i,r,a,b,da,db,previous):
        import torch
        prev=np.asarray(previous)
        if not np.isin(prev,range(len(SHOTS))).all():
            raise ValueError('A policy decision requires a valid received shot')
        state=append_shot(encode_states(i,r,a,b,da,db,self.budget_scale,self.spent_scale),prev)
        mask=self.mask[np.asarray(i,dtype=int)]
        if not mask.any(axis=-1).all():
            raise ValueError('A CQL decision has no supported action')
        with torch.inference_mode():
            return self.model(torch.as_tensor(state,device=self.device)).masked_fill(
                ~torch.as_tensor(mask,device=self.device),-torch.inf).argmax(1).cpu().numpy()


class ShotTracker:
    """Pass the previous shot to the controller and retain per-trial response counts."""
    def __init__(self,parity,previous,policy):
        self.parity=parity
        self.previous=np.asarray(previous,dtype=np.int8).copy()
        self.active=np.arange(len(previous))
        self.policy=policy
        self.receptions=np.zeros(len(previous),np.uint16)
        self.counter_smashes=np.zeros(len(previous),np.uint16)

    def choose(self,i,r,a,b,da,db,_):
        if not np.asarray(r==self.parity).all() or len(i)!=len(self.active):
            raise ValueError('Expected alternating turns in original trial order')
        return self.policy(i,r,a,b,da,db,self.previous[self.active])

    def capture(self,ids,i,r,a,b,actions,da,db,out):
        np.testing.assert_array_equal(ids,self.active)
        shot=actions//16
        saw=(r==self.parity)&(self.previous[ids]==SMASH)
        self.receptions[ids]+=saw
        self.counter_smashes[ids]+=saw&(shot==SMASH)
        self.previous[ids]=shot
        self.active=ids[out['reason']<0]


def run_case(kernel,case,policy):
    e=case.entries
    trace=ShotTracker(case.parity,e.incoming.to_numpy(int),policy)
    result=rollout(kernel,trace.choose,e.state_i.to_numpy(int),case.parity,case.total_a,case.total_b,
                   e.opening_A.to_numpy(),e.opening_B.to_numpy(),SEED+1000*case.condition+1,trace=trace.capture)
    if len(trace.active):
        raise ValueError('Some trials did not reach a terminal state')
    outcome,metrics=summarize(result,'A' if case.parity else 'B')
    arrays=dict(first_action=result['first_action'].astype(np.uint8),payoff2=(2*outcome).astype(np.uint8),
                reason=result['reason'].astype(np.uint8),receptions=trace.receptions,counter_smashes=trace.counter_smashes)
    return arrays,metrics


def simulate(runtime,results,model,device):
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    repo=runtime.parent
    runs=repo/TOPIC/'results/runs'
    archive=runs/ARCHIVE
    hashes=outputs(archive)
    kernel=build_environments(runtime,model)[2]['C']
    cohort=StrengthCohort(runtime,load_ledger(runtime,model,kernel.costs),model)
    dest=results/model
    policies={}
    for s in SEEDS:
        path=dest/f'policy_seed{s}.pt'
        marker=json.loads((dest/f'training_seed{s}.json').read_bytes())
        if marker['checkpoint_sha256']!=digest(path):
            raise ValueError(f'Checkpoint digest differs for {model}/{s}')
        policies[s]=IncomingCQL(path,kernel.masks,kernel.costs.metadata['fingerprint'],device)
    arrays_out=dest/'matched_trials.npz'
    if arrays_out.exists() or (dest/'conditions.csv').exists():
        raise FileExistsError(f'Matched simulation already exists: {dest}')
    archive_count=0
    blocks,conditions={key:[] for key in ('first_action','payoff2','reason','receptions','counter_smashes')},[]
    for c in range(32):
        case=cohort.case(c)
        src=checked(archive,f'{model}/condition_{c:02}.npz',hashes)
        with np.load(src,allow_pickle=False) as old:
            check_starts(case,old)
            if c in (0,1,10,11,30,31):
                for s in (42,):
                    original,_=checkpoint_policy(runs,model,s,kernel,device)
                    sanity,_=run_case(kernel,case,lambda i,r,a,b,da,db,prev: original(i,r,a,b,da,db))
                    for a,b in [('first_action','__first_action'),('payoff2',''),('reason','__reason')]:
                        np.testing.assert_array_equal(sanity[a],old[f'C__cql53_seed{s}'+b])
                    archive_count+=len(case.entries)
            entry=case.entries.incoming.to_numpy(int)==SMASH
            for s,p in policies.items():
                data,metrics=run_case(kernel,case,p)
                for key in blocks:
                    blocks[key].append(data[key])
                conditions.append(dict(model=model,seed=s,condition=c,qa=case.qa,qb=case.qb,
                    first_receiving_smash=int(entry.sum()),first_counter_smash=int(np.sum(entry&(data['first_action']//16==SMASH))),
                    all_receiving_smash=int(data['receptions'].sum()),all_counter_smash=int(data['counter_smashes'].sum()),
                    archive_sha256=digest(src),path_seed=SEED+1000*c+1,**metrics))
        print(f'{model} condition {c:02} complete, five seeds',flush=True)
    matrices={k:np.stack(v).reshape(32,len(SEEDS),20000) for k,v in blocks.items()}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path=Path(tmp)/arrays_out.name
        np.savez_compressed(path,**matrices)
        with np.load(path,allow_pickle=False) as readback:
            for k,v in matrices.items():
                np.testing.assert_array_equal(readback[k],v)
        path.replace(arrays_out)
    pd.DataFrame(conditions).to_csv(dest/'conditions.csv',index=False,lineterminator='\n')
    (dest/'simulation_audit.json').write_text(json.dumps(dict(model=model,seeds=SEEDS,conditions=32,samples=20000,
        old_53_end_to_end_control_trials=archive_count,matched_trials_sha256=digest(arrays_out),
        trial_axes=['condition','seed 42–46','trial index 0–19999'],device=device,
        environment='C',original_outcomes='payoff2 divided by two'),indent=2)+'\n',encoding='utf-8')


def observed(repo,results,device):
    import torch
    torch.set_num_threads(1)
    source=repo/TOPIC/'results/runs'/PRIOR_RUN
    named='cql_observed_predictions.parquet'
    f=pd.read_parquet(checked(source,named,outputs(source)))
    answers=[]
    for model,d in f.groupby('model'):
        maskfile=_reference_root(repo,model)/'common_mask.npy'
        hashes=outputs(maskfile.parent)
        mask=np.load(checked(maskfile.parent,maskfile.name,hashes),allow_pickle=False)
        fingerprint=json.loads(checked(maskfile.parent,'dataset_contract.json',hashes).read_bytes())['cost_fingerprint']
        frame=d.copy()
        for seed in SEEDS:
            path=results/model/f'policy_seed{seed}.pt'
            marker=json.loads((path.parent/f'training_seed{seed}.json').read_bytes())
            if marker['checkpoint_sha256']!=digest(path):
                raise ValueError(f'Checkpoint digest differs for {model}/{seed}')
            policy=IncomingCQL(path,mask,fingerprint,device)
            frame[f'cql61_seed{seed}_action']=policy(*(frame[k].to_numpy() for k in BASE_FIELDS),frame.incoming.to_numpy())
        answers.append(frame)
    pd.concat(answers,ignore_index=True).to_parquet(results/'observed_predictions.parquet',compression='zstd',index=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['observed','simulation'])
    cli.add_argument('--repo',type=Path,required=True)
    cli.add_argument('--results',type=Path,required=True)
    cli.add_argument('--model',choices=MODELS)
    cli.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=cli.parse_args()
    if a.mode=='observed':
        observed(a.repo.resolve(),a.results.resolve(),a.device)
    else:
        if a.model is None:
            cli.error('--model is required for simulation')
        simulate(a.repo.resolve()/'.runtime',a.results.resolve(),a.model,a.device)
