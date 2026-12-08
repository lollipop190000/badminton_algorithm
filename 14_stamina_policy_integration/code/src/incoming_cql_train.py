"""Fit a 61-feature CQL policy on the original 53-feature replay plus one-hot received shot."""
import argparse
import copy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from src.budget_cql_contract import digest, mask_digest
from src.estimate_markov_q import ORDER_COLUMNS, MID_RALLY_ACTIONS
from src.stamina_cql import MODELS, STATE_DIM, _read_replay, _reference_root, _verify_outputs, encode_states


SHOTS = tuple(MID_RALLY_ACTIONS)
KEYS = list(ORDER_COLUMNS)
BASE_FIELDS = ('state_i','parity','remaining_A','remaining_B','spent_A','spent_B')
SEEDS = tuple(range(42,47))
ALPHA = .1
VERSION = 'stamina-cql-61-incoming-v1'
TOPIC = '14_stamina_policy_integration'


def append_shot(states, shots):
    states, shots = np.asarray(states), np.asarray(shots)
    if (states.shape != (len(shots),STATE_DIM) or shots.shape != (len(states),)
            or not np.issubdtype(shots.dtype,np.integer) or not np.isin(shots,range(-1,8)).all()):
        raise ValueError('Expected one incoming shot index per 53-feature state')
    extra=np.zeros((len(states),len(SHOTS)),dtype=states.dtype)
    known=np.flatnonzero(shots>=0)
    extra[known,shots[known]]=1
    return np.concatenate([states,extra],axis=1)


def replay_shots(raw, rows):
    events = raw.set_index(KEYS,verify_integrity=True)
    order = rows[KEYS]
    if (order.stroke_no<4).any():
        raise ValueError('Replay must start at stroke four or later')
    def take(offset):
        keys=order.assign(stroke_no=order.stroke_no+offset)
        return events.reindex(pd.MultiIndex.from_frame(keys)).reset_index(drop=True)
    prev, current, reply, nxt = [take(offset) for offset in (-1,0,1,2)]
    parity=np.where(rows.parity.to_numpy()==1,'A','B')
    opponent=np.where(parity=='A','B','A')
    encode=dict(zip(SHOTS,range(len(SHOTS))))
    previous = prev.shot_type_standardized.map(encode)
    live = ~rows.done.to_numpy(bool)
    if (not np.array_equal(current.hitter,parity) or not np.array_equal(prev.hitter,opponent)
            or not np.array_equal(previous.notna(),np.ones(len(rows),bool))
            or not np.array_equal(prev.shot_target_zone,rows.state_i.to_numpy()%16+1)
            or not np.array_equal(current.shot_type_standardized.map(encode),rows.action_id.to_numpy()//16)
            or not np.array_equal(rows.macro_hits.to_numpy()[live],np.full(live.sum(),2))
            or not np.array_equal(reply.hitter[live],opponent[live]) or not np.array_equal(nxt.hitter[live],parity[live])
            or not np.array_equal(reply.shot_target_zone[live],rows.next_state_i.to_numpy()[live]%16+1)):
        raise ValueError('The chronological opponent shot does not match the archived replay state')
    result=np.full(len(rows),-1,int)
    following=reply.loc[live,'shot_type_standardized'].map(encode)
    if following.isna().any():
        raise ValueError('A continuing replay transition has no valid opponent reply')
    result[live]=following.to_numpy(int)
    return previous.to_numpy(int),result


def records(repo, model):
    runs=repo/TOPIC/'results/runs'
    prefix=f'20261125-stamina-cql-{model[:2].lower()}'
    return runs/(prefix+'-training'),runs/(prefix+'-replay')


def prepare(repo, model, split, device):
    import torch
    if split not in ('train','validation'):
        raise ValueError('Only training and validation splits can build a training replay')
    _, replay=records(repo,model)
    pn=f'stamina_cql_rows_{split}.parquet'
    nn=f'stamina_cql_replay_{split}.npz'
    cn='stamina_cql_dataset_contract.json'
    _verify_outputs(replay,[pn,nn,cn])
    contract=json.loads((replay/cn).read_bytes())
    if contract['cost_model']!=model or tuple(contract['shots'])!=SHOTS:
        raise ValueError('The archived model or shot labels do not match')
    path=repo/'01_data_16zone/results/splits'/f'{split}.csv'
    legacy=repo/TOPIC/'results/runs/20261209-m0-incoming-v1/calibration/calibration.json'
    if digest(path)!=json.loads(legacy.read_bytes())['input_hashes'][split]:
        raise ValueError(f'Unexpected match split {path}')
    raw=pd.read_csv(path,usecols=[*KEYS,'hitter','shot_type_standardized','shot_target_zone','split'])
    if raw.match_id.nunique()!=dict(train=62,validation=14)[split] or not raw.split.eq(split).all():
        raise ValueError(f'Unexpected matches in {split}')
    frame=pd.read_parquet(replay/pn)
    prev,following=replay_shots(raw,frame)
    data=_read_replay(replay/nn,'cpu')
    live=~frame.done.to_numpy(bool)
    scalars=[contract[k] for k in ('budget_scale','spent_scale')]
    current=encode_states(*(frame[k] for k in BASE_FIELDS),*scalars)
    subsequent=np.zeros_like(current)
    subsequent[live]=encode_states(*(frame.loc[live,'next_'+k] for k in BASE_FIELDS),*scalars)
    np.testing.assert_array_equal(data['states'].numpy(),current)
    np.testing.assert_array_equal(data['next_states'].numpy(),subsequent)
    for k,f,dtype in [('actions','action_id',int),('done','done',bool),('weights','sample_weight',np.float32),
                      ('rewards','reward',np.float32),('histories','state_i',int),('next_histories','next_state_i',int)]:
        np.testing.assert_array_equal(data[k].numpy(),frame[f].to_numpy(dtype))
    data['states']=torch.from_numpy(append_shot(current,prev))
    data['next_states']=torch.from_numpy(append_shot(subsequent,following))
    audit=dict(split=split,matches=int(raw.match_id.nunique()),rows=len(frame),live_rows=int(live.sum()),
               current_shot_counts=np.bincount(prev,minlength=8).tolist(),
               next_shot_counts=np.bincount(following[live],minlength=8).tolist(),
               original_feature_and_replay_fields_exact=True,
               files={f.relative_to(repo).as_posix():digest(f) for f in (path,legacy,replay/pn,replay/nn,replay/cn)})
    return {k:v.to(device) for k,v in data.items()},contract,audit


def fit(seed,config,train,val,masks):
    import torch
    from src.cql_model import DiscreteCQLNetwork
    from src.train_budget_cql import epoch
    from src.train_cql import set_seed

    set_seed(seed)
    device=train['states'].device
    model=DiscreteCQLNetwork(STATE_DIM+len(SHOTS),128,config['hidden_layers']).to(device)
    target=copy.deepcopy(model).eval()
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    best,best_epoch,history=float('inf'),0,[]
    for i in range(1,config['max_epochs']+1):
        start=monotonic()
        tr=epoch(model,target,train,masks,config,ALPHA,optimizer)
        va=epoch(model,target,val,masks,config,ALPHA)
        history.append(dict(seed=seed,epoch=i,seconds=monotonic()-start,
            **{f'train_{k}':v for k,v in tr.items()},**{f'validation_{k}':v for k,v in va.items()}))
        if va['td_loss'] < best-1e-8:
            best,best_epoch=va['td_loss'],i
            weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if i==1 or i%5==0 or i-best_epoch>=config['early_stopping_patience']:
            print(seed,i,'validation TD',round(va['td_loss'],7),'best epoch',best_epoch,flush=True)
        if i-best_epoch>=config['early_stopping_patience']:
            break
    return weights,history,dict(seed=seed,alpha=ALPHA,best_epoch=best_epoch,validation_td_loss=best,epochs=len(history))


def train(repo,model,destination,device,seeds=SEEDS):
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    prior,_=records(repo,model)
    cfg,pol='stamina_cql_training_config.json','stamina_cql_policies.csv'
    _verify_outputs(prior,[cfg,pol])
    previous=pd.read_csv(prior/pol)
    if tuple(previous.seed)!=SEEDS or not previous.alpha.eq(ALPHA).all():
        raise ValueError('Archived CQL does not use the shared seeds and fixed alpha')
    config=json.loads((prior/cfg).read_bytes())
    training,contract,ta=prepare(repo,model,'train',device)
    validation,v_contract,va=prepare(repo,model,'validation',device)
    if contract!=v_contract:
        raise ValueError('Inconsistent training and validation budgets')
    maskfile=_reference_root(repo,model)/'common_mask.npy'
    _verify_outputs(maskfile.parent,[maskfile.name])
    mask=np.load(maskfile,allow_pickle=False)
    if mask_digest(mask)!=contract['mask_sha256']:
        raise ValueError('Shared action mask differs')
    masks=torch.as_tensor(mask,device=device)
    output=destination/model
    output.mkdir(parents=True,exist_ok=True)
    audit=dict(model=model,replay=[ta,va],device=device,torch=str(torch.__version__),cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name() if device=='cuda' else None,tf32=False,alpha=ALPHA,
               seed_list=SEEDS,config=config,config_sha256=digest(prior/cfg),mask_sha256=digest(maskfile))
    (output/'training_contract.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for seed in seeds:
        checkpoint=output/f'policy_seed{seed}.pt'
        historyfile=output/f'training_seed{seed}.csv'
        marker=output/f'training_seed{seed}.json'
        if marker.exists():
            done=json.loads(marker.read_bytes())
            if done['checkpoint_sha256']!=digest(checkpoint) or done['history_sha256']!=digest(historyfile):
                raise ValueError(f'Existing output is inconsistent for {model}/{seed}')
            continue
        if checkpoint.exists() or historyfile.exists():
            raise FileExistsError(f'Incomplete training output: {model}/{seed}')
        weights,history,score=fit(seed,config,training,validation,masks)
        torch.save(dict(**(contract|dict(contract_version=VERSION,state_dimension=61)),
            seed=seed,alpha=ALPHA,hidden_layers=config['hidden_layers'],model_state_dict=weights,
            validation_td_loss=score['validation_td_loss'],incoming_shot_order=SHOTS),checkpoint)
        pd.DataFrame(history).to_csv(historyfile,index=False,lineterminator='\n')
        marker.write_text(json.dumps(dict(**score,checkpoint_sha256=digest(checkpoint),
            history_sha256=digest(historyfile)),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    a=p.parse_args()
    train(a.repo.resolve(),a.model,a.results.resolve(),a.device,a.seeds)


if __name__=='__main__':
    main()
