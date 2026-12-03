"""Independent refitting using only completely observed 4+ stroke rallies.

Six leave-one-match-out outer folds; two inner match folds. The sample is
tiny and intervals wide. It is not combined with imputation-based OOF scores.
"""
import argparse
import json
from pathlib import Path
from fit import *


def run_fold(run,fold):
    folder=run/'complete_case'/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'DONE.json').exists():return
    full,fc,off=load(run);mask=full.complete_rally.to_numpy()&(full.n_hits.to_numpy()>=4)
    ix=np.flatnonzero(mask);d=full.iloc[ix].reset_index(drop=True);chunks=[fc[off[i]:off[i+1]] for i in ix];new_off=np.r_[0,np.cumsum([len(x) for x in chunks])].astype(np.int64);frames=np.concatenate(chunks)
    names=sorted(d.match.unique());test=d.match.eq(names[fold]).to_numpy();train=~test;prior=prior_kernel(run)
    choice,pairs,grid=choose_kernel(d,train,sorted(d.loc[train,'match'].unique()),prior)
    dump(folder/'baseline_selection.json',dict(choice=choice,grid=grid,test_match=names[fold],n_rallies=d.rally_id.nunique(),n_strokes=len(d),no_imputation_in_fit_or_evaluation=True))
    class Args:
        search_mc=64;search_starts=128;donors=4;popsize=6;restarts=2;maxiter=24;local_evals=120
    args=Args();freeze=dict(baseline=choice,models={})
    for kind in (0,1,2):
        contexts=[Context(d,frames,new_off,a,b,kind,4,choice['alpha'],prior,choice['prior_strength']) for a,b in pairs]
        if any(c.imputed.any() for c in contexts):raise ValueError('Complete case analysis may not impute')
        for model in (1,2,3):
            name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model]
            freeze['models'][name]=fit_model(contexts,model,kind,folder/name,args,SEED+90000+fold*1000+kind*100+model)
            dump(folder/'FROZEN.json',freeze)
    for kind in (0,1,2):
        check_ex=Context(d,frames,new_off,train,test,kind,4,choice['alpha'],prior,choice['prior_strength'])
        name=KIND_NAMES[kind]+'-C';freeze['models'][name]=training_feasibility_guard(check_ex,3,freeze['models'][name],folder/name)
    dump(folder/'FROZEN.json',freeze)
    for kind in (0,1,2):
        ex=Context(d,frames,new_off,train,test,kind,4,choice['alpha'],prior,choice['prior_strength'])
        for model in (1,2,3):
            name=KIND_NAMES[kind]+'-'+MODEL_NAMES[model]
            for obj,selection in freeze['models'][name].items():
                save_evaluation(ex,selection['theta'],model,folder/'evaluation'/name/obj,2048 if obj=='equal' else 256,[SEED+901,SEED+1901,SEED+2901] if obj=='equal' else [SEED+901],obj)
        if kind==0:save_evaluation(ex,np.r_[ex.scales,[0,0]],0,folder/'evaluation'/'Natural'/'equal',2048,[SEED+901,SEED+1901,SEED+2901],'equal')
    dump(folder/'DONE.json',dict(fold=fold,test_match=names[fold],complete_rallies=13,n_train_rallies=int(d.loc[train,'rally_id'].nunique()),n_test_rallies=int(d.loc[test,'rally_id'].nunique()),no_imputation=True))
    print('complete-case fold completed',fold,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=DEFAULT_RUN);ap.add_argument('--fold',type=int,required=True);a=ap.parse_args();run_fold(a.run,a.fold)


if __name__=='__main__':main()
