"""Compare fatigue-dependent arrival with the same arrival model at full acceleration."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "integrated_rally"))
from rally_data import ROOT, load_contacts, openings, targets, SHOT_NAMES, BUDGETS
from rally_engine import counter_uniform, sample_categorical, case_key, histogram
from rally_scores import KEY, score, metrics, paired
from run_forecasts import kernel_for, inputs

TOPIC = HERE.parents[2]
OLD = TOPIC / "results/runs/20261202-integrated-full-rally-comparison"
N = 1024
SEED = 20261202
ATTACK = np.array([s in ("smash","push") for s in SHOT_NAMES])
MODES = ("arrival_fresh", "arrival_fatigue")


def arrival_time(delta, velocity, acceleration):
    """Travel time along the required direction, allowing an initially adverse velocity."""
    d = np.linalg.norm(delta, axis=1)
    u = np.clip((delta * velocity).sum(axis=1) / np.maximum(d, 1e-9), -6., 6.)
    a = np.asarray(acceleration)
    accelerate_distance = (6.**2-u**2)/(2*a)
    t = (np.sqrt(u*u+2*a*d)-u)/a
    cruise = (6.-u)/a + (d-accelerate_distance)/6.
    return np.where(d < 1e-8, 0., np.where(d <= accelerate_distance,t,cruise))


def batch(entries, kernel, mode, budget):
    origins = np.repeat(np.arange(len(entries)), N)
    rep = np.tile(np.arange(N,dtype=np.uint64), len(entries))
    n=len(rep)
    cases=np.array([case_key(k) for k in entries.entry_id],dtype=np.uint64)[origins]
    state=entries.state_i.to_numpy()[origins].copy()
    # Role order at the fourth stroke is receiver-of-serve, then server.
    def prefix_pair(col_a,col_b):
        return entries[[col_b,col_a]].to_numpy(float)[origins]
    pos=np.stack([prefix_pair('a_'+k,'b_'+k) for k in 'xy'],axis=2)
    vel=np.stack([prefix_pair('opening_a_d'+k+'_3','opening_b_d'+k+'_3') for k in 'xy'],axis=2)
    dt=entries.opening_dt_3.to_numpy()[origins]
    vel=vel/np.maximum(.15,dt)[:,None,None]
    vel[~entries.opening_motion_valid_3.to_numpy()[origins]]=0.
    fatigue=np.zeros((n,2))
    for stroke in (1,2,3):
        elapsed=entries[f'opening_dt_{stroke+1}'].to_numpy()[origins] if stroke<3 else 0.
        decay=np.exp(-np.asarray(elapsed)/75.)
        fatigue=(fatigue*np.broadcast_to(decay,(n,))[:,None] +
                 prefix_pair(f'opening_m3_a_{stroke}',f'opening_m3_b_{stroke}')/budget)
    slack=np.zeros(n)
    winners=np.full(n,np.nan)
    lengths=np.zeros(n,dtype=int)
    first_miss=np.empty(n)
    first_legal=np.empty(n)
    live=np.arange(n)
    for step in range(10000):
        if not len(live): break
        def draw(stream):
            return counter_uniform(cases[live],rep[live],step,stream,SEED)
        pi=kernel.action_prob(state,step+4)
        weighted=pi*np.exp(np.clip(slack,-1,1)[:,None]*ATTACK)
        shot=sample_categorical(weighted/weighted.sum(axis=1,keepdims=True),draw(0))
        z=sample_categorical(kernel.zone_prob(state,shot),draw(2))+1
        route=kernel.draw_movement(state,shot,draw(3),zones=z)
        end=np.stack([np.stack([getattr(route,f'{role}_end_{k}') for k in 'xy'],axis=1)
                      for role in ('actor','receiver')],axis=1)
        movement=end-pos
        accel=6./(1.+.5*np.minimum(fatigue[:,1],2.)) if mode=='arrival_fatigue' else 6.
        margin=route.dt-arrival_time(movement[:,1],vel[:,1],accel)
        base=kernel.event_prob(state,shot)
        # F0 supplies the failure prior. The available time enters directly through margin.
        miss=expit(np.log(base[:,1]/base[:,2])-1.5*margin)
        pwin=(1.-base[:,0])*miss
        if step==0:
            first_miss[:]=pwin
            first_legal[:]=1.-base[:,0]
        event=sample_categorical(np.stack([base[:,0],pwin,1.-base[:,0]-pwin],axis=1),draw(1))
        lengths[live]+=1
        stop=event!=2
        winners[live[stop]]=((event[stop]==1)==bool(step%2))
        keep=~stop
        cost=np.stack([route.actor_cost_m3,route.receiver_cost_m3],axis=1)
        fatigue=(fatigue*np.exp(-route.dt[:,None]/75.)+cost/budget)[keep,::-1]
        vel=(movement/route.dt[:,None,None])[keep,::-1]
        pos=end[keep,::-1]
        state=((state%256)*16+z-1)[keep]
        slack=margin[keep]
        live=live[keep]
    if np.isnan(winners).any(): raise RuntimeError("Unresolved rally")
    rows=[]
    for i,row in enumerate(entries.itertuples()):
        take=slice(i*N,(i+1)*N)
        rows.append({**{k:getattr(row,k) for k in KEY},"model":mode,
                     "p_a_win":winners[take].mean(),"remaining_pmf":histogram(lengths[take]),
                     "first_miss_given_legal":first_miss[take].sum()/first_legal[take].sum(),
                     "contacts":int(lengths[take].sum())})
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    if output.exists(): raise FileExistsError(output)
    train=load_contacts("train",with_targets=True)
    kernel=kernel_for(train)
    budgets=pd.read_csv(BUDGETS)
    budget=budgets.query("definition=='hybrid' and percentile==50 and model_id=='M3_v2'").budget_J_per_kg.item()
    with TemporaryDirectory(dir=output.parent) as temp:
        dest=Path(temp)/output.name
        dest.mkdir()
        refs=[]
        for split in ("validation","test"):
            starts=openings(split)
            prior=OLD/f"{split}_predictions.parquet"
            truthfile=OLD/split/"truth.parquet"
            refs.extend([prior,truthfile])
            rows=[]
            for idx in range(0,len(starts),24):
                for mode in MODES:
                    rows.extend(batch(starts.iloc[idx:idx+24],kernel,mode,budget))
            pred=pd.DataFrame(rows)
            src=ROOT/"01_data_16zone/results/splits"/f"{split}.csv"
            refs.append(src)
            contacts=pd.read_csv(src,usecols=[*KEY,"stroke_no","terminal","lose_reason_raw","actual_rally_winner","hitter"])
            fourth=contacts.loc[contacts.stroke_no.eq(4)]
            floor=fourth.lose_reason_raw.eq("對手落地致勝") & fourth.actual_rally_winner.eq(fourth.hitter)
            checked=fourth.loc[fourth.terminal.eq(0)|floor,KEY].assign(missed=floor.loc[fourth.terminal.eq(0)|floor])
            receive=pred.merge(checked,on=KEY,validate="many_to_one")
            receive["brier"]=(receive.first_miss_given_legal-receive.missed.astype(float))**2
            receive.groupby("model").agg(contacts=("missed","size"),floor_winners=("missed","sum"),
                                         brier=("brier","mean")).to_csv(dest/f"{split}_reception.csv")
            pred.to_parquet(dest/f"{split}_predictions.parquet",index=False,compression="zstd")
            cols=[*KEY,"model","p_a_win","remaining_pmf"]
            old=pd.read_parquet(prior,columns=cols,filters=[("model","in",["no_state","braking_eccentric"])])
            truth=pd.read_parquet(truthfile)[[*KEY,"remaining","actual_win_a"]]
            losses=score(pd.concat([old,pred[cols]],ignore_index=True),truth)
            metrics(losses).to_csv(dest/f"{split}_metrics.csv",index=False)
            paired(losses,MODES,["no_state","braking_eccentric","arrival_fresh"]).to_csv(dest/f"{split}_paired.csv",index=False)
        def record(path,base):
            return {"path":path.relative_to(base).as_posix(),"sha256":digest(path)}
        meta=dict(schema_version=1,run_id=dest.name,status="completed",
                  code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  command=f"python {Path(__file__).resolve().relative_to(ROOT).as_posix()} {output.relative_to(ROOT).as_posix()}",
                  seed=SEED,environment={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__},
                  config=record(HERE/"DESIGN.md",ROOT),inputs=inputs()+[record(p,ROOT) for p in refs],
                  split="Previously used validation and test matches; shared eligible fourth-contact prefixes.",
                  metrics="Rally winner Brier and remaining-length discrete CRPS; 10000 match bootstrap samples.",
                  limitations=["Contact opportunities inferred from successful training returns; no failure flight times.",
                               "Fixed acceleration, speed cap, recovery and logit sensitivities are assumptions."],
                  outputs=[record(p,dest) for p in sorted(dest.iterdir())])
        (dest/"RUN.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
        dest.rename(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output.resolve())
