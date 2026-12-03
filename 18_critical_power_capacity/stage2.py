"""Independent free-rally CRPS/Brier/equal-weight search and frozen historical test.

Uses stage1 audit and candidate ledger without rerunning its DE. Preliminary
search budget: report as such, not evidence of global convergence.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit,prange,set_num_threads
from scipy.special import expit
from scipy.optimize import differential_evolution
from stage1 import (G,KEY,load,time_routes,visit_routes,replay,scalar,frac,rrows,means,logits,sigmoid,finite_json)
from core import check,scores,crps_samples

MODELS=['M-Natural','M-Logistic','M-Additional','M-Calibrated']
OBJECTIVES={'nll':np.array([1.,0,0]),'crps':np.array([0,1.,0]),'brier':np.array([0,0,1.]),'equal':np.ones(3)/3}

@njit(cache=True)
def randu(seed,row,rep,step,stream):
    # Stateless common random numbers: same key in every model, independent of termination.
    x=(np.uint64(seed)+np.uint64(row)*np.uint64(0x9E3779B97F4A7C15)
       +np.uint64(rep)*np.uint64(0xD1B54A32D192ED03)
       +np.uint64(step)*np.uint64(0x94D049BB133111EB)
       +np.uint64(stream)*np.uint64(0xBF58476D1CE4E5B9))
    x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    x=x^(x>>np.uint64(31))
    return float(x>>np.uint64(11))/9007199254740992.

@njit(cache=True)
def categorical(p,u):
    total=0.
    for i in range(len(p)):
        total+=p[i]
        if u<total:return i
    return len(p)-1

@njit(cache=True)
def lower(c,S,Pc,times,start,size):
    lo=0;hi=size
    while lo<hi:
        m=(lo+hi)//2
        if max(c-Pc*times[start+m],0.)<=S:hi=m
        else:lo=m+1
    return lo

@njit(cache=True,parallel=True)
def simulate(start_rows,start_state,start_hitter,history_c,history_t,theta,model,
             base,policy,ch,cr,times,starts,sizes,latent,la,lb,mc,seed,max_steps,steps):
    n=len(start_rows)
    lens=np.zeros((n,mc),np.int32);wins=np.full((n,mc),-1,np.int8)
    E0,S0,Pc=theta[0],theta[1],theta[2];be,bf=theta[3],theta[4]
    for k in prange(n*mc):
        i=k//mc;rep=k%mc;row=start_rows[i]
        st=start_state[i];h=start_hitter[i]
        E=np.full(2,E0);S=np.full(2,S0)
        if model!=0:
            for j in range(row-3,row):
                for p in range(2):E[p],S[p]=scalar(E[p],S[p],history_c[j,p],history_t[j],E0,S0,Pc,steps)
        for t in range(max_steps):
            a=categorical(policy[st],randu(seed,row,rep,t,0));g=st*8+a
            L=base[g,0];q=np.empty(16)
            if model==1:
                L=sigmoid(la[g]+be*(1-S[h]/S0))
                f=sigmoid(lb[g]+bf*(1-S[1-h]/S0))
                q[:]=base[g,2:]/base[g,2:].sum()*(1-L)*(1-f)
            elif model==2 or model==3:
                for z in range(16):
                    mass=base[g,z+2] if model==2 else latent[g,z]
                    q[z]=mass*frac(cr[g,z],S[1-h],Pc,times,starts[g,z],sizes[g,z])
            else:q[:]=base[g,2:]
            W=1-L-q.sum()
            if W < -1e-10 or L<0 or q.min()<0:break
            u=randu(seed,row,rep,t,1)
            if u<L:
                lens[i,rep]=t+1;wins[i,rep]=1-h;break
            if u<L+W:
                lens[i,rep]=t+1;wins[i,rep]=h;break
            u-=L+W;z=categorical(q,u)
            # Do not re-draw from an unconditional donor after a physical success.
            begin=starts[g,z];size=sizes[g,z];lo=0
            if model==2 or model==3:lo=lower(cr[g,z],S[1-h],Pc,times,begin,size)
            if lo==size:break
            dt=times[begin+lo+int(randu(seed,row,rep,t,2)*(size-lo))]
            if model!=0:
                E[h],S[h]=scalar(E[h],S[h],ch[g,z],dt,E0,S0,Pc,steps)
                E[1-h],S[1-h]=scalar(E[1-h],S[1-h],cr[g,z],dt,E0,S0,Pc,steps)
            st=(st%256)*16+z;h=1-h
    return lens,wins

def cohorts(f,h,valid):
    rows=[]
    for _,r in f.groupby(KEY,sort=False):
        if len(r)<4 or not r.valid.all():continue
        start=int(r.index[3]);last=int(r.index[-1]);y=int(r.event.iloc[-1])
        if not np.array_equal(r.stroke_no.to_numpy(),np.arange(1,len(r)+1)):continue
        if not valid[start-3:start].all() or not 0<=f.state.iloc[start]<4096 or y not in (0,1):continue
        winner=h[last] if y==1 else 1-h[last]
        rows.append(dict(row=start,state=int(f.state.iloc[start]),hitter=int(h[start]),length=len(r)-3,winner=int(winner),split=r.split.iloc[0],match_id=r.match_id.iloc[0]))
    return pd.DataFrame(rows)

def paired_bootstrap(d,match,seed=20261203,n=2000):
    f=pd.DataFrame({'d':d,'match':match}).groupby('match').d.agg(['sum','count'])
    rng=np.random.default_rng(seed);ids=rng.integers(len(f),size=(n,len(f)))
    v=f['sum'].to_numpy()[ids].sum(1)/f['count'].to_numpy()[ids].sum(1)
    return float(np.mean(d)),*map(float,np.quantile(v,[.025,.975]))

class Experiment:
    def __init__(self,folder,steps):
        self.f,self.c,self.dt,self.h,self.z,self.valid,self.train,self.val,self.base,self.cr,self.policy=load(folder)
        self.steps=steps;f=self.f
        self.times,self.starts,self.sizes,_=time_routes(f,self.dt,self.z,self.valid,self.train)
        self.flat,self.off,_=visit_routes(f,self.train)
        self.new=f[KEY].ne(f[KEY].shift()).any(axis=1).to_numpy()
        self.groups=f.group.to_numpy(int);self.y=f.event.to_numpy(int)
        # Exact H costs from the same frozen table, role symmetry checked by load.
        d=pd.read_parquet(folder/'C_M3_v2.parquet',columns=['r','i','s','player','next_zone','C_total_J_per_kg'])
        with np.load(folder/'natural_kernel.npz',allow_pickle=False) as k:shots=list(k['shots'])
        d=d[(d.r==1)&(d.player=='A')].copy()
        self.ch=np.full((G,16),np.nan)
        self.ch[d.i.to_numpy(int)*8+d.s.map(dict(zip(shots,range(8)))).to_numpy(int),d.next_zone.to_numpy(int)-1]=d.C_total_J_per_kg
        if not np.isfinite(self.ch).all():raise ValueError('Missing H costs')
        self.cohort=cohorts(f,self.h,self.valid)
        passed=self.valid|f.terminal.eq(1).to_numpy()
        past=pd.Series(passed).groupby([f[k] for k in KEY],sort=False).transform(lambda s:s.shift(fill_value=True).cummin()).to_numpy(bool)
        self.test=f.eligible.to_numpy(bool)&past&f.state.between(0,4095).to_numpy()&f.action.ge(0).to_numpy()&((self.y!=2)|self.valid)&f.split.eq('test').to_numpy()
    def fit(self,model,theta):
        theta=np.array(list(theta)+[0.]*(5-len(theta)),float)
        E0,S0,Pc,be,bf=theta
        la=np.zeros(G);lb=la.copy();latent=self.base[:,2:].copy()
        if model==0:return theta,la,lb,latent,None,None
        sh,sr=replay(self.new,self.c,self.dt,self.valid,self.h,E0,S0,Pc,self.steps)
        if model==1:la,lb=logits(self.base,1-sh/S0,1-sr/S0,be,bf,self.flat,self.off)
        if model==3:
            mr=means(sr,Pc,self.cr,self.times,self.starts,self.sizes,self.flat,self.off)
            if np.any((self.base[:,2:]>0)&(mr<=0)):raise ValueError('Zero mean feasibility')
            latent=np.divide(self.base[:,2:],mr,out=np.zeros_like(mr),where=mr>0)
            if (1-self.base[:,0]-latent.sum(1)<-1e-12).any():raise ValueError('Negative residual W')
        return theta,la,lb,latent,sh,sr
    def probabilities(self,model,fit,mask):
        theta,la,lb,latent,sh,sr=fit;E0,S0,Pc,be,bf=theta
        g=self.groups[mask];p0=self.base[g]
        if model==0:return p0
        if model==1:
            e=expit(la[g]+be*(1-sh[mask]/S0));f=expit(lb[g]+bf*(1-sr[mask]/S0))
            q=p0[:,2:]/p0[:,2:].sum(1,keepdims=True)*((1-e)*(1-f))[:,None]
            return check(np.column_stack([e,(1-e)*f,q]))
        rr=rrows(g,sr[mask],Pc,self.cr,self.times,self.starts,self.sizes)
        q=(p0[:,2:] if model==2 else latent[g])*rr
        return check(np.column_stack([p0[:,0],1-p0[:,0]-q.sum(1),q]))
    def evaluate(self,model,theta,mask,starts,mc,seed,details=False):
        fit=self.fit(model,theta)
        p=self.probabilities(model,fit,mask)
        metric=finite_json(scores(p,self.y[mask],self.z[mask]))
        ts,la,lb,latent,_,_=fit
        lens,wins=simulate(starts.row.to_numpy(int),starts.state.to_numpy(int),starts.hitter.to_numpy(int),
            self.c,self.dt,ts,model,self.base,self.policy,self.ch,self.cr,self.times,self.starts,self.sizes,latent,la,lb,mc,seed,512,self.steps)
        censored=int((wins<0).sum())
        if censored:raise ValueError('Censored or invalid simulated paths: '+str(censored))
        pred=(wins==0).mean(1);truth=starts.winner.eq(0).to_numpy();crps=crps_samples(lens,starts.length.to_numpy())
        bs=(pred-truth)**2
        metric.update(crps=float(crps.mean()),winner_brier=float(bs.mean()),mean_length=float(lens.mean()),actual_mean_length=float(starts.length.mean()),rallies=len(starts),mc=mc,n_strokes=int(mask.sum()),censored=censored)
        if details:
            rows=starts.copy();rows['crps']=crps;rows['winner_brier']=bs;rows['p_A']=pred;rows['pred_mean_length']=lens.mean(1)
            agg=np.column_stack([p[:,:2],p[:,2:].sum(1)])
            y=self.y[mask];ix=np.arange(len(y));joint=np.where(y==2,self.z[mask]+2,y)
            with np.errstate(divide='ignore'):
                stroke=pd.DataFrame(dict(match_id=self.f.loc[mask,'match_id'].to_numpy(),stroke_nll=-np.log(agg[ix,y]),joint_nll=-np.log(p[ix,joint]),stroke_brier=np.square(agg-np.eye(3)[y]).sum(1)))
            return metric,rows,stroke,lens,wins
        return metric

def objective(m,baseline,weights):
    if m is None:return 1e6
    vals=[m[k] for k in ('stroke_nll','crps','winner_brier')]
    if any(v is None for v in vals):return 1e6
    return float(np.dot(np.array(vals)/np.array([baseline[k] for k in ('stroke_nll','crps','winner_brier')]),weights))

def dump(path,x):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,allow_nan=False,indent=2)+'\n');tmp.replace(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--stage1',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=20261204);ap.add_argument('--maxiter',type=int,default=5);ap.add_argument('--popsize',type=int,default=4)
    ap.add_argument('--train-starts',type=int,default=160);ap.add_argument('--search-mc',type=int,default=48);ap.add_argument('--validation-mc',type=int,default=256);ap.add_argument('--test-mc',type=int,default=512)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True);set_num_threads(2)
    audit=json.loads((args.stage1/'audit.json').read_text());scales=np.asarray(audit['scales'])
    prior=[json.loads(x) for x in (args.stage1/'candidates.jsonl').read_text().splitlines()]
    ex=Experiment(args.inputs,32)
    all_train=ex.cohort[ex.cohort.split.eq('train')]
    train=all_train.sample(n=min(args.train_starts,len(all_train)),random_state=args.seed).sort_values('row')
    val=ex.cohort[ex.cohort.split.eq('validation')].sort_values('row')
    if len(train)==0 or len(val)==0:raise ValueError('Missing rally starts')
    train.to_csv(args.out/'training_start_rows.csv',index=False);val.to_csv(args.out/'validation_start_rows.csv',index=False)
    default=np.r_[scales,[0,0]]
    baseline=ex.evaluate(0,default,ex.train,train,args.search_mc,args.seed)
    dump(args.out/'baseline_train.json',baseline)
    ledger=args.out/'stage2_candidates.jsonl';cache={}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            x=json.loads(line);cache[(x['model'],tuple(x['theta']))]=x
    def run(model,theta,source):
        theta=list(map(float,theta));key=(MODELS[model],tuple(theta))
        if key in cache:return cache[key]
        try:m=ex.evaluate(model,theta,ex.train,train,args.search_mc,args.seed);err=None
        except ValueError as exc:m=None;err=str(exc)
        rec=dict(model=MODELS[model],theta=theta,source=source,metrics=m,error=err)
        with ledger.open('a') as out:out.write(json.dumps(rec,allow_nan=False)+'\n');out.flush()
        cache[key]=rec;return rec
    shortlist={}
    for model in (1,2,3):
        name=MODELS[model];n=5 if model==1 else 3
        eligible=[x for x in prior if x['model']==name and x['train'] and x['train']['stroke_nll'] is not None]
        for x in sorted(eligible,key=lambda x:x['train']['stroke_nll'])[:8]:run(model,x['theta'],'stage1 best NLL')
        for factors in ([1,1,1],[1e6,1,1],[1,1e6,1],[1,1,1e6],[1e6,1e6,1e6]):
            run(model,np.r_[scales*factors,[0,0] if model==1 else []],'limit')
        for i,k in enumerate(('crps','brier','equal')):
            weights=OBJECTIVES[k]
            def obj(x):
                theta=np.r_[scales*np.exp(x[:3]),x[3:]]
                return objective(run(model,theta,k)['metrics'],baseline,weights)
            # Independent population/seed for every objective, not NLL-filtered.
            bounds=[(-6.907755,6.907755)]*3+([(0.,30.)]*2 if model==1 else [])
            result=differential_evolution(obj,bounds,seed=args.seed+model*100+i,maxiter=args.maxiter,popsize=args.popsize,polish=False,workers=1)
            print(name,k,result.fun,result.message,flush=True)
        candidates=[v for (m,_),v in cache.items() if m==name and v['metrics'] is not None and v['metrics']['stroke_nll'] is not None]
        if not candidates:raise ValueError('No feasible candidates for '+name)
        # A fixed union of top candidates for each training objective enters validation.
        chosen={}
        for k,w in OBJECTIVES.items():
            for v in sorted(candidates,key=lambda v:objective(v['metrics'],baseline,w))[:5]:chosen[tuple(v['theta'])]=v
        shortlist[name]=list(chosen.values())
        dump(args.out/'shortlist.json',shortlist)
    base_v=ex.evaluate(0,default,ex.val,val,args.validation_mc,args.seed+1)
    validation=[];selection={}
    for model in (1,2,3):
        name=MODELS[model]
        for v in shortlist[name]:
            try:m=ex.evaluate(model,v['theta'],ex.val,val,args.validation_mc,args.seed+1)
            except ValueError as exc:
                validation.append(dict(model=name,theta=v['theta'],metrics=None,error=str(exc)));continue
            validation.append(dict(model=name,theta=v['theta'],metrics=m,equal=objective(m,base_v,OBJECTIVES['equal'])))
        pool=[x for x in validation if x['model']==name and x['metrics'] is not None]
        selection[name]={k:min(pool,key=lambda x:objective(x['metrics'],base_v,w)) for k,w in OBJECTIVES.items()}
        dump(args.out/'validation.json',dict(natural=base_v,candidates=validation,selected=selection))
    frozen=dict(natural=list(default),models={n:x['equal']['theta'] for n,x in selection.items()},selection_rule='minimum validation equally weighted normalized NLL/CRPS/Brier among fixed shortlist',seed=args.seed,search_mc=args.search_mc,validation_mc=args.validation_mc,test_mc=args.test_mc,warning='Historical test; preliminary optimization, not an independent new trial.')
    dump(args.out/'FROZEN.json',frozen)
    # Test is used only after the freeze file has been written.
    test=ex.cohort[ex.cohort.split.eq('test')].sort_values('row')
    metrics=[];paired=[];details={}
    for model,name in enumerate(MODELS):
        theta=frozen['natural'] if model==0 else frozen['models'][name]
        m,rr,ss,lens,wins=ex.evaluate(model,theta,ex.test,test,args.test_mc,args.seed+2,True)
        metrics.append(dict(model=name,**m));details[name]=(rr,ss)
        rr.to_csv(args.out/(name+'_rally.csv'),index=False);ss.to_csv(args.out/(name+'_stroke.csv'),index=False)
        hist=pd.DataFrame({'length':np.arange(1,max(lens.max(),test.length.max())+1)})
        hist['actual']=hist.length.map(test.length.value_counts(normalize=True)).fillna(0)
        hist['predicted']=hist.length.map(pd.Series(lens.ravel()).value_counts(normalize=True)).fillna(0)
        hist.to_csv(args.out/(name+'_length_distribution.csv'),index=False)
        if model:
            for k in ('stroke_nll','joint_nll','stroke_brier'):
                diff=ss[k]-details['M-Natural'][1][k]
                if np.isfinite(diff).all():
                    delta,lo,hi=paired_bootstrap(diff,ss.match_id);paired.append(dict(model=name,metric=k,delta=delta,lo95=lo,hi95=hi))
            for k in ('crps','winner_brier'):
                delta,lo,hi=paired_bootstrap(rr[k]-details['M-Natural'][0][k],rr.match_id);paired.append(dict(model=name,metric=k,delta=delta,lo95=lo,hi95=hi))
        pd.DataFrame(metrics).to_csv(args.out/'historical_test_metrics.csv',index=False)
        pd.DataFrame(paired).to_csv(args.out/'paired.csv',index=False)
        print('FROZEN HISTORICAL TEST',name,m,flush=True)
    # All successfully measured stage2 candidates participate in the Pareto calculation.
    rows=[]
    for v in cache.values():
        if v['metrics'] and v['metrics']['stroke_nll'] is not None:rows.append(dict(model=v['model'],theta=json.dumps(v['theta']),source=v['source'],**v['metrics']))
    data=pd.DataFrame(rows);vals=data[['stroke_nll','crps','winner_brier']].to_numpy()
    data['pareto']=[not (np.all(vals<=v,axis=1)&np.any(vals<v,axis=1)).any() for v in vals]
    data.to_csv(args.out/'pareto_candidates.csv',index=False)
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
if __name__=='__main__':main()
