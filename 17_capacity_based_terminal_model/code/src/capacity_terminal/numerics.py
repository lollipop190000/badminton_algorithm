"""Full 4096 histories; nonuniform four-resource interpolation and checkpoint VI.

Continuation depends on the suffix (z2,z3), shared by all 16 z1 histories.
This factorization avoids recomputing identical resource interpolation 16 times.
Conditional quantile integration preserves the exact lognormal-mixture failure
mass; only successful resource transitions use numerical quadrature.
"""
from dataclasses import asdict
import json,time,resource,gc
import numpy as np
import pandas as pd
from numba import njit,prange,set_num_threads,config as numba_config
from . import TOPIC,ENERGY,RALLY,write_json
from .model import Parameters,DemandCDF,advance,ceiling,replay
from .fitting import load

CHECKPOINT_HOOK = None

def bracket(grid,x):
    x=np.clip(x,grid[0],grid[-1]);ix=np.clip(np.searchsorted(grid,x,side='right')-1,0,len(grid)-2)
    w=(x-grid[ix])/(grid[ix+1]-grid[ix]);return ix,w

def project(E,S,p,eg,sg):
    E=np.asarray(E);cap=ceiling(E,p);frac=np.divide(S,cap,out=np.zeros_like(S,dtype=float),where=cap>0)
    ei,ew=bracket(eg,np.clip(E/p.E0,0,1));si,sw=bracket(sg,np.clip(frac,0,1));ns=len(sg)
    ix=np.stack([ei*ns+si,ei*ns+si+1,(ei+1)*ns+si,(ei+1)*ns+si+1],axis=-1).astype(np.int32)
    wt=np.stack([(1-ew)*(1-sw),(1-ew)*sw,ew*(1-sw),ew*sw],axis=-1)
    return ix,wt

def interpolate(v,E,S,p,eg,sg):
    ia,wa=project(E[0],S[0],p,eg,sg);ib,wb=project(E[1],S[1],p,eg,sg)
    return np.sum(v[...,ia[:,None],ib[None,:]]*wa[:,None]*wb[None,:],axis=(-2,-1))

def gridpoints(f,p,loads,ne,ns,kind):
    E,S,_,_=replay(f,p);use=f.split.eq('train').to_numpy()
    e=E[use].ravel()/p.E0;s=(S[use]/ceiling(E[use],p)).ravel()
    threshold=np.clip((loads[...,3].ravel()/p.S0),0,1)
    if kind=='uniform':return np.linspace(0,1,ne),np.linspace(0,1,ns)
    # Quantiles are mixed with domain guards; no low-energy domain is removed.
    eg=np.r_[0,np.quantile(e,np.linspace(.01,.99,ne-2)),1]
    if kind=='occupancy':values=s
    elif kind=='threshold':values=threshold
    else:values=np.r_[s,threshold,threshold]
    sg=np.r_[0,np.quantile(values,np.linspace(.05,.95,ns-2)),1]
    def strict(x,n):
        x=np.unique(np.clip(x,0,1))
        while len(x)<n:
            i=np.argmax(np.diff(x));x=np.sort(np.r_[x,(x[i]+x[i+1])/2])
        return x
    return strict(eg,ne),strict(sg,ns)

def transition_cache(loads,sigma,p,eg,sg,shotcost,nd=3,restricted=True):
    """Role H/R transition; H pays swing once; receiver failure BEFORE update."""
    nf=len(eg)*len(sg);ev=np.repeat(eg*p.E0,len(sg));sv=np.tile(sg,len(eg))*ceiling(ev,p)
    ih=np.empty((16,8,16,nf,nd,nf,4),np.int32);wh=np.empty(ih.shape,np.float64)
    ir=np.empty((16,8,16,nf,nd,4),np.int32);wr=np.empty(ir.shape,np.float64)
    success=np.empty((16,8,16,nf));cdf=DemandCDF(loads,sigma,1536);qs=(np.arange(nd)+.5)/nd
    for z in range(16):
        for a in range(8):
            for j in range(16):
                F=np.interp(np.log(np.maximum(sv,1e-300)),cdf.loggrid,cdf.cdf[z,a,j]);F[sv==0]=0
                if not restricted:F[:]=1
                success[z,a,j]=F
                u=F[:,None]*qs[None,:]
                logB=np.interp(u,cdf.cdf[z,a,j],cdf.loggrid)
                br=np.exp(logB);rank=np.clip((u*11).astype(int),0,10)
                draws=loads[z,a,j][rank];lh=draws[...,0];lr=draws[...,1];bh=draws[...,2];dt=draws[...,4]
                en,sn,_=advance(np.maximum(0,ev[None,None,:]-shotcost[a]),sv[None,None,:],lh[...,None],bh[...,None],dt[...,None],p)
                ii,ww=project(en,sn,p,eg,sg);ih[z,a,j]=ii;wh[z,a,j]=ww
                en,sn,_=advance(ev[:,None],sv[:,None],lr,br,dt,p)
                ii,ww=project(en,sn,p,eg,sg);ir[z,a,j]=ii;wr[z,a,j]=ww
        print('transition cache',z+1,'/16',nf,nd,flush=True)
    return ih,wh,ir,wr,success,ev,sv

@njit(cache=True,parallel=True)
def step(value,event,dest,support,pi,ih,wh,ir,wr,success,mode,fixed):
    """mode2 replacement; mode1 additive; mode0 baseline (unrestricted cache)."""
    nf=value.shape[2];nd=ir.shape[4];na=event.shape[1]
    new=np.zeros_like(value);qa=np.full((4096,na,nf,nf),-1.)
    for combined in prange(512):
        role=combined//256;suffix=combined%256;z=suffix%16
        best=np.full((16,nf,nf),-1.);sums=np.zeros((16,nf,nf))
        for a in range(na):
            acc=np.zeros((16,nf,nf))
            for j in range(16):
                nxt=suffix*16+j
                for qh in range(nf):
                    for qr in range(nf):
                        sf=success[z,a,j,qr]
                        cont=0.
                        for d in range(nd):
                            v=0.
                            for h in range(4):
                                hh=ih[z,a,j,qr,d,qh,h];w1=wh[z,a,j,qr,d,qh,h]
                                if w1==0:continue
                                for r in range(4):
                                    rr=ir[z,a,j,qr,d,r];w2=wr[z,a,j,qr,d,r]
                                    if w2==0:continue
                                    v+=w1*w2*(value[1-role,nxt,hh,rr] if role==0 else value[1-role,nxt,rr,hh])
                            cont+=v/nd
                        f=sf*cont+(1-sf if role==0 else 0.)
                        qaidx=qh if role==0 else qr;qbidx=qr if role==0 else qh
                        for lead in range(16):
                            i=lead*256+suffix
                            if support[i,a]:acc[lead,qaidx,qbidx]+=dest[i,a,j]*f
            for lead in range(16):
                i=lead*256+suffix
                if not support[i,a]:continue
                L=event[i,a,0];W=event[i,a,1];C=event[i,a,2]
                mass=1-L if mode==2 else C
                immediate=0. if mode==2 and role==0 else L if role==1 else W
                for x in range(nf):
                    for y in range(nf):
                        v=immediate+mass*acc[lead,x,y]
                        if role==0:
                            qa[i,a,x,y]=v
                            if v>best[lead,x,y]:best[lead,x,y]=v
                            if fixed.shape[0]>0:sums[lead,x,y]+=fixed[i,a,x,y]*v
                        else:sums[lead,x,y]+=pi[i,a]*v
            # All action contributions accumulated before max/empirical expectation.
        for lead in range(16):
            i=lead*256+suffix
            for x in range(nf):
                for y in range(nf):new[role,i,x,y]=best[lead,x,y] if role==0 and fixed.shape[0]==0 else sums[lead,x,y]
    return new,qa

def solve(k,dest,tr,mode,out,label,tol=1e-8,fixed=None,initial=None):
    nf=len(tr[-1]);v=np.zeros((2,4096,nf,nf)) if initial is None else initial.copy()
    checkpoint=out/(label+'_checkpoint.npz');start=time.time();offset=0
    if checkpoint.exists() or checkpoint.with_name(checkpoint.name+'.parts.json').exists():
        from .artifacts import array_path
        ch=np.load(array_path(out,checkpoint.name));v=ch['value'];offset=int(ch['iteration'])
    fixed=np.empty((0,0,0,0)) if fixed is None else fixed
    last=0
    for it in range(offset,1000):
        vn,qa=step(v,k['event'],dest,k['support'],k['empirical'],*tr[:5],mode,fixed)
        err=float(np.max(abs(vn-v)));v=vn;last=it+1
        if it%5==0:
            np.savez_compressed(checkpoint,value=v,iteration=last)
            print('Bellman',label,last,'delta',err,'seconds',round(time.time()-start,1),flush=True)
            if CHECKPOINT_HOOK is not None and (last==1 or (last-1)%25==0):
                CHECKPOINT_HOOK(label+'-iteration-'+str(last))
        if err<=tol:break
    else:raise RuntimeError('Nonconvergence '+label)
    vn,qa=step(v,k['event'],dest,k['support'],k['empirical'],*tr[:5],mode,fixed)
    residual=float(np.max(abs(vn-v)))
    if np.min(v)<-1e-10 or np.max(v)>1+1e-10:raise ArithmeticError('V bounds')
    return v,qa,dict(iterations=last,residual=residual,seconds=time.time()-start,peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

def starts(f,p):
    E,S,_,_=replay(f,p);first=f[f.eligible&f.split.eq('test')&f.action.ge(0)].groupby(RALLY,sort=False).head(1)
    rows=[]
    for n,r in first.iterrows():rows.append(dict(state=int(r.state),role=int(r.hitter=='B'),E=E[n],S=S[n],index=int(n)))
    return rows

def queries(v,qa,initial,p,eg,sg):
    vals=[];actions=[];qvals=[]
    for r in initial:
        vals.append(float(interpolate(v[r['role'],r['state']],r['E'],r['S'],p,eg,sg)))
        if r['role']==0:
            q=interpolate(qa[r['state']],r['E'],r['S'],p,eg,sg);actions.append(int(q.argmax()));qvals.append(q)
        else:actions.append(-1);qvals.append(np.full(8,np.nan))
    return np.array(vals),np.array(actions),np.array(qvals)

def save_solution(out,label,v,qa,eg,sg,diag,p,nd):
    for role in range(2):np.savez_compressed(out/(label+f'_value_role{role}.npz'),value=v[role],Egrid=eg,Sgrid=sg)
    np.savez_compressed(out/(label+'_policy.npz'),policy=qa.argmax(axis=1).astype(np.uint8),Egrid=eg,Sgrid=sg)
    for start in range(0,4096,512):np.savez_compressed(out/(label+f'_actions_{start:04d}.npz'),action_value=qa[start:start+512])
    write_json(out/(label+'_completed.json'),dict(**diag,parameters=asdict(p),donors=nd,energy_grid=eg,short_grid=sg,states=2*4096*(len(eg)*len(sg))**2,history=3,
      interpolation='four-dimensional tensor linear in normalized E and S/Smax; conditional demand quadrature; exact failure mass'))
    cp=out/(label+'_checkpoint.npz')
    if cp.exists():cp.unlink()
    manifest=cp.with_name(cp.name+'.parts.json')
    if manifest.exists():
        for part in json.loads(manifest.read_text())['parts']:(out/part['path']).unlink(missing_ok=True)
        manifest.unlink()
    if CHECKPOINT_HOOK is not None:CHECKPOINT_HOOK(label+'-completed')

def load_solution(out,label):
    from .artifacts import array_path
    a=np.load(array_path(out,label+'_value_role0.npz'));b=np.load(array_path(out,label+'_value_role1.npz'))
    v=np.stack([a['value'],b['value']]);q=np.concatenate([np.load(array_path(out,label+f'_actions_{s:04d}.npz'))['action_value'] for s in range(0,4096,512)])
    return v,q,a['Egrid'],a['Sgrid']


def warm_value(out,label,p,eg,sg):
    """Prolong an already completed value, then solve the SAME Bellman operator."""
    from .artifacts import array_path
    try:
        a=np.load(array_path(out,label+'_value_role0.npz'))
        b=np.load(array_path(out,label+'_value_role1.npz'))
    except (FileNotFoundError,KeyError):
        return None
    old=np.stack([a['value'],b['value']]);oe=a['Egrid'];os=a['Sgrid']
    ev=np.repeat(eg*p.E0,len(sg));sv=np.tile(sg,len(eg))*ceiling(ev,p)
    ids,w=project(ev,sv,p,oe,os);nf=len(ev)
    result=np.zeros((2,4096,nf,nf))
    for h in range(4):
        for r in range(4):
            result+=old[:,:,ids[:,h,None],ids[None,:,r]]*w[:,h,None]*w[None,:,r]
    return result


def run_grids(out):
    set_num_threads(min(6,numba_config.NUMBA_NUM_THREADS));config=json.loads((TOPIC/'code/configs/capacity_terminal.json').read_text())
    f,k,d,dest,base=load(out);ch=json.loads((out/'C_selection_frozen.json').read_text());p=Parameters(**ch['choices']['long_short']['parameters'])
    sc=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy()
    initial=starts(f,p);summaries=[];last=None;lastq=None
    specs=[('uniform_2x3',2,3,'uniform',3),('uniform_3x5',3,5,'uniform',3),('occupancy_3x5',3,5,'occupancy',3),('threshold_3x5',3,5,'threshold',3),('combined_3x5',3,5,'combined',3),('combined_3x7',3,7,'combined',3),('combined_4x9',4,9,'combined',3)]
    for label,ne,ns,kind,nd in specs:
        eg,sg=gridpoints(f,p,d['loads'],ne,ns,kind)
        if (out/(label+'_completed.json')).exists():
            v,q,eg,sg=load_solution(out,label);diag=json.loads((out/(label+'_completed.json')).read_text())
        else:
            tr=transition_cache(d['loads'],float(d['sigma']),p,eg,sg,sc,nd)
            seed=next((x for x in ['combined_4x9','combined_3x7','combined_3x5','uniform_3x5','uniform_2x3'] if (out/(x+'_completed.json')).exists()),None)
            warm=warm_value(out,seed,p,eg,sg) if seed else None
            v,q,diag=solve(k,dest,tr,2,out,label,config['bellman_tolerance'],initial=warm)
            del warm
            save_solution(out,label,v,q,eg,sg,diag,p,nd);del tr;gc.collect()
        vals,acts,qs=queries(v,q,initial,p,eg,sg)
        if last is None:dv=np.nan;pa=np.nan;qdiff=np.nan;material=np.nan
        else:
            dv=float(np.mean(abs(vals-last)));pa=float(np.mean(acts[acts>=0]==lastacts[acts>=0]));qdiff=float(np.nanmean(abs(qs-lastq)))
            top=np.sort(qs[acts>=0],axis=1);gap=top[:,-1]-top[:,-2];material=float(np.mean(acts[acts>=0][gap>.001]==lastacts[acts>=0][gap>.001])) if np.any(gap>.001) else np.nan
        summaries.append(dict(grid=label,kind=kind,ne=len(eg),ns=len(sg),states=2*4096*(len(eg)*len(sg))**2,
          value=float(vals.mean()),mean_abs_initial_change=dv,policy_agreement=pa,material_policy_agreement=material,action_value_difference=qdiff,
          residual=diag['residual'],iterations=diag['iterations'],seconds=diag['seconds'],peak_RSS_MiB=diag['peak_RSS_MiB']))
        pd.DataFrame(summaries).to_csv(out/'grid_convergence.csv',index=False)
        pd.DataFrame(dict(row=[r['index'] for r in initial],value=vals,action=acts)).to_csv(out/(label+'_start_values.csv'),index=False)
        last=vals;lastacts=acts;lastq=qs
        del v,q;gc.collect()
        print('GRID COMPLETE',summaries[-1],flush=True)
    write_json(out/'grids_completed.json',dict(completed=[s[0] for s in specs],primary='combined_4x9',criteria=config['grid_value_tolerance']))
