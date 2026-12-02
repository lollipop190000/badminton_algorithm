"""Finite-grid stochastic interpolation Bellman with both players' E/S states.

Interpolation is a Markov grid approximation, checked against Monte Carlo on
that SAME grid; continuous-state rollout is reported separately. Target intent
is unobserved, so primary actions are supported shot types.
"""
import json,time
import numpy as np
import pandas as pd
from numba import njit, prange
from data_audit import ROOT,OLD,KEY,RALLY,write_json
from capacity import Parameters,advance,ceiling
from fitting import replay_frame


def reduced_kernel(f,depth,alpha=50.,minimum=5):
    shots=sorted(s for s in f.shot_type_standardized.unique() if 'service' not in s)
    f=f[f.shot_type_standardized.isin(shots)].copy()
    a=pd.Categorical(f.shot_type_standardized,categories=shots).codes
    state=f.state.to_numpy(int);y=f.event.to_numpy(int);z=f.next_zone.to_numpy(int)-1
    e=None;k=None;counts=None
    for d in range(depth+1):
        n=16**d;ids=state%n
        c=np.zeros((n,len(shots),3));r=np.zeros((n,len(shots),16))
        np.add.at(c,(ids,a,y),1.)
        ok=(y==2)&(z>=0)&(z<16)
        np.add.at(r,(ids[ok],a[ok],z[ok]),1.)
        if d==0:
            e=(c+.5)/(c.sum(2,keepdims=True)+1.5);k=(r+.5)/(r.sum(2,keepdims=True)+8)
            globalcount=c.sum(2)[0].copy()
        else:
            e=(c+alpha*e[np.arange(n)%(n//16)])/(c.sum(2,keepdims=True)+alpha)
            k=(r+alpha*k[np.arange(n)%(n//16)])/(r.sum(2,keepdims=True)+alpha)
        counts=c.sum(2)
    support=counts>=minimum;fallback=~support.any(1)
    support[fallback]=globalcount>=minimum
    pi=np.where(support,counts,0);pi[fallback]=np.where(support[fallback],globalcount,0)
    pi/=pi.sum(1,keepdims=True)
    return dict(shots=shots,event=e,receive=k,support=support,empirical=pi,counts=counts,depth=depth,fallback=fallback)


def grid(p,ne,ns):
    ev=np.repeat(np.linspace(0,p.E0,ne),ns)
    frac=np.tile(np.linspace(0,1,ns),ne)
    sv=frac*ceiling(ev,p)
    return ev,sv


def project(E,S,p,ne,ns):
    E=float(np.clip(E,0,p.E0));cap=float(ceiling(E,p));S=float(np.clip(S,0,cap))
    x=E/p.E0*(ne-1);y=S/cap*(ns-1) if cap>0 else 0
    ei=min(int(x),ne-2);si=min(int(y),ns-2);ex=x-ei;sy=y-si
    ix=np.array([ei*ns+si,ei*ns+si+1,(ei+1)*ns+si,(ei+1)*ns+si+1],int)
    w=np.array([(1-ex)*(1-sy),(1-ex)*sy,ex*(1-sy),ex*sy])
    return ix,w


def transitions(k,loads,p,ne,ns,shotcost,donor_mode='mixture'):
    ev,sv=grid(p,ne,ns);nf=len(ev);nh=len(k['event']);na=len(k['shots'])
    # A transition depends on last reception zone, not the unobserved target intent.
    ids=np.empty((2,16,na,16,3,nf,4),np.int32)
    weights=np.empty(ids.shape,float);feasible=np.zeros((16,na,16,3,nf),bool)
    nodes=loads.copy()
    if donor_mode=='mean':nodes[:]=nodes.mean(axis=3,keepdims=True)
    for z in range(16):
        for a in range(na):
            for j in range(16):
                for d in range(3):
                    lh,lr,bh,br,dt=nodes[z,a,j,d]
                    for q in range(nf):
                        for role,cL,cS,sw in [(0,lh,bh,shotcost[a]),(1,lr,br,0.)]:
                            E=max(0,ev[q]-sw)
                            en,sn,ok,_=advance(E,sv[q],cL,cS,dt,p)
                            ii,ww=project(float(en),float(sn),p,ne,ns)
                            ids[role,z,a,j,d,q]=ii;weights[role,z,a,j,d,q]=ww
                            if role==1:feasible[z,a,j,d,q]=ok
    return ids,weights,feasible,ev,sv


@njit(cache=True, parallel=True)
def bellman_step(value,e,K,support,pi,ids,wt,feasible,ev,E0,beta,gamma,restrict,policy):
    roles,nh,nf,_=value.shape;na=e.shape[1]
    new=np.empty_like(value);greedy=np.zeros((nh,nf,nf),np.int16)
    for combined in prange(2*nh):
        r=combined//nh
        i=combined%nh
        z=i%16
        for qa in range(nf):
            for qb in range(nf):
                qh=qa if r==0 else qb;qr=qb if r==0 else qa
                total=0.;best=-1.;ba=0
                for a in range(na):
                    if not support[i,a]:continue
                    L=e[i,a,0];W=e[i,a,1];C=e[i,a,2]
                    if beta!=0 or gamma!=0:
                        zz=np.log(W/L)-beta*(1-ev[qh]/E0)+gamma*(1-ev[qr]/E0)
                        W=(L+W)/(1+np.exp(-zz));L=e[i,a,0]+e[i,a,1]-W
                    v=W if r==0 else L
                    for j in range(16):
                        nxt=((i*16)+j)%nh;prob=C*K[i,a,j]/3
                        for d in range(3):
                            if restrict and not feasible[z,a,j,d,qr]:
                                if r==0:v+=prob
                                continue
                            for h in range(4):
                                ih=ids[0,z,a,j,d,qh,h];wh=wt[0,z,a,j,d,qh,h]
                                if wh==0:continue
                                for rr in range(4):
                                    ir=ids[1,z,a,j,d,qr,rr];wr=wt[1,z,a,j,d,qr,rr]
                                    if wr==0:continue
                                    vv=value[1-r,nxt,ih,ir] if r==0 else value[1-r,nxt,ir,ih]
                                    v+=prob*wh*wr*vv
                    if v>best:best=v;ba=a
                    if r==1:total+=pi[i,a]*v
                    elif policy.shape[0]>0:total+=policy[i,qa,qb,a]*v
                if r==0:
                    new[r,i,qa,qb]=best if policy.shape[0]==0 else total;greedy[i,qa,qb]=ba
                else:new[r,i,qa,qb]=total
    return new,greedy


def solve(k,trans,p,beta=0.,gamma=0.,restrict=True,policy=None,tol=1e-8,initial_value=None):
    ids,wt,feasible,ev,sv=trans;nh=len(k['event']);nf=len(ev)
    policy=np.empty((0,0,0,0)) if policy is None else policy
    v=np.zeros((2,nh,nf,nf)) if initial_value is None else initial_value.copy();start=time.time()
    for it in range(1000):
        vn,g=bellman_step(v,k['event'],k['receive'],k['support'],k['empirical'],ids,wt,feasible,ev,p.E0,beta,gamma,restrict,policy)
        err=float(abs(vn-v).max());v=vn
        if err<tol:break
    else:raise RuntimeError('Bellman nonconvergence')
    check,g=bellman_step(v,k['event'],k['receive'],k['support'],k['empirical'],ids,wt,feasible,ev,p.E0,beta,gamma,restrict,policy)
    residual=float(abs(check-v).max())
    if v.min() < -1e-9 or v.max()>1+1e-9:raise ArithmeticError('Value bounds')
    return v,g,dict(iterations=it+1,residual=residual,contraction_bound=float(k['event'][:,:,2].max()),seconds=time.time()-start)


def deterministic_policy(g,na):return np.eye(na)[g]


def starts(f,p,depth,ne,ns,initial_short_fraction=1.):
    E,S,m=replay_frame(f,p,initial_short_fraction)
    eligible=f.eligible&f.split.eq('test')
    first=f[eligible].groupby(RALLY,sort=False).head(1)
    rows=[]
    for n,r in first.iterrows():
        ia,wa=project(E[n,0],S[n,0],p,ne,ns);ib,wb=project(E[n,1],S[n,1],p,ne,ns)
        rows.append(dict(row_index=n,state=int(r.state%(16**depth)),role=int(r.hitter=='B'),
            ia=ia,wa=wa,ib=ib,wb=wb))
    return rows


def start_value(v,initial):
    vals=[]
    for r in initial:vals.append(float(np.sum(v[r['role'],r['state']][np.ix_(r['ia'],r['ib'])]*r['wa'][:,None]*r['wb'][None,:])))
    return np.array(vals)


@njit(cache=True)
def categorical(w,u):
    c=0.
    for j in range(len(w)):
        c+=w[j]
        if u<c:return j
    return len(w)-1


@njit(cache=True)
def mc(k_event,K,pi,pol,ids,wt,feasible,ev,E0,beta,gamma,restrict,init,uniforms):
    n=len(init);wins=np.zeros(n);length=np.zeros(n,np.int32);kind=np.full(n,-1,np.int32)
    # result kinds: 0 natural actor loss; 1 natural actor win; 2 capacity win for A; 3 capacity loss for A
    for t in range(n):
        i,r,qa,qb=init[t]
        for step in range(uniforms.shape[0]):
            z=i%16;qh=qa if r==0 else qb;qr=qb if r==0 else qa
            a=categorical(pol[i,qa,qb] if r==0 else pi[i],uniforms[step,t,0])
            L,W,C=k_event[i,a]
            if beta!=0 or gamma!=0:
                zz=np.log(W/L)-beta*(1-ev[qh]/E0)+gamma*(1-ev[qr]/E0)
                W=(L+W)/(1+np.exp(-zz));L=k_event[i,a,0]+k_event[i,a,1]-W
            u=uniforms[step,t,1];length[t]=step+1
            if u<L:kind[t]=0;wins[t]=r;break
            if u<L+W:kind[t]=1;wins[t]=1-r;break
            j=categorical(K[i,a],uniforms[step,t,2]);d=min(2,int(3*uniforms[step,t,3]))
            if restrict and not feasible[z,a,j,d,qr]:
                kind[t]=2 if r==0 else 3;wins[t]=1-r;break
            hh=categorical(wt[0,z,a,j,d,qh],uniforms[step,t,4]);rr=categorical(wt[1,z,a,j,d,qr],uniforms[step,t,5])
            ih=ids[0,z,a,j,d,qh,hh];ir=ids[1,z,a,j,d,qr,rr]
            qa=ih if r==0 else ir;qb=ir if r==0 else ih
            i=(i*16+j)%len(k_event);r=1-r
    return wins,length,kind


def run_policies(f,loads,protocol,scales,out,resume=False):
    tr=f[f.split.eq('train')&f.eligible].copy()
    shotcost=pd.read_csv(ROOT/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon/shot_costs.csv').set_index('s').C_shot_J_per_kg
    df=protocol['scenario_default'];p=Parameters(scales['Eunit']*df['E0_multiple'],scales['Sunit']*df['S0_multiple'],df['tau'],protocol['ceiling_floor'])
    ne,ns=protocol['energy_grid_points'],protocol['short_grid_points']
    def retained(name):
        path=out/name
        return pd.read_csv(path).to_dict('records') if resume and path.exists() else []
    comparisons=retained('policy_cross_evaluation.csv');diagnostics=retained('bellman_checks.csv')
    mcs=retained('policy_mc.csv');paired=retained('paired_policy_mc.csv');sensitivity=retained('policy_sensitivity.csv')
    for depth in protocol['policy_history_depths']:
        if resume and (out/f'policy_grid_depth{depth}.npz').exists() and sum(r['depth']==depth for r in comparisons)==45 and sum(r['depth']==depth for r in diagnostics)==5:
            print('Retained completed policy history depth',depth,flush=True)
            continue
        k=reduced_kernel(tr,depth,minimum=protocol['support_minimum']);na=len(k['shots']);nh=len(k['event'])
        costs=shotcost.reindex(k['shots']).to_numpy()
        trans=transitions(k,loads,p,ne,ns,costs)
        nf=len(trans[3]);initial=starts(f,p,depth,ne,ns)
        envs={'A':(0.,0.,False),'B_hitter_scenario':(df['hitter_beta'],0.,False),'C_raw':(0.,0.,True),'D1_scenario':(df['hitter_beta'],0.,True),'D_raw_overlap':(df['hitter_beta'],df['hitter_beta'],True)}
        policies={'empirical':np.broadcast_to(k['empirical'][:,None,None,:],(nh,nf,nf,na)).copy()}
        solutions={}
        for name,(beta,gamma,restriction) in envs.items():
            v,g,diag=solve(k,trans,p,beta,gamma,restriction,tol=protocol['bellman_tolerance'])
            policies[name+'_Bellman']=deterministic_policy(g,na);solutions[name]=(v,g)
            diagnostics.append(dict(depth=depth,environment=name,**diag))
            print('Bellman',depth,name,diag,flush=True)
        # Immediate win / own-load / opponent-load policies share the exact support.
        one=np.eye(na)
        for name,score in [('immediate_W',k['event'][:,:,1]),('own_cost_min',-np.einsum('sak,sak->sa',k['receive'],loads[np.arange(nh)%16,:,:,1,0])),('opponent_B_max',np.einsum('sak,sak->sa',k['receive'],loads[np.arange(nh)%16,:,:,1,3]))]:
            g=np.argmax(np.where(k['support'],score,-np.inf),axis=1)
            policies[name]=np.broadcast_to(one[g][:,None,None,:],(nh,nf,nf,na)).copy()
        # Frozen natural full-history Bellman is projected descriptively; budget CQL remains incompatible.
        evaluated={}
        for env,(beta,gamma,restrict) in envs.items():
            for name,pol in policies.items():
                if name==env+'_Bellman':v=solutions[env][0];diag={'residual':next(d['residual'] for d in diagnostics if d['depth']==depth and d['environment']==env)}
                else:v,_,diag=solve(k,trans,p,beta,gamma,restrict,pol,tol=protocol['bellman_tolerance'],initial_value=solutions[env][0])
                evaluated[(env,name)]=v
                comparisons.append(dict(depth=depth,environment=env,policy=name,value=start_value(v,initial).mean(),n_start_rallies=len(initial),status='SCENARIO_ONLY',residual=diag['residual']))
        # Save all values/policies, not just a displayed sample of histories.
        np.savez_compressed(out/f'policy_grid_depth{depth}.npz',**{name:pol.argmax(3).astype(np.uint8) for name,pol in policies.items() if name!='empirical'},
            event=k['event'],receive=k['receive'],support=k['support'],empirical=k['empirical'],
            Egrid=trans[3],Sgrid=trans[4],**{env+'_value':v for env,(v,g) in solutions.items()})
        if depth==protocol['policy_history_depths'][0]:
            rng=np.random.default_rng(np.random.SeedSequence([protocol['seed'],1]));n=protocol['mc_samples'];selected=rng.integers(len(initial),size=n)
            init=np.empty((n,4),np.int64)
            for j,row in enumerate(selected):
                r=initial[row];init[j]=[r['state'],r['role'],rng.choice(r['ia'],p=r['wa']),rng.choice(r['ib'],p=r['wb'])]
            for seed in protocol['mc_seeds']:
                uniforms=np.random.default_rng(np.random.SeedSequence([seed,2])).random((protocol['mc_max_strokes'],n,6))
                for env,(beta,gamma,restrict) in envs.items():
                    archive={}
                    for name in ['empirical','A_Bellman','C_raw_Bellman','D1_scenario_Bellman','immediate_W','own_cost_min','opponent_B_max']:
                        pol=policies[name]
                        w,length,kind=mc(k['event'],k['receive'],k['empirical'],pol,*trans[:3],trans[3],p.E0,beta,gamma,restrict,init,uniforms)
                        v=evaluated[(env,name)]
                        analytic=v[init[:,1],init[:,0],init[:,2],init[:,3]].mean();se=w.std(ddof=1)/np.sqrt(n)
                        cens=kind<0
                        if not cens.any() and abs(w.mean()-analytic)>4*se+1e-5:raise ArithmeticError('MC analytic mismatch')
                        mcs.append(dict(environment=env,policy=name,seed=seed,n=n,analytic=analytic,win_lower=w.mean(),win_upper=(w+cens).mean(),se=se,censored=int(cens.sum()),mean_strokes=length.mean(),capacity_win_A=float((kind==2).mean()),capacity_loss_A=float((kind==3).mean()),natural_actor_win=float((kind==1).mean()),natural_actor_loss=float((kind==0).mean())))
                        archive[name]=w
                    for name,w in archive.items():
                        d=w-archive['empirical'];se=d.std(ddof=1)/np.sqrt(n)
                        paired.append(dict(environment=env,policy=name,seed=seed,difference=d.mean(),se=se,low95=d.mean()-1.96*se,high95=d.mean()+1.96*se))
            del uniforms
            # Predeclared sensitivity in common C environment; never chooses physiology by win rate.
            specs=[]
            for sm in protocol['scenario_capacity_multiples']:specs.append(('S0',sm,Parameters(p.E0,scales['Sunit']*sm,p.tau,p.floor)))
            for tau in protocol['scenario_tau_seconds']:specs.append(('tau',tau,Parameters(p.E0,p.S0,tau,p.floor)))
            for em in protocol['scenario_E0_quantile_multiples']:specs.append(('E0',em,Parameters(scales['Eunit']*em,p.S0,p.tau,p.floor)))
            specs.extend([('variant',v,Parameters(p.E0,p.S0,p.tau,p.floor,v)) for v in ['static','no_recovery','recovery']])
            for variable,x,pp in specs:
                tt=transitions(k,loads,pp,ne,ns,costs);vv,gg,dd=solve(k,tt,pp)
                ini=starts(f,pp,depth,ne,ns)
                sensitivity.append(dict(variable=variable,setting=x,value=start_value(vv,ini).mean(),policy_changed_fraction=float(np.mean(gg!=solutions['C_raw'][1])),residual=dd['residual']))
            for nss in [protocol['refined_short_grid_points']]:
                tt=transitions(k,loads,p,ne,nss,costs);vv,gg,dd=solve(k,tt,p)
                ini=starts(f,p,depth,ne,nss)
                sensitivity.append(dict(variable='short_grid_points',setting=nss,value=start_value(vv,ini).mean(),policy_changed_fraction=None,residual=dd['residual']))
            tt=transitions(k,loads,p,ne,ns,costs,donor_mode='mean');vv,gg,dd=solve(k,tt,p)
            sensitivity.append(dict(variable='donor_distribution',setting='mean',value=start_value(vv,initial).mean(),policy_changed_fraction=float(np.mean(gg!=solutions['C_raw'][1])),residual=dd['residual']))
            # Actual computed greedy C policy trace, with every alternative action value reconstructed.
            trace_policy(k,loads,p,ne,ns,trans,solutions['C_raw'],initial,out,protocol['seed'])
        pd.DataFrame(comparisons).to_csv(out/'policy_cross_evaluation.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(out/'bellman_checks.csv',index=False)
        # Resume must preserve completed CSV bytes, including float formatting.
        if not resume or depth==protocol['policy_history_depths'][0]:
            pd.DataFrame(mcs).to_csv(out/'policy_mc.csv',index=False)
            pd.DataFrame(paired).to_csv(out/'paired_policy_mc.csv',index=False)
            pd.DataFrame(sensitivity).to_csv(out/'policy_sensitivity.csv',index=False)
    write_json(out/'policy_contract.json',dict(parameters=p.__dict__,energy_grid_points=ne,short_grid_points=ns,
        history_depths=protocol['policy_history_depths'],full_history_empirical_prediction=True,
        state_dimensions='i,r,E_A,E_B,S_A,S_B',
        grid='piecewise bilinear per-player e and normalized s; 16 joint interpolation branches; capacity checked before interpolation',
        empirical_capacity_validation=False,target_control_identified=False,
        old_budget_CQL_comparison='BLOCKED: old budget terminal rule and unobserved target actions do not share kernel contract'))


def trace_policy(k,loads,p,ne,ns,trans,solution,initial,out,seed):
    v,g=solution;ids,wt,feasible,ev,sv=trans
    rng=np.random.default_rng(seed)
    traces=[];candidates=[]
    # Save an algorithmically chosen longest continuing trace among fixed first 50 starts.
    alltraces=[]
    for attempt in range(50):
        row=initial[attempt%len(initial)];i=row['state'];r=row['role'];qa=int(rng.choice(row['ia'],p=row['wa']));qb=int(rng.choice(row['ib'],p=row['wb']))
        rows=[];cs=[]
        for step in range(100):
            z=i%16;qh=qa if r==0 else qb;qr=qb if r==0 else qa
            av=[]
            for a in range(len(k['shots'])):
                if not k['support'][i,a]:av.append(-np.inf);continue
                L,W,C=k['event'][i,a];value=W if r==0 else L
                for j in range(16):
                    nxt=(i*16+j)%len(k['event']);prob=C*k['receive'][i,a,j]/3
                    for d in range(3):
                        if not feasible[z,a,j,d,qr]:value+=prob*(r==0);continue
                        for h in range(4):
                            for rr in range(4):
                                ih=ids[0,z,a,j,d,qh,h];ir=ids[1,z,a,j,d,qr,rr]
                                value+=prob*wt[0,z,a,j,d,qh,h]*wt[1,z,a,j,d,qr,rr]*(v[1-r,nxt,ih,ir] if r==0 else v[1-r,nxt,ir,ih])
                av.append(value)
            a=int(g[i,qa,qb]) if r==0 else int(rng.choice(len(k['shots']),p=k['empirical'][i]))
            L,W,C=k['event'][i,a];u=rng.random();j=int(rng.choice(16,p=k['receive'][i,a]));d=int(rng.integers(3))
            lh,lr,bh,br,dt=loads[z,a,j,d]
            kind='natural_loss' if u<L else 'natural_win' if u<L+W else 'capacity_failure' if not feasible[z,a,j,d,qr] else 'continue'
            rows.append(dict(step=step+1,state=i,role='AB'[r],shot=k['shots'][a],next_zone=j+1,
                E_A=ev[qa],E_B=ev[qb],S_A=sv[qa],S_B=sv[qb],cL_H=lh,cL_R=lr,cS_H=bh,cS_R=br,dt=dt,
                receiver_margin=sv[qr]-br,natural_W=W,bellman_value=v[r,i,qa,qb],outcome=kind,
                interpretation='computed grid-policy scenario; terminal unexecuted cost is a demand, not actual expense'))
            cs.extend(dict(step=step+1,shot=k['shots'][aa],value=vv,supported=bool(k['support'][i,aa])) for aa,vv in enumerate(av) if np.isfinite(vv))
            if kind!='continue':break
            ih=int(rng.choice(ids[0,z,a,j,d,qh],p=wt[0,z,a,j,d,qh]));ir=int(rng.choice(ids[1,z,a,j,d,qr],p=wt[1,z,a,j,d,qr]))
            qa=ih if r==0 else ir;qb=ir if r==0 else ih;i=(i*16+j)%len(k['event']);r=1-r
        alltraces.append((rows,cs))
    rows,cs=max(alltraces,key=lambda x:len(x[0]))
    pd.DataFrame(rows).to_csv(out/'computed_buildup_trace.csv',index=False)
    pd.DataFrame(cs).to_csv(out/'computed_buildup_alternatives.csv',index=False)
