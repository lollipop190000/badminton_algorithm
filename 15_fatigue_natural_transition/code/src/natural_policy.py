"""Natural absorption on 16^3 histories, with stochastic reception and shot-only control.

Observed endpoint zones are not interpreted as intended targets. All policy comparisons
below are conditional observational model calculations, never causal policy effects.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax

NSTATES = 4096
NEXT = (np.arange(NSTATES)[:,None] % 256) * 16 + np.arange(16)[None,:]


def _smoothed(count, parent, alpha):
    return (count + alpha * parent) / (count.sum(axis=-1,keepdims=True) + alpha)


def hierarchical_kernel(frame, alpha=50., min_support=5):
    shots=sorted(s for s in frame.shot_type_standardized.unique() if 'service' not in s)
    f=frame[frame.shot_type_standardized.isin(shots)].copy()
    shot=pd.Categorical(f.shot_type_standardized,categories=shots).codes
    state=f.state.to_numpy(int); y=f.event.to_numpy(int)
    if ((state<0)|(state>=NSTATES)).any():raise ValueError('16-zone histories required')
    z=f.shot_target_zone.to_numpy(int)-1
    dims=[1,16,256,4096]; prefixes=[np.zeros(len(f),int),state%16,state%256,state]
    event=[];receive=[];counts=[]
    for dim,prefix in zip(dims,prefixes):
        c=np.zeros((dim,len(shots),3));k=np.zeros((dim,len(shots),16))
        np.add.at(c,(prefix,shot,y),1.)
        valid=(y==2)&(z>=0)&(z<16)
        np.add.at(k,(prefix[valid],shot[valid],z[valid]),1.)
        event.append(c);receive.append(k);counts.append(c.sum(axis=-1))
    e=(event[0]+.5)/(event[0].sum(axis=-1,keepdims=True)+1.5)
    k=(receive[0]+.5)/(receive[0].sum(axis=-1,keepdims=True)+8.)
    shot_only=e.copy()
    for depth in range(1,4):
        e=_smoothed(event[depth],e[np.arange(dims[depth])%dims[depth-1]],alpha)
        k=_smoothed(receive[depth],k[np.arange(dims[depth])%dims[depth-1]],alpha)
    # Use the most detailed history with any supported action, sharing support across policies.
    support=np.zeros((NSTATES,len(shots)),bool);levels=np.zeros(NSTATES,int)
    pi=np.zeros_like(support,float)
    for state_id in range(NSTATES):
        for depth in range(3,-1,-1):
            c=counts[depth][state_id%dims[depth]]
            ok=c>=min_support
            if ok.any():
                levels[state_id]=depth;support[state_id]=ok;pi[state_id,ok]=c[ok]/c[ok].sum();break
        if not support[state_id].any():raise ValueError('No supported action even after global backoff')
    kernel=dict(shots=shots,event=e,receive=k,shot_only=shot_only,
                counts_exact=counts[-1],levels=levels,support=support)
    return kernel,pi,support,levels


def event_probabilities(frame,kernel,shot_only=False):
    mapping={s:i for i,s in enumerate(kernel['shots'])}
    actions=frame.shot_type_standardized.map(mapping).to_numpy()
    if pd.isna(actions).any():raise ValueError('Unexpected service or unseen shot in common mid-rally subset')
    actions=actions.astype(int)
    return kernel['shot_only'][0,actions] if shot_only else kernel['event'][frame.state.to_numpy(int),actions]


def f0_events(coefficients,shots):
    c=coefficients['F0']; cats=c['categories']
    state=np.arange(NSTATES)
    z=[state//256+1,(state//16)%16+1,state%16+1]
    n=len(shots)
    values=[np.tile(shots,NSTATES),*[np.repeat(a.astype(str),n) for a in z]]
    logits=np.tile(np.asarray(c['intercept']),(NSTATES*n,1))
    beta=np.asarray(c['coefficients']);offset=0
    for arr,levels in zip(values,cats):
        mapping={str(x):i for i,x in enumerate(levels)}
        idx=np.array([mapping.get(str(x),-1) for x in arr])
        valid=idx>=0
        logits[valid]+=beta[:,offset+idx[valid]].T
        offset+=len(levels)
    return softmax(logits,axis=1).reshape(NSTATES,n,3)


def solve(kernel,opponent,support,policy=None,tolerance=1e-10,max_iterations=10000,rewards=None):
    e,k=kernel['event'],kernel['receive']
    value=np.zeros((2,NSTATES))
    for iteration in range(max_iterations):
        new=np.empty_like(value);action_values=[]
        for r in range(2):
            win=e[:,:,1 if r==0 else 0] if rewards is None else rewards[r]
            q=win+e[:,:,2]*np.einsum('sak,sk->sa',k,value[1-r,NEXT])
            action_values.append(q)
            if r==0 and policy is None:new[r]=np.max(np.where(support,q,-np.inf),axis=1)
            else:
                pi=(policy if r==0 else opponent)
                new[r]=np.sum(pi*q,axis=1)
        error=float(abs(new-value).max());value=new
        if error<tolerance:break
    else:raise ArithmeticError('Natural Bellman did not converge')
    greedy=np.argmax(np.where(support,action_values[0],-np.inf),axis=1)
    chosen=np.eye(e.shape[1])[greedy] if policy is None else policy
    residual=[]
    for r,pi in [(0,chosen),(1,opponent)]:
        win=e[:,:,1 if r==0 else 0] if rewards is None else rewards[r]
        q=win+e[:,:,2]*np.einsum('sak,sk->sa',k,value[1-r,NEXT])
        residual.append(float(abs(value[r]-np.sum(pi*q,axis=1)).max()))
    return value,chosen,dict(iterations=iteration+1,residual=max(residual),contraction_bound=float(e[:,:,2].max()))


def simulate(kernel,policy,opponent,start_states,start_roles,seed,max_strokes):
    rng=np.random.default_rng(seed); n=len(start_states)
    state=start_states.copy();role=start_roles.copy();active=np.ones(n,bool)
    won=np.zeros(n,bool);length=np.zeros(n,int);terminal_kind=np.full(n,-1,int)
    actions_count=np.zeros((2,len(kernel['shots'])),int)
    for step in range(max_strokes):
        ix=np.flatnonzero(active)
        if not len(ix):break
        st,rr=state[ix],role[ix]
        pi=np.where(rr[:,None]==0,policy[st],opponent[st])
        u_action=rng.random(n)[ix] # common stream regardless of active-policy differences
        a=(u_action[:,None]>np.cumsum(pi,axis=1)).sum(axis=1).clip(max=pi.shape[1]-1)
        np.add.at(actions_count,(rr,a),1)
        probs=kernel['event'][st,a]
        u=rng.random(n)[ix]
        ev=(u[:,None]>np.cumsum(probs,axis=1)).sum(axis=1).clip(max=2)
        done=ev!=2
        won[ix[done]]=(ev[done]==1)==(rr[done]==0)
        terminal_kind[ix[done]]=ev[done]
        length[ix]+=1;active[ix[done]]=False
        c=~done
        # Consume a full-sized common draw at each step even for already absorbed runs.
        uz=rng.random(n)[ix]
        z=(uz[c,None]>np.cumsum(kernel['receive'][st[c],a[c]],axis=1)).sum(axis=1).clip(max=15)
        state[ix[c]]=NEXT[st[c],z];role[ix[c]]=1-rr[c]
    return dict(won=won,censored=active,length=length,terminal_kind=terminal_kind,actions=actions_count)


def expected_costs(kernel,policy,opponent,root):
    import pyarrow.parquet as pq
    energy=root/'11_integrated_transition_energy/results/runs/20261104-integrated-v2-kinggoddowon'
    values={}
    for mode in ('M0','M3'):
        table=pq.read_table(energy/f'C_{mode}_v2.parquet',columns=['i','r','s','player','next_zone','C_total_J_per_kg','C_shot_J_per_kg']).to_pandas()
        table=table[table.s.isin(kernel['shots'])]
        action=table.s.map({s:i for i,s in enumerate(kernel['shots'])}).to_numpy(int)
        costs=np.empty((2,2,NSTATES,len(kernel['shots']),16))
        # Frozen table parity r=0 means A-B-A history -> B strikes next.
        # Our fixed-reference role r=0 means A strikes now; convert explicitly.
        costs[1-table.r.to_numpy(int),table.player.map({'A':0,'B':1}).to_numpy(int),table.i.to_numpy(int),action,table.next_zone.to_numpy(int)-1]=table.C_total_J_per_kg.to_numpy()
        shot=pd.read_csv(energy/'shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(kernel['shots']).to_numpy()
        for player in (0,1):
            reward=np.empty((2,NSTATES,len(kernel['shots'])))
            for r in (0,1):
                # Continuing movement paid only on actual continuation; last swing still paid.
                # The frozen table already includes swing where appropriate.
                movement=costs[r,player]- (shot[None,:,None] if r==player else 0.)
                reward[r]=kernel['event'][:,:,2]*np.sum(kernel['receive']*movement,axis=2)+(shot[None,:] if r==player else 0.)
            v,_,diag=solve(kernel,opponent,kernel['support'],policy=policy,rewards=reward)
            values[(mode,player)]=v
    return values


def run_policy(frame,protocol,out):
    from natural_transition import ROOT,write_json
    if (out/'policy_summary.csv').exists():raise FileExistsError('Policy experiment already exists')
    f=frame[frame.analysis_eligible].copy()
    # Exact 16-zone histories cannot silently invent receptions for invalid recorded Z0.
    invalid=f.loc[f.event.eq(2)&~f.shot_target_zone.between(1,16),'rally_id'].unique()
    f=f[~f.rally_id.isin(invalid)].copy()
    train=f[f.split.eq('train')];test=f[f.split.eq('test')]
    selection=json.loads((out/'selection_frozen.json').read_text())
    alpha=selection['choices']['markov_backoff']['alpha']
    kernel,pi,support,levels=hierarchical_kernel(train,alpha,protocol['policy_support_minimum'])
    reduced_observational=kernel['event'].copy()
    coeff=json.loads((out/'fitted_coefficients.json').read_text())
    kernel['event']=f0_events(coeff,kernel['shots'])
    value,optimal,diag=solve(kernel,pi,support,tolerance=protocol['bellman_tolerance'])
    vh,ph,dh=solve({**kernel,'event':reduced_observational},pi,support,tolerance=protocol['bellman_tolerance'])
    immediate=np.argmax(np.where(support,kernel['event'][:,:,1],-np.inf),axis=1)
    policies={'empirical':pi,'F0_natural_Bellman':optimal,'hierarchical_natural_Bellman':ph,'immediate_W':np.eye(len(kernel['shots']))[immediate]}
    starts=test.groupby('rally_id',sort=False).head(1)
    if starts.empty:raise ValueError('No test starts')
    start=starts.state.to_numpy(int);roles=starts.hitter.map({'A':0,'B':1}).to_numpy(int)
    grid=pd.DataFrame(dict(state=np.arange(NSTATES),history_z1=np.arange(NSTATES)//256+1,history_z2=(np.arange(NSTATES)//16)%16+1,history_z3=np.arange(NSTATES)%16+1,
        recommended_shot=np.asarray(kernel['shots'])[optimal.argmax(axis=1)],support_level=levels,
        value_A_turn=value[0],value_B_turn=value[1]))
    grid.to_csv(out/'natural_policy_grid.csv',index=False)
    np.savez_compressed(out/'natural_kernel.npz',shots=np.asarray(kernel['shots']),event=kernel['event'],receive=kernel['receive'],support=support,empirical=pi,optimal=optimal)
    frozen_test,_,_,_=hierarchical_kernel(test,alpha,protocol['policy_support_minimum'])
    # Match action order between independently re-estimated evaluation kernel and frozen policy.
    if frozen_test['shots']!=kernel['shots']:raise ValueError('Evaluation shot vocabulary mismatch')
    rows=[];mc=[];action_rows=[];checks=[];rally_rows=[]
    for env_name,environment in [('train_F0',kernel),('reused_test_reestimated',frozen_test)]:
        for name,policy in policies.items():
            v,_,check=solve(environment,pi,support,policy=policy,tolerance=protocol['bellman_tolerance'])
            win=float(v[roles,start].mean())
            rows.append(dict(environment=env_name,policy=name,n_start_rallies=len(starts),value=win,
                 support_backoff_fraction=float(np.mean(levels[start]<3)),unobserved_action_fraction=float(np.mean(np.sum(policy[start]*(kernel['counts_exact'][start]==0),axis=1))),
                 physiological_fatigue=False,model_status='observational_reduced_F0'))
            checks.append(dict(environment=env_name,policy=name,**check))
    n=protocol['mc_samples']; samples=np.random.default_rng(protocol['seed']).integers(len(starts),size=n)
    mcstart=start[samples];mcroles=roles[samples]
    archives=[]
    for seed in protocol['mc_seeds']:
        for name,policy in policies.items():
            sim=simulate(kernel,policy,pi,mcstart,mcroles,seed,protocol['mc_safety_strokes'])
            w=sim['won'].astype(float);c=sim['censored']
            v,_,_=solve(kernel,pi,support,policy=policy)
            analytic=float(v[mcroles,mcstart].mean());se=float(w.std(ddof=1)/np.sqrt(n))
            error=abs(float(w.mean())-analytic)
            if not c.any() and error>4*se+1e-5:raise ArithmeticError('Monte Carlo/Bellman disagreement')
            mc.append(dict(policy=name,seed=seed,n=n,win_lower=float(w.mean()),win_upper=float((w+c).mean()),
                    censored=int(c.sum()),standard_error=se,analytic=analytic,error=error,mean_strokes=float(sim['length'].mean())))
            archives.append((seed,name,w,c))
            for role in range(2):
                for shot,count in zip(kernel['shots'],sim['actions'][role]):action_rows.append(dict(seed=seed,policy=name,role=role,shot=shot,n=count))
            if seed==protocol['mc_seeds'][0]:
                for length,count in zip(*np.unique(sim['length'],return_counts=True)):rally_rows.append(dict(policy=name,strokes=length,n=count))
    paired=[]
    for seed in protocol['mc_seeds']:
        base=next(w for s,name,w,c in archives if s==seed and name=='empirical')
        for s,name,w,c in archives:
            if s!=seed:continue
            d=w-base;se=float(d.std(ddof=1)/np.sqrt(n));delta=float(d.mean())
            paired.append(dict(seed=seed,policy=name,reference='empirical',difference=delta,standard_error=se,low95=delta-1.96*se,high95=delta+1.96*se))
    pd.DataFrame(paired).to_csv(out/'policy_paired_mc.csv',index=False)
    pd.DataFrame(mc).to_csv(out/'policy_mc.csv',index=False)
    pd.DataFrame(action_rows).to_csv(out/'policy_shot_distribution.csv',index=False)
    pd.DataFrame(rally_rows).to_csv(out/'simulated_length_distribution.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'solver_checks.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'policy_summary.csv',index=False)
    # Cost accounting uses unchanged full topic11 tables, never a budget boundary.
    costrows=[]
    for name,policy in policies.items():
        costs=expected_costs(kernel,policy,pi,ROOT)
        for (mode,player),values in costs.items():costrows.append(dict(policy=name,cost_model=mode,player='AB'[player],expected_J_per_kg=float(values[roles,start].mean()),interpretation='frozen transferred cost, not measured metabolism'))
    pd.DataFrame(costrows).to_csv(out/'policy_energy.csv',index=False)
    # Structural symmetry and independent fixed-policy linear iteration checks.
    vv,_,_=solve(kernel,pi,support,policy=pi)
    symmetry=float(abs(vv[0]+vv[1]-1).max())
    if symmetry>1e-8:raise ArithmeticError('A/B identity symmetry failed')
    length_reward=np.ones((2,NSTATES,len(kernel['shots'])))
    length_value,_,_=solve(kernel,pi,support,policy=optimal,rewards=length_reward)
    write_json(out/'policy_validation.json',dict(**diag,identical_policy_AB_complement_error=symmetry,
        absorption_lower_bound_per_step=float(1-kernel['event'][:,:,2].max()),
        expected_strokes=float(length_value[roles,start].mean()),
        no_exhaustion=True,energy_budget_state=False,control='shot type only; stochastic observed reception zones; target control blocked',
        model_contract='Predictive model selected separately; Bellman uses reduced state-only F0 and empirical reception K. No fatigue-optimal policy claim.',
        cost_tables='unchanged topic11 M0/M3; identical policies because validated physiological link is absent',
        CQL='BLOCKED: archived exhaustion/budget CQL is incompatible; not evaluated as a natural policy',
        max_steps='censored, never a win/loss assignment',policy_subset_excluded_rallies=len(invalid)))
