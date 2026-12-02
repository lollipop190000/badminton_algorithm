"""Complete the request audit using frozen fits and existing numerical solutions.

Only two previously missing controlled policy ablations require Bellman solves.
No candidate search, source-study computation, or preserved grid is repeated.
"""
from dataclasses import replace
import gc,json
import numpy as np
import pandas as pd
from . import ROOT,TOPIC,ENERGY,KEY,write_json
from .fitting import load
from .model import Parameters,DemandCDF,replay,probabilities,ceiling
from .numerics import load_solution,transition_cache,solve,save_solution,starts,queries,interpolate
from .analysis import stationary_A


def run(out):
    if (out/'request_completion_audit.json').exists():return
    # Bound parallel compilation/execution consistently with the main solver.
    from numba import set_num_threads, config as numba_config
    set_num_threads(min(6,numba_config.NUMBA_NUM_THREADS))
    f,k,d,dest,base=load(out)
    frozen=json.loads((out/'C_selection_frozen.json').read_text())
    p=Parameters(**frozen['choices']['long_short']['parameters'])
    cdf=DemandCDF(d['loads'],float(d['sigma']))
    mask=f.eligible.to_numpy()&f.action.ge(0).to_numpy()
    # Full per-stroke joint continuation probabilities, not only their sums.
    records=[];compat=[]
    def export(name,pr,q):
        use=f.loc[mask,KEY+['split','state','action']].copy()
        use['model']=name;use[['p_L','p_W','p_C']]=pr[mask]
        for j in range(16):use[f'Q_{j+1:02d}']=q[mask,j]
        if not np.allclose(pr[mask,0]+pr[mask,1]+q[mask].sum(1),1,atol=1e-10):
            raise ArithmeticError('Joint stroke probability mass')
        records.append(use)
        kk=k['event'][f.state[mask].to_numpy(int),f.action[mask].to_numpy(int)]
        q0=kk[:,2,None]*k['receive'][f.state[mask].to_numpy(int),f.action[mask].to_numpy(int)]
        tmp=use.copy();tmp['W0']=kk[:,1]
        for j in range(16):tmp[f'Q0_{j+1:02d}']=q0[:,j]
        # Same observed state/action distribution for old and replacement means.
        compat.append(tmp.groupby(['model','split','state','action']).agg(
            n=('p_W','size'),**{c:(c,'mean') for c in ['p_W','W0']+[f'Q_{j+1:02d}' for j in range(16)]+[f'Q0_{j+1:02d}' for j in range(16)]}).reset_index())
    st=f.state.clip(0,4095).to_numpy(int);act=f.action.clip(lower=0).to_numpy(int)
    export('A',base,base[:,2,None]*k['receive'][st,act])
    for variant,choice in frozen['choices'].items():
        _,S,_,_=replay(f,Parameters(**choice['parameters']))
        pr,q=probabilities(f,base,dest,cdf,S);export('C_replace_'+variant,pr,q)
    E,S,_,_=replay(f,p)
    pr,q=probabilities(f,base,k['receive'],cdf,S,'additive');export('C_additive',pr,q)
    pd.concat(records,ignore_index=True).to_parquet(out/'stroke_joint_probabilities.parquet',index=False,compression='zstd')
    pd.concat(compat,ignore_index=True).to_parquet(out/'state_action_probability_compatibility.parquet',index=False,compression='zstd')
    del records,compat,pr,q;gc.collect()

    sc=pd.read_csv(ENERGY/'shot_costs.csv').set_index('s').C_shot_J_per_kg.reindex(k['shots']).to_numpy()
    cfg=json.loads((TOPIC/'code/configs/capacity_terminal.json').read_text())
    initial=starts(f,p)
    dv,dq,eg,sg=load_solution(out,'combined_3x5')
    baseline_values,baseline_actions,baseline_q=queries(dv,dq,initial,p,eg,sg)
    baseline_gap=np.full(len(initial),np.nan)
    active=baseline_actions>=0
    ordered=np.sort(baseline_q[active],axis=1)
    baseline_gap[active]=ordered[:,-1]-ordered[:,-2]
    rows=[]
    for label,variant in [('constant_capacity_3x5','static'),('uncoupled_recovery_3x5','recovery')]:
        # Same E0/S0/tau, same resource nodes and quadrature as the saved 3x5.
        # These are controlled structural ablations, not newly selected models.
        p2=replace(p,variant=variant)
        if (out/(label+'_completed.json')).exists():
            v,q,ee,ss=load_solution(out,label);diag=json.loads((out/(label+'_completed.json')).read_text())
        else:
            tr=transition_cache(d['loads'],float(d['sigma']),p2,eg,sg,sc,3)
            v,q,diag=solve(k,dest,tr,2,out,label,cfg['bellman_tolerance'],initial=dv)
            save_solution(out,label,v,q,eg,sg,diag,p2,3)
            del tr;gc.collect()
        vals,acts,qs=queries(v,q,initial,p2,eg,sg)
        eligible=acts>=0
        rows.append(dict(model=label,value=float(vals.mean()),mean_abs_value_vs_dynamic=float(abs(vals-baseline_values).mean()),
            action_agreement=float((acts[eligible]==baseline_actions[eligible]).mean()),
            material_action_agreement=float((acts[eligible&(baseline_gap>.001)]==baseline_actions[eligible&(baseline_gap>.001)]).mean()),
            residual=diag['residual'],iterations=diag['iterations'],states=2*4096*(len(eg)*len(sg))**2,
            scope='controlled same-parameter same-grid optimal-policy comparison; physical starts retained; no refit'))
        pd.DataFrame(dict(row=[r['index'] for r in initial],value=vals,action=acts)).to_csv(out/(label+'_start_values.csv'),index=False)
        del v,q;gc.collect()
    pd.DataFrame(rows).to_csv(out/'controlled_policy_ablations.csv',index=False)
    del dv,dq;gc.collect()

    # Consecutive donor resolution differences on exactly the same resource grid.
    donor_rows=[];previous=None
    for nd,label in [(1,'combined_3x5_d1'),(3,'combined_3x5'),(5,'combined_3x5_d5'),(9,'combined_3x5_d9')]:
        q=pd.read_csv(out/(label+'_start_values.csv'))
        donor_rows.append(dict(donors=nd,mean_value=float(q.value.mean()),
            mean_abs_value_change=np.nan if previous is None else float(abs(q.value-previous.value).mean()),
            action_agreement=np.nan if previous is None else float(q.loc[q.action.ge(0),'action'].eq(previous.loc[q.action.ge(0),'action']).mean()),
            material_action_agreement=np.nan if previous is None else float(q.loc[baseline_gap>.001,'action'].eq(previous.loc[baseline_gap>.001,'action']).mean())))
        previous=q
    pd.DataFrame(donor_rows).to_csv(out/'donor_resolution_convergence.csv',index=False)

    # Quantify policy mechanisms from all 100 generated paths and the saved map.
    _,q,eg,sg=load_solution(out,'combined_4x9');_,aq,_=stationary_A(k)
    traces=pd.read_parquet(out/'generated_policy_traces.parquet')
    alternatives=[]
    for row in traces[traces.hitter.eq('A')].itertuples():
        state=int(row.state);z=state%16;E=np.array([row.E_A,row.E_B]);S=np.array([row.S_A,row.S_B])
        vals=interpolate(q[state],E,S,p,eg,sg)
        F=np.array([[np.interp(np.log(max(S[1],1e-300)),cdf.loggrid,cdf.cdf[z,a,j]) if S[1]>0 else 0 for j in range(16)] for a in range(8)])
        W=(1-k['event'][state,:,0])*np.sum(dest[state]*(1-F),axis=1)
        means=d['loads'][z].mean(2)
        for a in range(8):
            if k['support'][state,a]:
                alternatives.append(dict(trial=row.trial,stroke=row.stroke,state=state,shot=str(k['shots'][a]),
                    chosen=str(k['shots'][a])==row.shot,immediate_W=float(W[a]),Bellman_A=float(vals[a]),
                    expected_dt=float(np.sum(dest[state,a]*means[a,:,4])),
                    expected_own_cL=float(sc[a]+np.sum(dest[state,a]*means[a,:,0])),
                    expected_receiver_B=float(np.sum(dest[state,a]*means[a,:,3]))))
    al=pd.DataFrame(alternatives);al.to_parquet(out/'all_buildup_action_alternatives.parquet',index=False,compression='zstd')
    chosen=al[al.chosen].set_index(['trial','stroke'])
    maxw=al.groupby(['trial','stroke']).immediate_W.max()
    decisions=int(len(chosen));nonmyopic=int((chosen.immediate_W<maxw-1e-10).sum())
    maps=pd.read_csv(out/'resource_policy_map.csv');details=[]
    for row in maps.itertuples():
        state=int(row.state);a=int(np.where(k['shots']==row.shot)[0][0]);means=d['loads'][state%16,a].mean(1)
        vals=interpolate(q[state],np.ones(2)*p.E0,np.array([row.own_s,row.opponent_s])*p.S0,p,eg,sg)
        old=int(aq[state].argmax())
        details.append(dict(state=state,own_s=row.own_s,opponent_s=row.opponent_s,shot=row.shot,A_shot=row.A_shot,
            advantage_vs_A_action=float(vals[a]-vals[old]),expected_dt=float(np.sum(dest[state,a]*means[:,4])),
            expected_own_cL=float(sc[a]+np.sum(dest[state,a]*means[:,0])),expected_receiver_B=float(np.sum(dest[state,a]*means[:,3]))))
    details=pd.DataFrame(details).drop_duplicates(['state','own_s','opponent_s'])
    details.to_csv(out/'policy_mechanism_map.csv',index=False)
    details.sort_values('advantage_vs_A_action',ascending=False).head(20).to_csv(out/'largest_policy_differences.csv',index=False)
    counts=details.groupby(['own_s','opponent_s','shot']).size().rename('n').reset_index()
    counts.to_csv(out/'resource_conditioned_shot_counts.csv',index=False)
    generated=[]
    for trial,g in traces.groupby('trial'):
        last=g.iloc[-1]
        generated.append(dict(trial=int(trial),strokes=len(g),A_capacity_finish=bool(last.hitter=='A' and last.receiver_failure),
            opponent_S_decreased=float(g.S_B.iloc[0]-g.S_B.iloc[-1]),opponent_E_decreased=float(g.E_B.iloc[0]-g.E_B.iloc[-1])))
    generated=pd.DataFrame(generated);generated.to_csv(out/'buildup_path_summary.csv',index=False)
    write_json(out/'strategy_mechanism_summary.json',dict(
        generated_paths=int(len(generated)),A_decisions=decisions,choices_below_max_immediate_W=nonmyopic,
        multistroke_capacity_finishes_after_opponent_short_resource_drop=int((generated.A_capacity_finish&generated.strokes.ge(4)&generated.opponent_S_decreased.gt(0)).sum()),
        scope='computed policy behavior under the assumed model; selected examples do not establish physiological intent or real-game superiority'))
    # Preserve and quantify the tiny inherited swing/ceiling convention gap
    # instead of silently changing the frozen fits or saved 3x5 operator.
    from .model import advance
    E,S,_,ar=replay(f,p);h=ar[1];idx=np.arange(len(f))
    e=E[idx,h];ss=S[idx,h];shot=ar[4][idx,h];cl=ar[2][idx,h];bh=ar[3][idx,h];dt=ar[5]
    inherited=advance(np.maximum(0,e-shot),ss,cl,bh,dt,p)[1]
    cap=ceiling(np.maximum(0,e-shot-cl),p)
    ledger=cap-(cap-np.minimum(cap,np.maximum(0,ss-bh)))*np.exp(-dt/p.tau)
    diff=np.abs(inherited-ledger)[ar[-1]]
    write_json(out/'resource_update_order_audit.json',dict(
        n=int(len(diff)),affected_intervals=int((diff>1e-12).sum()),max_S_difference=float(diff.max()),
        mean_S_difference=float(diff.mean()),max_fraction_of_S0=float(diff.max()/p.S0),
        scope='one-step teacher-forced observed states; inherited Bellman advance clips S to post-swing ceiling before B; ledger/simulation clips after B; not a bound on long-horizon value error',
        frozen_fits_and_saved_operator_changed=False))
    stages={
        0:['stage0_audit.json','raw_field_audit_completed.json'],
        1:['estimated_stroke_demands.parquet','failed_return_demands.parquet','coordinate_terminal_extension.parquet','masked_endpoint_metrics.csv'],
        2:['terminal_probability_kernel.npz','joint_demand_kernel.npz','stroke_joint_probabilities.parquet'],
        3:['resource_trajectories.parquet','resource_update_order_audit.json'],
        4:['capacity_development_grid.csv','C_selection_frozen.json','selected_candidates.csv'],
        5:['failure_timing_by_rally.parquet','failure_timing_metrics.csv'],
        6:['predictive_metrics.csv','paired_match_intervals.csv','state_action_probability_compatibility.parquet'],
        7:['resource_occupancy.csv'],
        8:['combined_5x11_policy.npz','adaptive_3x7_policy.npz'],
        9:['accuracy_vs_finest.csv','visited_state_convergence.csv','finest_continuous_grid_mc.csv'],
        10:['combined_5x11_completed.json','stationary_A.npz'],
        11:['policy_cross_evaluation.csv','paired_mc_trials.parquet'],
        12:['all_buildup_action_alternatives.parquet','controlled_policy_ablations.csv','policy_mechanism_map.csv'],
        13:['sensitivity.csv','policy_sensitivity.csv','donor_resolution_convergence.csv']}
    coverage=[]
    for stage,names in stages.items():
        for name in names:coverage.append(dict(stage=stage,artifact=name,present=(out/name).exists(),status='COMPUTED_WITH_REPORTED_LIMITATIONS'))
    pd.DataFrame(coverage).to_csv(out/'request_stage_coverage.csv',index=False)
    if not all(row['present'] for row in coverage):raise FileNotFoundError('Missing required stage artifact')
    write_json(out/'request_completion_audit.json',dict(
        candidate_search_repeated=False,selection_sha256=__import__('hashlib').sha256((out/'C_selection_frozen.json').read_bytes()).hexdigest(),
        joint_probability_rows=int(mask.sum())*6,controlled_policy_ablations=2,donor_resolutions=[1,3,5,9],
        all_generated_path_alternatives=True,prior_studies_modified=False))


def augment_report(out):
    """Add explicit quantitative answers to the twelve strategy questions."""
    if not (out/'request_completion_audit.json').exists():return
    def table(frame):
        from .reporting import md
        return md(frame)
    ab=pd.read_csv(out/'controlled_policy_ablations.csv')
    donor=pd.read_csv(out/'donor_resolution_convergence.csv')
    maps=pd.read_csv(out/'policy_mechanism_map.csv')
    counts=pd.read_csv(out/'resource_conditioned_shot_counts.csv')
    mechanism=json.loads((out/'strategy_mechanism_summary.json').read_text())
    high=maps[maps.opponent_s.eq(1)].set_index(['state','own_s'])
    low=maps[maps.opponent_s.eq(.25)].set_index(['state','own_s']).reindex(high.index)
    switched=float(high.shot.ne(low.shot).mean())
    lowown=maps[maps.own_s.eq(.4)].set_index(['state','opponent_s'])
    highown=maps[maps.own_s.eq(1)].set_index(['state','opponent_s']).reindex(lowown.index)
    recovery_dt_change=float((lowown.expected_dt-highown.expected_dt).mean())
    opp_dt_change=float((low.expected_dt-high.expected_dt).mean())
    own_cost_change=float((lowown.expected_own_cL-highown.expected_own_cL).mean())
    opp_load_change=float((lowown.expected_receiver_B-highown.expected_receiver_B).mean())
    gap=pd.read_csv(out/'largest_policy_differences.csv')
    ordering=pd.read_csv(out/'equal_total_different_order.csv')
    vs=pd.read_csv(out/'visited_state_convergence.csv')
    material=vs.role.eq(0)&vs.material_gap.gt(.001)
    stable=float(vs.loc[material,'action_finest'].eq(vs.loc[material,'action_4x9']).mean())
    paired=pd.read_csv(out/'paired_policy_mc.csv')
    delta=paired[paired.environment.eq('C_replace')&paired.policy.eq('C_replace')&paired.reference.eq('immediate_W')]
    questions=[
        (1,'상대 체력이 충분할 때의 구종',f'own_s=1, opponent_s=1의 구종별 수를 아래 표에 제시합니다. {int(len(high))}개 state/own_s 조합을 사용했습니다.'),
        (2,'상대 체력 감소 시 구종 변화',f'opponent_s 1→0.25에서 정책 변경 비율 {switched:.4%}. 같은 이력/자기체력에서 비교했습니다.'),
        (3,'즉각 W보다 미래 가치 선택',f"생성100경로의 A 의사결정 {mechanism['A_decisions']}개 중 즉각 W 최대보다 작은 선택 {mechanism['choices_below_max_immediate_W']}개. 모든 대안은 all_buildup_action_alternatives.parquet에 있습니다."),
        (4,'자기 부족 시 시간 확보',f'own_s 1→0.4에서 선택 타구의 평균 dt 차이 {recovery_dt_change:+.6g}s. 부호는 모형 내 행동 변화이며 의도 또는 생리 기전을 입증하지 않습니다.'),
        (5,'상대 회복시간 단축',f'opponent_s 1→0.25에서 선택 타구 평균 dt 차이 {opp_dt_change:+.6g}s. 시간이 짧아져도 요구량 전달모형의 dt 의존성과 함께 해석해야 합니다.'),
        (6,'자기 보존과 상대 부하의 절충',f'own_s 1→0.4에서 평균 자기 장기비용 변화 {own_cost_change:+.6g}J/kg, 상대 B 변화 {opp_load_change:+.6g}등가m. 상태별 값도 보존했습니다.'),
        (7,'여러 타구 뒤 고요구량 마무리',f"100개 생성 경로 중 4타구 이상, 상대 S가 시작보다 낮아진 뒤 A 타구에서 용량 종료된 경로 {mechanism['multistroke_capacity_finishes_after_opponent_short_resource_drop']}개. 선택 경로의 전형성이나 실제 인과성은 주장하지 않습니다."),
        (8,'A와 차이가 큰 상태',f'같은 새 C 행동 가치에서 A의 선택 대비 이득 순 상위20개를 largest_policy_differences.csv에 저장했습니다. 최대 차이 {gap.advantage_vs_A_action.max():.6g}.'),
        (9,'일정 S와 회복 모형 정책',f'동일 E0/S0/tau, 동일3×5 격자의 constant_capacity_3x5 최적정책을 재선택 없이 계산했습니다. 동적 모형과의 선택 일치율 {ab.loc[ab.model.eq("constant_capacity_3x5"),"action_agreement"].iloc[0]:.4%}.'),
        (10,'같은 총비용의 순서 효과',f'실제 공동 donor 평균에서 만든 반대 순서의 최종 S 차이 {ordering.final_S.iloc[0]-ordering.final_S.iloc[1]:+.6g}. 이는 자원 산술 시나리오로 실제 전략 근거와 구별합니다.'),
        (11,'장기 E 연결의 필요성',f'같은 파라미터·격자의 uncoupled_recovery_3x5 정책 일치율 {ab.loc[ab.model.eq("uncoupled_recovery_3x5"),"action_agreement"].iloc[0]:.4%}. 시험 E=0 빈도 및 예측력과 함께 검토하며 생리학적 필요성은 미확인입니다.'),
        (12,'해상도 증가 후 결론 유지',f'실제 시험 방문 상태 중 가치격차>0.001인 A 상태의4×9/5×11 선택 일치율 {stable:.4%}. donor 수렴표와 연속 MC 오차를 함께 제시하며 실전 개선의 강건성은 미확인입니다.')]
    text='\n## 원 지시의 전략12질문에 대한 수치 답변\n\n'+table(pd.DataFrame(questions,columns=['번호','질문','계산 결과 및 범위']))
    text+='\n동일 파라미터·격자에서 기전을 바꾼 최적정책 비교입니다. 서로 다른 환경에서 계산한 평균 가치를 직접적인 정책 우열로 해석하지 않습니다.\n\n'+table(ab)
    text+='\n체력이 충분한 경우의 구종 분포:\n\n'+table(counts[counts.own_s.eq(1)&counts.opponent_s.eq(1)])
    text+='\n같은 C_replace 환경에서 Bellman 정책과 즉각 W 정책의 paired 비교:\n\n'+table(delta)
    text+='\n전체 생성100경로·대안 가치·상태별 기대비용·시간은 각각 generated_policy_traces.parquet, all_buildup_action_alternatives.parquet, policy_mechanism_map.csv로 보존했습니다.\n'
    p=TOPIC/'STRATEGY_ANALYSIS.md';p.write_text(p.read_text()+text)
    p=TOPIC/'GRID_CONVERGENCE.md';p.write_text(p.read_text()+'\n## 같은3×5 격자의 donor 해상도 변화\n\n'+table(donor)+'\n순차 차이는 동일 자원 격자에서 donor 수만 바꾼 비교입니다. 5×11 기준과의 비교와 구분합니다.\n')
    p=TOPIC/'MODEL_DEFINITION.md';p.write_text(p.read_text()+'\n평가 계약을 만족하는44,950타구×6모형의 전체 Q_01~Q_16, W/L/C를 stroke_joint_probabilities.parquet에, 동일 state/action의 기존 Q0와의 비교를 state_action_probability_compatibility.parquet에 저장했습니다. 각 행의 확률합을 검사했습니다.\n')
    order=json.loads((out/'resource_update_order_audit.json').read_text())
    p=TOPIC/'DATA_LIMITATIONS.md';p.write_text(p.read_text()+'\n계승한 스윙 후 상한 절단 순서의 작은 차이도 숨기지 않았습니다. 관측 재생의 타구자 갱신 '+str(order['n'])+'개 중 '+str(order['affected_intervals'])+'개에서 단일 단계 S 차이가 있고, 최대 '+str(order['max_S_difference'])+'등가m입니다. 이는 누적 가치오차 상한이 아닙니다. 원 동결 탐색과 보존된 연산자를 사후 교체하지 않았습니다. 상세: resource_update_order_audit.json.\n')
    p=TOPIC/'REPORT.md';p.write_text(p.read_text()+'\n원 지시의 전략12질문에 대한 수치 답변, 동일 격자·파라미터의 일정용량/장기연결제거 최적정책 비교, 타구별 전체 Q 및 생성100경로의 모든 대안 가치도 추가했습니다. [전략 상세](STRATEGY_ANALYSIS.md), [donor 수렴](GRID_CONVERGENCE.md).\n')
