"""Build recovery provenance and answer the original research questions from files."""
from pathlib import Path
import sys,json,hashlib,subprocess,platform,importlib.metadata
import numpy as np
import pandas as pd
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'PUBLICATION_MANIFEST.json').exists())
sys.path.insert(0,str(ROOT/'16_recoverable_movement_capacity/code/src'))
from data_audit import TOPIC,write_json
from report import table
from capacity import Parameters,advance


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def finalize():
    out=TOPIC/'results/runs/20261202-capacity-v2';rec=TOPIC/'results/runs/20261202-recovery-verification'
    cfg=TOPIC/'code/configs/protocol.json';commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    protected=[]
    names=subprocess.check_output(['git','ls-tree','-r','--name-only','bd9bab2','--','16_recoverable_movement_capacity/results/runs/20261202-capacity-v2'],cwd=ROOT,text=True).splitlines()
    for name in names:
        if name.endswith(('policy_cross_evaluation.csv','bellman_checks.csv')):continue
        original=subprocess.check_output(['git','show','bd9bab2:'+name],cwd=ROOT)
        before=hashlib.sha256(original).hexdigest();current=sha(ROOT/name)
        protected.append(dict(path=name,sha256_before=before,sha256_now=current,unchanged=before==current))
    pd.DataFrame(protected).to_csv(rec/'preserved_results.csv',index=False)
    if not all(r['unchanged'] for r in protected):raise ArithmeticError('A recovered frozen result changed')
    sources=[p for p in (TOPIC/'code').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write_json(rec/'executed_code_snapshot.json',[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for p in sorted(sources)])
    env={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','pyarrow','matplotlib','numba','torch']}
    (rec/'environment.txt').write_text('\n'.join(f'{k}=={v}' for k,v in env.items())+'\n')
    write_json(rec/'recovery_status.json',dict(original_folder_recovered=True,original_commits=['6c7bbc5','5edb7ca'],recovered_uncommitted_commit='bd9bab2',remote_checkpoint='d188e8e528d3fe45fc659bdab132fed5d5737572',integration_commit='0895b6d',finalization_source_commit=commit,original_interpreter_environment='not recovered; current verification versions recorded separately',fitting_192_repeated=False,external_three_match_evaluation_repeated=False,full_history_A_C_D_bellman_repeated=False,preserved_files=len(protected),remaining_tasks=[],completed_with_limitations=['physiological identification blocked by data','causal policy effect not established','intended target and old-budget CQL compatibility unidentified']))
    # Add missing semantic fields to the retained computed scenario without changing its original rows.
    trace=pd.read_csv(out/'computed_buildup_trace.csv');sc=json.loads((out/'training_scales.json').read_text());p=Parameters(sc['Eunit']*5,sc['Sunit'],120)
    rows=[]
    for r in trace.to_dict('records'):
        row=r.copy();row['intended_target_zone']=None;row['observed_player_positions']=None
        for role in ['H','R']:
            person=r['role'] if role=='H' else ('B' if r['role']=='A' else 'A')
            e,s=r['E_'+person],r['S_'+person];en,sn,ok,margin=advance(e,s,r['cL_'+role],r['cS_'+role],r['dt'],p)
            row['continuous_S_after_'+role]=float(sn);row['continuous_recovery_'+role]=float(sn-max(0,s-r['cS_'+role]))
        row['scope']='Conditional continuous proxy; grid trace uses stochastic projection. H swing omitted from this auxiliary recovery-only decomposition. Terminal unexecuted demand is not actual expense.'
        rows.append(row)
    pd.DataFrame(rows).to_csv(rec/'buildup_trace_annotation.csv',index=False)
    m=pd.read_csv(out/'predictive_metrics.csv');full=pd.read_csv(out/'full_history_cross_e2_s3.csv');sens=pd.read_csv(rec/'supplementary_sensitivity.csv');mc=pd.read_csv(rec/'mc_verification.csv');order=pd.read_csv(out/'equal_total_different_order.csv');grid=pd.read_csv(out/'capacity_development_grid.csv')
    def val(e,pol):return full[full.environment.eq(e)&full.policy.eq(pol)].value.iloc[0]
    gain=val('C_raw','C_raw')-val('C_raw','immediate_W')
    arc=np.load(out/'policy_grid_depth1.npz');change=float((arc['C_raw_Bellman']!=arc['D1_scenario_Bellman']).mean())
    answers=[
    (1,'종료 라벨','C57,522 / L3,847 / U1,825 / M183 / X33. U는 피로 원인 양성이 아니다.'),
    (2,'실패 후보','ShuttleSet U1,825개; BFMD 수신 후보27개. 전문가 확인 피로 양성0개.'),
    (3,'사건 구분','네트·아웃·반칙과 승자 일치 L, 착지 득점 U, 판단 착오 M 및 결측·불일치 X를 구별했다. no-contact/forced/unforced는 확정하지 못했다.'),
    (4,'실패 요구량 복원','BFMD12경기1,053랠리의 수동 bounce964개, 착지 위치 proxy898개. 27후보의 reach0/.5/1m 가정81개 proxy를 계산했다. 모든 가능한 공중 요격 최소량은 NA다.'),
    (5,'수행량과 요구량','ShuttleSet B_hat는 성공 구간 수행량 전달 예측이다. 실패의 물리적 요구량과 동일하지 않다. BFMD actual_net_displacement와 landing_directed_distance를 별도 저장했다.'),
    (6,'성공 오판','동결 후보들의 시험 실제 성공9,030건에서 false infeasible0%. 큰 용량의 평탄한 해이며 실패 원인 예측의 증거가 아니다.'),
    (7,'실패 후보 부족 비율','물리적 요구량이 없으므로 실제 부족 비율은 식별 불가. 성공 donor 적분의 결과를 실제 실패율로 바꾸어 부르지 않는다.'),
    (8,'실패 시점 일치','정확/±1/±2타구 모두 NA. 실제 필요량과 피로 원인이 확인되지 않았다.'),
    (9,'너무 이른 부족','동결 후보에서 보존된 조기 성공 모순 사례0개. 한계 밖 실패를 잘 잡았다는 뜻은 아니다.'),
    (10,'일정 용량 대비 설명력','192후보 네 용량군의 최선 검증 NLL은 모두0.35883556. 일정 용량보다 우수하지 않았다.'),
    (11,'회복 효과','회복 없는 모형 대비 추가 예측력 채택 실패. 모의 자원 회복은 구현됐지만 실제 기전은 입증되지 않았다.'),
    (12,'장기 체력과 상한','Smax(E) 감소는 구조적 가정이다. 현재 경기 자료의 독립 효과는 미식별이다.'),
    (13,'파라미터 식별','E0/S0/tau 생리 추정 및 신뢰구간은 NA. long_short 격자 호환 범위 E0 약2253–11266 J/kg, S0 약131–261 등가m, tau30–300초는 신뢰구간이 아니다.'),
    (14,'문헌과 단위','Morton/Skiba/Dawson/Edel을 구조 참고로 사용했다. kL19.985는 Pugliese 두 값의 평균 파생값. 다른 종목 W′/PCr를 S나 E로 직접 환산하지 않았다.'),
    (15,'자연 승리와 부족 분리','baseline_capacity_nonidentification.csv의 관측 동등 보정군으로 비식별성을 보였다. C_raw의 원인 효과를 확정하지 않았다.'),
    (16,'A/B/C/D 예측','공통 시험7,143타구에서 A와 C가 동일. B 기존F1_M0와 D1은 A보다 시험손실이 크다. 아래 실제 지표를 참조한다.'),
    (17,'C 빌드업','고정 seed50개 시작 중 가장 긴 계산 사례를 별도 저장했다. 임의 수작업 전술이나 전형적인 실제 랠리로 부르지 않는다.'),
    (18,'동일 비용의 순서 효과',f"설명 시나리오의 최종 S: {order.groupby('sequence').tail(1)[['sequence','S_after']].to_dict('records')}. 실제 인과 승리 차이는 미검증이다."),
    (19,'연속 고강도 유도','C 조건부 최적 정책과 타구별 B/여유량을 계산했다. 성공 B 회귀의 dt 탄성이 양수라 더 짧은 시간이 더 큰 최소 요구량이라는 가설은 이 전달모형에서 확인할 수 없다.'),
    (20,'자기 회복 전술','opening_resource_recommendations.csv에서 초기 S 분율별 추천 분포를 질의했다. 인과적 회복 의도나 최적 의도 구획은 식별되지 않는다.'),
    (21,'D의 추천 변화',f'축소 이력1의 동일 격자 노드에서 C와 D1 추천 차이는 {change:.6%}. 모든 노드의 비가중 차이이며 실제 경기 빈도는 아니다. D의 실증 추가 효과는 채택되지 않았다.'),
    (22,'동일 환경 비교',f"전체 세 구획 C환경: C정책 {val('C_raw','C_raw'):.8f}, A정책 {val('C_raw','A'):.8f}, 경험정책 {val('C_raw','empirical'):.8f}. 성긴 자원 격자의 구조적 시나리오다."),
    (23,'즉각 득점 대비',f'C환경 C정책과 immediate_W의 가치 차이 {gain:.8f} ({gain*100:.4f}%p). 실제 승률 개선을 입증한 값이 아니다.'),
    (24,'임의 파라미터 의존','E0/S0/tau/회복 제거/상한 형태/강도 회복/B0.75–1.25/D beta/초기 S를 비교했다. 관측에서 허용된 생리 최적점을 정책승률로 고르지 않았다. 성분별 가감속 ablation은 ShuttleSet 개별 X 미식별로 차단했다.'),
    (25,'추가 자료','접촉·수신 원인의 전문가 라벨, 마지막 타격·착지·요격 프레임, 연속 위치·초기 속도·셔틀3D, 반복 이동·회복 실험, 사전 분리 새 경기와 개인 초기 상태가 필요하다.')]
    pd.DataFrame(answers,columns=['number','question','answer']).to_csv(rec/'research_questions.csv',index=False)
    text=['# 최종 연구 질문과 복구 결과','',table(pd.DataFrame(answers,columns=['번호','질문','실제 결과와 범위'])),'','## 실제 타구 예측','',table(m[m.split.eq('test')][['model','n','log_loss','brier']]),'','## 동일 환경 정책 비교','',table(full),'','## 추가 구조적 민감도','',table(sens),'','## Monte Carlo 검증','',f'{len(mc)}비교 × 각20,000회. 두 seed, 축소 이력1 및 전체 세 구획. 모두 4표준오차 기준 통과. 검열0개. 최대 오차 {mc.z_error.max():.4f}SE. 생리학 및 인과 검증과 구별한다.','','원래192후보·3경기 평가·전체 세 구획 Bellman 산출물을 보존했다. 누락된 이력2 비교, 그림, 보고서와 검증을 완료했다. 원 MC는 보존하고 독립 난수 stream·전체 세 구획 검증은 별도 run에 저장했다.']
    (TOPIC/'FINAL_ANSWERS.md').write_text('\n'.join(text)+'\n')
    # Historical RESUME remains available in its original commit; current file states exact next actions.
    (TOPIC/'RESUME.md').write_text('''# 현재 재개 지침

원 작업 폴더와6c7bbc5/5edb7ca, 미커밋 결과를 복구했다. 192후보 피팅, 추가3경기 평가,
전체 세 구획 A/C/D Bellman은 다시 실행하지 않았다. 원 결과 보존 해시는
results/runs/20261202-recovery-verification/preserved_results.csv에 있다.

1. results/runs/20261202-capacity-v2/verification.json과 policy_contract.json 확인.
2. results/runs/20261202-recovery-verification의 MC·민감도·테스트·RUN.json 확인.
3. publication.json과 PR #29의 실제 HEAD 및 CI 확인. 실패 항목만 수정·재검증.
4. figures.py/report.py/verify_results.py는 구현 및 실행 완료 상태다. FINAL_ANSWERS.md에25질문을 답했다.
5. 피팅 미식별·실패 시점 NA를 임의 수치로 채우지 않는다. 최종 데이터 제한은 유지한다.
6. 새 연구는 새 run ID에서 수행한다. 완료된 피팅·원 비용표·전체 격자를 재계산하지 않는다.
7. GitHub 게시 대상은 기존 research/recoverable-movement-capacity 및 PR #29다. 중복 PR·main 직접 병합 금지.

역사적 중단 체크포인트는 results/checkpoints/20261202-environment-interruption에 그대로 보존했다.
추가 검증만 재현: python run.py recoverable-capacity --run-id 20261202-capacity-v2 --stage verify
''')
    outputs=[rec/'mc_verification.csv',rec/'paired_mc_verification.csv',rec/'supplementary_sensitivity.csv',rec/'preserved_results.csv',rec/'research_questions.csv',rec/'executed_code_snapshot.json']
    write_json(rec/'RUN.json',dict(schema_version=1,run_id=rec.name,status='completed',code_commit=commit,command='python 16_recoverable_movement_capacity/code/scripts/verify_recovered_mc.py; python 16_recoverable_movement_capacity/code/scripts/complete_capacity_sensitivity.py; python 16_recoverable_movement_capacity/code/scripts/finalize_capacity_recovery.py',seed=20261202,environment=dict(python=platform.python_version(),dependencies=env,scope='current verification environment; original fit environment not reconstructed'),inputs=[dict(path=str(x.relative_to(ROOT)),sha256=sha(x)) for x in [out/'C_selection_frozen.json',out/'capacity_development_grid.csv',out/'full_history_cross_e2_s3.csv']],config=dict(path=str(cfg.relative_to(ROOT)),sha256=sha(cfg)),split='unchanged historical train/validation/test; no parameter selection in recovery',metrics=dict(MC='same-grid win probability, four-SE test',sensitivity='structural only'),outputs=[dict(path=x.name,sha256=sha(x)) for x in outputs],limitations='No identified physiological capacity, verified fatigue cause or causal policy gain. Full history uses coarse resources. Unsupported quantities remain NA.'))
    # Record the original calculation environment separately from post-recovery execution.
    run=json.loads((out/'RUN.json').read_text());run['environment']['scope']='current finalization environment; original fit process environment unavailable';run['recovery_record']='../20261202-recovery-verification/recovery_status.json';write_json(out/'RUN.json',run)
    print('Preserved',len(protected),'recovered result files; wrote 25 research answers and recovery metadata')


if __name__=='__main__':finalize()
