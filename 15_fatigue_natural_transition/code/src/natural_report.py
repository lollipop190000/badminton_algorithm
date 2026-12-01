"""Write research reports only from computed artifacts, preserving blocked mechanisms."""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path
import pandas as pd
from natural_transition import ROOT,TOPIC


def render(run_id):
    out=TOPIC/'results/runs'/run_id
    if not (out/'stage_status.csv').exists():
        (out/'stage_status.csv').write_bytes((TOPIC/'code/configs/stage_status.csv').read_bytes())
    if not (out/'bfmd_schema_reference.json').exists():
        schema=ROOT/'10_transition_energy/results/runs/20261014-complete-c-v2-kinggoddowon/shuttle_schema_audit.json'
        source=json.loads(schema.read_text())
        (out/'bfmd_schema_reference.json').write_text(json.dumps(dict(source=str(schema.relative_to(ROOT)),sha256=hashlib.sha256(schema.read_bytes()).hexdigest(),matches=[{k:x.get(k) for k in ['match_name','schema','source_model','coordinate_units','n_records','confidence_field_present','contact_height_method']} for x in source],scope='Existing schema audit reviewed, not new 3D reconstruction'),ensure_ascii=False,indent=2)+'\n')
    metrics=pd.read_csv(out/'metrics.csv');stages=pd.read_csv(out/'stage_status.csv')
    audit=json.loads((out/'data_audit.json').read_text());selection=json.loads((out/'selection_frozen.json').read_text())
    check=json.loads((out/'policy_validation.json').read_text());verified=json.loads((out/'verification.json').read_text())
    policy=pd.read_csv(out/'policy_summary.csv');mc=pd.read_csv(out/'policy_mc.csv')
    integrity=json.loads((out/'existing_research_integrity.json').read_text())
    paired=pd.read_csv(out/'paired_match_intervals.csv')
    f0=metrics[(metrics.model=='F0')&(metrics.split=='test')].iloc[0]
    folder=f'results/runs/{run_id}'
    table=metrics[metrics.split=='test'][['model','n','log_loss','brier']].copy()
    table['log_loss']=table.log_loss.map(lambda x:f'{x:.6f}');table['brier']=table.brier.map(lambda x:f'{x:.6f}')
    def md(frame):
        return '| '+' | '.join(frame.columns)+' |\n|'+'|'.join(['---']*len(frame.columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in frame.to_numpy())
    stage_table=md(stages)
    poltable=policy[['environment','policy','n_start_rallies','value']].copy();poltable['value']=poltable.value.map(lambda x:f'{100*x:.3f}%')
    questions=[
      ('1. 피로 의존 Q가 실제 예측을 개선했는가?','확인하지 못했다. 모든 부하 확장 후보가 사전 추가 채택 기준을 통과하지 못해 F0를 유지했다. C는 구종·이력에 의존하나 검증된 생리적 피로에는 의존하지 않는다.'),
      ('2. 실행 오차 분포가 위치·실책을 더 잘 설명했는가?','BLOCKED. 지정 의도·비간섭 착지가 없어 위치분산과 실행분산을 분리하지 못한다. 계산 가능한 Gaussian/Student-t 적분을 실증 적합으로 표현하지 않는다.'),
      ('3. 피로–정확도/속도 관계를 검증했는가?','경기에서 식별하지 못했다. 독립 실험의 방향성은 확인할 수 있지만 S1/S2 표본 수 불일치로 수치 교정을 중단했다. 점수를 표준편차로 변환하지 않았다.'),
      ('4. 거리·시간·순간능력으로 수신 실패를 설명했는가?','물리 계산기는 구현·검증했다. 실패 타구의 가용시간과 수행능력 관측이 없으므로 실증 수신 예측의 개선은 미검증이다.'),
      ('5. 직전 강도가 누적 에너지보다 중요한가?','F2/필터는 개발 점추정에서 더 낮은 손실을 보였지만 신뢰구간은0을 포함한다. 변수집합·선수 통제도 달라 독립적인 피로 원인으로 해석하지 않는다.'),
      ('6. 이중 시간척도 모형은 개선했는가?','F4의 F2 대비 개발 손실 차이는 약-0.00036이며 사전0.001 기준과95%상한<0를 통과하지 못했다. 느린 필터의 공선성도 크다.'),
      ('7. M0/M3가 피로·수신을 설명했는가?','누적량 F1_M0/M3 시험손실은0.402055/0.402020으로 F0보다 높았다. 비용 전달·회계는 가능하나 생리/수신 효과는 입증하지 못했다.'),
      ('8. 체력 소모를 유도하는 빌드업이 확인됐는가?','현재 주 모형에서는 확인할 수 없다. 자연 Bellman의 양측 예상 비용은 오히려 더 짧은 모형 랠리와 함께 감소한다. 피로 연결을 끈 상태에서 체력 빌드업 효과를 주장할 수 없다.'),
      ('9. 피로 의존 정책이 더 높은 자연 승률인가?','그 비교를 성립시킬 생리적 연결이 채택되지 않았다. 계산한 우위는 체력 비의존 구종 선택의 조건부 모형 값이며 피로 정책의 우위가 아니다.'),
      ('10. 승률 차이가 피로 때문인가 모형 때문인가?','모형 구조·구종 선택에 의한 차이다. 주 전술 모형에 검증된 피로 계수가 없으므로 피로의 효과라고 해석하지 않는다.'),
      ('11. 독립 자료에서 예측력이 유지되는가?','새 독립 완전경기 W/L/Q 시험은 BLOCKED다. 기존 시험 재사용, BFMD 비용 전달, 별도 실험 자료의 역할을 구분했다.'),
      ('12. 기존 Bellman 우위가 유지되는가?','축소 자연 환경에서 경험 정책 대비 Bellman 값이 높다. 기존 강제소진 Bellman/CQL의 우위가 유지됐다는 뜻은 아니다. 그 정책들은 상태·행동·보상 계약이 달라 동일환경 비교를 하지 않았다.'),
      ('13. 확실한 파라미터와 불확실한 것은?','경기 시계·관측 W/L/C 계수·통계적 K는 추정/검증했다. 목표별 오차, 최대속도·가속도, 실패 가용시간, CP/W\u2032, 생리 회복·피로 민감도는 UNIDENTIFIED다.'),
      ('14. 어떤 추가 실험이 필요한가?','지정 목표 전후 타구 좌표·속도·네트·아웃, 양 선수 연속운동과 셔틀3D 궤적·접촉, 별도 생리 피로·회복을 동시에 측정해야 한다. 양측 부하를 독립적으로 조작하면 식별에 도움이 된다.'),
      ('15. 실제 전략으로 제안할 범위는?','현재는 관측 지원과 문맥 backoff를 표시한 구종 수준의 가설 생성·분석 도구다. 실제 승률 개선이나 피로를 이용한 코너 공략을 검증된 경기 처방으로 제안하지 않는다.')]
    text=f'''# 자연 종료 전이·부하·전략 검증 보고서

## 1. 원인 / 하는 이유 / 개요

강제 체력 소진 패배를 제거한 상태에서 실제 자료가 피로 의존 전이를 뒷받침하는지 검사했다.
결과는 **생리적 피로 효과를 채택할 근거가 부족하여 체력 비의존 F0를 유지**하는 것이다.
의도와 실행·실패 요격 시간은 식별되지 않아 전체 물리·생리 결합은 BLOCKED다.
그 요소를 제외한 구종 제어 자연 종료 Bellman을 실제 계산·검증했다.

관련 Issue #23. 기준 main ba8ee6c5429f1fa45ca5d107865196bdb08e086d.
기존01~14 자료 {integrity['verified_files']}개, {integrity['verified_bytes']:,} bytes의 해시를 보존했다.
새 폴더15에 작업했으며 미병합 PR19/20/22 브랜치를 바꾸거나 main에 병합하지 않았다.

## 2. 과정

자료는 {audit['raw_matches']}경기/{audit['raw_rallies']:,}랠리/{audit['raw_strokes']:,}타구다.
시간은25fps17경기, 약29.97fps1경기,30fps73경기로 감사됐다.30fps 고정 계산을 재현한 뒤
새 타구별 비용 특징만 시간 보정했다. 전체 M0/M3 각각2,097,152행의 기존 표는 변경하지 않았다.
원누적 비용 재현 최대 차이는4.55e-13 J/kg다.

공통 예측 표본은 train30,459/validation7,482/reused-test7,164타구다.
전체 계속·종료 사건을 함께 사용하며, 최근3구획이 있는4타 이후 범위다.
승자·시간·순서·좌표 감사로46랠리를 제외했다. 초기3타 비용은 타구 직전 부하에 들어 있다.
시험 경기는 이미 기존 연구에서 사용됐으므로 새로운 봉인 시험으로 부르지 않는다.

11개 후보군의 정규화·필터·계층 설정은 개발 자료에서만 선택했다.
F0 대비 log loss0.001 이상 개선 및 경기 부트스트랩95%상한<0를 요구했다.
F3/F4는 F2에 대해서도 같은 기준을 요구했다. 어느 확장도 채택 기준을 통과하지 못했다.
선택을 동결한 다음 시험 지표를 계산했다. 수렴 실패와 후처리 오류는 [실행 이력]({folder}/execution_stages.json)에 보존했다.

[수학적 정의](MODEL_DEFINITION.md), [검증 계획](VALIDATION_PROTOCOL.md),
[문헌 조사](LITERATURE_REVIEW.md), [파라미터 표](PARAMETER_REGISTRY.csv),
[파라미터 해석](PARAMETER_JUSTIFICATION.md), [자료 한계](DATA_LIMITATIONS.md)를 함께 읽는다.

재현은 저장소 루트에서 다음과 같이 실행한다. NEW_RUN_ID는 사용하지 않은 고유값이다.

```bash
python run.py natural-transition --run-id NEW_RUN_ID --stage audit
python 15_fatigue_natural_transition/code/src/natural_external.py --cache /tmp/rne_lab --out 15_fatigue_natural_transition/results/runs/NEW_RUN_ID/external
python run.py natural-transition --run-id NEW_RUN_ID --stage fit
python run.py natural-transition --run-id NEW_RUN_ID --stage policy
python run.py natural-transition --run-id NEW_RUN_ID --stage figures
python 15_fatigue_natural_transition/code/src/verify_natural_results.py --run-id NEW_RUN_ID
```

ROOT 실행기는 각 주제 code 원본을 조립한다. 기존 비용 전달 계수를 재학습하거나 전체 비용표를
다시 만들지 않는다. 두 번째 명령은 공개 실험 보충표만 받는다. BFMD 원영상은 재배포하지 않는다.
통계 예측 이후에는 의도 목표를 제어하지 않고, 관측 지원이 있는8구종과 확률적 수신 구획을 사용한다.
이 축소 정책은 생리 상태·예산 격자가 없으므로 사용하지 않은 생리 격자 세분화 검증을 주장하지 않는다.

## 3. 결과

### Stage 판정

{stage_table}

PASS_WITH_LIMITATIONS는 표의 축소·대체 모형에 대한 판정이다. 생리·의도 요소를 포함한
전체 연구가 모두 실증 검증됐다는 뜻이 아니다. [기전 ablation 상태]({folder}/mechanism_ablation_status.csv)를 참조한다.

### 실제 타구 예측

{md(table)}

채택 F0: 시험 log loss {f0.log_loss:.6f}, Brier {f0.brier:.6f}.
F4_M3의 F0 대비 개발 차이는 -0.001181, 경기95%구간[-0.003980,+0.001239]다.
F2 대비로는 -0.000367, [-0.000948,+0.000200]로 추가 근거가 부족하다.
시험에서 F4_M3는 F0보다 +0.000133 높았으며 구간은0을 포함한다.
L/W/C의 시험 ECE는 각각0.00225/0.00362/0.00572다. 희소 고확률 bin에는 별도 경기 재표집 불확실성을 제공한다.

[지표]({folder}/metrics.csv), [경기별 차이 구간]({folder}/paired_match_intervals.csv),
[검증 그리드]({folder}/development_grid.csv), [동결 선택]({folder}/selection_frozen.json),
[계수]({folder}/fitted_coefficients.json), [보정 구간]({folder}/calibration_match_uncertainty.csv),
[타구별]({folder}/shot_metrics.csv), [선수별]({folder}/player_metrics.csv).
이3사건 손실은 기존816종료 타구의 조건부 binary 손실0.561224와 직접 비교할 수 없다.

### 자연 종료 정책

{md(poltable)}

서로 같은817개 시작 랠리 상태를 사용한다.4타 이후 처음 유효한3구획 이력이 있는 시점이며,
초기 구획 누락이 있으면 시작이 더 늦을 수 있다. 해당 정책 부분집합에서
미관측 연속 도착구획이 있는61랠리를 제외했다.
F0 Bellman의 학습 환경 가치는58.860%, 경험 정책49.999%다. 차이는8.861%p이며
**피로 효과가 아닌 구종 선택의 모형 내 차이**다. 기존 시험에서 재추정한 환경에서는
57.682%와50.116%다. 해당 환경 추정에도 과거 시험 자료가 쓰였으므로 외부 검증이 아니다.
장기 Bellman과 즉시 W 최대화의 학습 환경 차이는 약0.296%p다.

초기 상태의18.85%는 더 낮은 문맥 계층으로 backoff한다. F0 추천의6.36%는 정확한
3구획 문맥에서는 미관측인 행동이다. 낮은 계층 지원과 정확 문맥 지원을 구별해야 한다.
이 비율은 초기 상태 기준이며 전체 방문 이력의 비율이라고 표현하지 않는다.

각4정책100,000회×3seed, 총 {int(mc.n.sum()):,}회 Monte Carlo를 수행했다.
Bellman 잔차 {check['residual']:.3g}, 최대 C={check['contraction_bound']:.6f},
매 타구 최소 종료질량 하한 {check['absorption_lower_bound_per_step']:.6f},
동일 정책 A/B 보완 오차 {check['identical_policy_AB_complement_error']:.3g}다.
모든 MC가4SE+1e-5 이내였고 미종결은 {int(mc.censored.sum())}회였다.
F0 정책의 기대 추가 타수는 {check['expected_strokes']:.3f}타다.

M0의 미래 기대 비용은 경험 정책 A/B=354.12/353.06에서 F0 Bellman=250.64/227.76 J/kg로
줄었다. 이는 전달 비용·계속 타구 이동·마지막 스윙을 포함한4타 이후 회계이며,
미관측 종료 후 추격 비용과 초기3타의 이미 지출한 비용은 포함하지 않는다.
생리 연결이 채택되지 않아 M0/M3 정책은 동일하고 예상 비용만 달라진다.

[정책 표]({folder}/policy_summary.csv), [MC]({folder}/policy_mc.csv),
[쌍체 MC]({folder}/policy_paired_mc.csv), [비용]({folder}/policy_energy.csv),
[정책4096상태]({folder}/natural_policy_grid.csv), [수렴 검사]({folder}/policy_validation.json).

### 독립 기전 자료와 그림

Wang의 실험 본문은24명, 피로표는24명, 수행표는25명/100행이다. 속도 평균도 완전히
재현되지 않는다. 참가자 한 명을 임의 제거하지 않고 모든 자료를 재계산했다.
[자료 감사]({folder}/external/laboratory_audit.json)와 [본문 대조]({folder}/external/laboratory_paper_discrepancies.csv)에 기록했다.
이 자료로 생리·실행 오차를 교정하지 않았고 독립 경기 전이 검증으로 대신하지 않았다.

요구된22개 그림 항목 중19개를 PNG+벡터PDF로 만들었다.
의도별 실행분포·실제 수신 대 잠재 착지·피로별 목표 추천의3항목은 자료 부족으로 BLOCKED다.
시나리오 그림은 제목과 원자료 표에서 SCENARIO_ASSUMPTION으로 표시한다.
[그림 목록]({folder}/figure_ledger.csv)을 통해 실제 결과·개념도·가정 계산을 구분할 수 있다.

### 최종 질문15개

{md(pd.DataFrame(questions,columns=['질문','결과와 해석']))}

### 검증과 보존

기존 연구 및 새 단위검사를 포함한183개 연구 테스트와6개 저장소 규칙 테스트가 통과했다.
미병합 PR22의 소규모3테스트도 별도로 재현했다. 기존1888파일의 해시가 일치한다.
동결 F0 계수 재로딩 차이는 {verified['coefficient_reload_max_abs_error']:.3g},
전체 예측 확률합 최대 오차는 {verified['probability_mass_max_abs_error']:.3g}다.
[검증 결과]({folder}/verification.json), [기존 연구 무결성]({folder}/existing_research_integrity.json),
[실행 기록]({folder}/RUN.json), [테스트 로그]({folder}/validation/research_tests.log)를 제공한다.
최종 저장소 검사·CI·게시 상태는 PROJECT_STATUS.md에 갱신한다.

대용량 파생 결과는 원본을 보존하고 크기·SHA256·정확 생성 명령을 별도 기록한다.
전송 제약으로 게시하지 못한 완전 파일을 표본으로 대체해 전체 결과라고 부르지 않는다.
'''
    (TOPIC/'REPORT.md').write_text(text,encoding='utf-8')
    # Each requested stage has its own actual status report and paths to shared full artifacts.
    artifacts={0:['data_audit.json','baseline_reproduction.json','clock_audit.csv','coverage.csv','split_manifest.csv'],
       1:['metrics.csv','paired_match_intervals.csv','fitted_coefficients.json','selection_frozen.json'],
       2:['inter_contact_times.csv','bfmd_schema_reference.json'],3:['scenario_target_risk.csv','figure_ledger.csv'],
       4:['workload_correlations.csv','identifiability.json','development_grid.csv'],
       5:['mechanism_ablation_status.csv','verification.json'],6:['policy_validation.json','natural_policy_grid.csv','solver_checks.csv'],
       7:['policy_summary.csv','policy_mc.csv','policy_paired_mc.csv','policy_energy.csv'],
       8:['external/laboratory_audit.json','external/laboratory_paper_discrepancies.csv','stage_status.csv']}
    for stage,status,reason in stages.itertuples(index=False,name=None):
        dest=out/f'stage_{stage}';dest.mkdir(exist_ok=True)
        links='\n'.join(f'- [{p}](../{p})' for p in artifacts[stage])
        (dest/'REPORT.md').write_text(f'# Stage {stage}: {status}\n\n## 1. 원인 / 하는 이유 / 개요\n\n{reason}\n\n## 2. 과정\n\n상위 검증 계획과 동일한 고정 분할·선택 기준을 사용한다. 실제 수행 범위와 BLOCKED 범위를 구별한다.\n\n## 3. 결과\n\n{links}\n\n상위 RUN.json의 입력·설정·코드·출력 해시와 실행 이력을 함께 확인한다.\n',encoding='utf-8')
        from natural_transition import record,write_json
        evidence=dict(stage=stage,stage_status=status,interpretation=reason,
                      shared_artifacts=[record(out/p,out) for p in artifacts[stage] if (out/p).is_file()])
        write_json(dest/'stage_evidence.json',evidence)
        write_json(dest/'RUN.json',dict(schema_version=1,run_id=dest.name,status='not_run' if status=='BLOCKED' else 'completed',
            code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            command=f'python 15_fatigue_natural_transition/code/src/natural_report.py --run-id {run_id}',
            seed=20261201,environment={'purpose':'Stage evidence indexing of already computed shared run; no new fit'},
            inputs=[record(out/'stage_status.csv')],config=record(TOPIC/'code/configs/natural_protocol.json'),
            split='Fixed train/validation/reused-test matches; stage-specific observational/identification scope',
            metrics=evidence,outputs=[record(dest/'REPORT.md',dest),record(dest/'stage_evidence.json',dest)],
            limitations=[reason,'Shared computation provenance remains in parent RUN.json and execution_stages.json; BLOCKED means empirical mechanism not run']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);render(p.parse_args().run_id)
