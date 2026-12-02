"""Source-access ledger and parameter classifications; no invented physiological calibration."""
import json
import pandas as pd
from data_audit import TOPIC,ROOT


REFERENCES=[
('R1','Morton 1996, A 3-parameter critical power model','https://pubmed.ncbi.nlm.nih.gov/8854981/','10.1080/00140139608964484','원논문 색인 초록, 전문 미확보','(P−CP)t=AWC; 순간 최대 일률과 남은 AWC의 관계. 소진 시 AWC 전부가0일 필요가 없다는 구조. E-S 선형 상한은 본 연구 가정이다.'),
('R2','Skiba et al. 2012, Modeling expenditure and reconstitution of work capacity above critical power','https://pubmed.ncbi.nlm.nih.gov/22382171/','10.1249/MSS.0b013e3182517a80','PubMed 초록, R4 공개 본문의 식5와 관련 논의','7명 사이클60초 고강도/30초 회복, 지수적 재충전과 회복 강도 차이. 이 실험의 W′ 기계적J를 B 등가m와 직접 결합하지 않는다.'),
('R3','Poole et al. 2016, Critical Power: An Important Fatigue Threshold in Exercise Physiology','https://pmc.ncbi.nlm.nih.gov/articles/PMC5070974/','10.1249/MSS.0000000000000939','검색 색인 본문·공개 논문 구조; 직접 PMC 재접속 challenge','CP와 W′를 통합 생리 반응으로 해석하며 W′를 PCr 저장량과 동일시하지 않는다. CP는W, W′는J로 측정 과제에 의존한다.'),
('R4','Chorley/Lamb 2020, The Application of Critical Power, W′, and Its Reconstitution','https://www.mdpi.com/2075-4663/8/9/123','10.3390/sports8090123','공개 출판사 본문 회복 절·식5 및 표','지수 회복 가정·회복 강도/기간·개인차와 모델 간 차이. 짧은 work/rest에서 단일 시간상수의 전용이 제한된다.'),
('R5','Vassallo et al., Exercise tolerance during flat over-ground intermittent running','https://link.springer.com/article/10.1007/s00421-019-04266-8','10.1007/s00421-019-04266-8','출판사 공개 전문 Methods/Results','남자9명,60초 운동/30초 강도별 회복. τ119±32,190±45,336±77초. 배드민턴 S의 직접 측정은 아니며 저강도 부분 회복의 구조적 범위 참고.'),
('R6','Edel et al. 2024, Metabolic profile in elite badminton match play and training drills','https://onlinelibrary.wiley.com/doi/full/10.1002/ejsc.12196','10.1002/ejsc.12196','출판사 공개 전문 Methods·Tables2/3','총16명, 경기 분석7명/드릴13명(일부 중복). 경기 랠리6.9±0.9초/휴식12.4±1.8초; 간헐식 PCr-La-O2 산정. 에너지 공급 기여율은 초기 저장량 비율이 아니다.'),
('R7','Faude et al. 2007, Physiological characteristics of badminton match play','https://pubmed.ncbi.nlm.nih.gov/17473928/','10.1007/s00421-007-0441-8','원논문 PubMed 초록; 전문 미확보','국제 선수12명 모의 경기의 호흡·심박·젖산과 간헐 구조. 평균 랠리/휴식 구조를 개별 실패 타구 비행시간으로 채우지 않는다.'),
('R8','Pugliese et al. 2025, Energy Cost of Badminton Footwork: A Novel Experimental Approach','https://pubmed.ncbi.nlm.nih.gov/40716493/','10.1123/ijspp.2024-0267','원논문 PubMed 초록, publisher 전문 미확보','남녀각7명 사전 지정 전력 풋워크/수동30초 회복.19.59/20.38 J/kg/m의 산술평균19.985가 기존 M0 benchmark다. 실제 저장 용량이나 CP 측정이 아니다.'),
('R9','Bogdanis et al. 1995, Recovery of power output and muscle metabolites following 30 s maximal sprint cycling','https://pubmed.ncbi.nlm.nih.gov/7714837/','10.1113/jphysiol.1995.sp020533','PubMed 원논문 초록; 전문 링크 확인','남자14명30초 스프린트,1.5/3/6분 회복. PCr와 일률·pH·ATP 회복이 서로 같지 않다. 수초 배드민턴 회복에 수치를 그대로 넣지 않는다.'),
('R10','Bogdanis et al. 1996, Contribution of phosphocreatine and aerobic metabolism during repeated sprint exercise','https://pubmed.ncbi.nlm.nih.gov/8964751/','','원논문 페이지 접근, 상세 수식 전문 미확보','반복 사이클 스프린트의 PCr/산화적 공급 구조. 직접 숫자 교정에 사용하지 않았다. 접근 범위를 전문 확보로 과장하지 않는다.'),
('R11','Dawson et al. 1997, Muscle phosphocreatine repletion following single and repeated short sprint efforts','https://pubmed.ncbi.nlm.nih.gov/9241025/','10.1111/j.1600-0838.1997.tb00141.x','원논문 PubMed 초록; 전문 미확보','1×6초 n7/5×6초 n8,30초 간격.10/30/180초 PCr는55/69/90% 및27/45/84%. 국소 지수시간이 구간별로 달라 단일 τ를 직접 측정했다고 볼 수 없다.'),
('R12','Girard et al. 2011, Repeated-sprint ability Part I','https://pubmed.ncbi.nlm.nih.gov/21780851/','10.2165/11590550-000000000-00000','PubMed 초록; 전문 미확보','10초 미만 스프린트와60초 미만 회복, 근육/신경 피로의 다중 기전. 모든 피로를 하나의 자원으로 생리학적으로 확정하지 않는다.'),
('R13','di Prampero et al. 2005, Sprint running: a new energetic approach','https://pubmed.ncbi.nlm.nih.gov/16000549/','10.1242/jeb.01700','원논문 초록·출판사 PDF 색인','남자 스프린터12명의30m 가속과 equivalent slope. 수평 가속 기반 대사 추정의 근거이나 급제동·런지의 전체 실측 에너지와 같지 않다.'),
('R14','di Prampero et al. 2015, Energy cost of sprint running and metabolic power','https://pubmed.ncbi.nlm.nih.gov/25549786/','10.1007/s00421-014-3086-4','원논문 PubMed 초록','가속/감속과 equivalent slope, P_sp=a v. 운동학 파생 추정량과 실제 총 대사·신경근 능력을 구별한다.'),
('R15','Brochhagen/Hoppe 2022, Metabolic Power in Team and Racquet Sports','https://link.springer.com/article/10.1186/s40798-022-00525-9','10.1186/s40798-022-00525-9','출판사 원문·검색 본문 Results/Discussion','다방향 활동의 tracking 기반 metabolic-power 타당성과 과소추정 문제. 기존 M3를 실측 대사 정답이나 최대 이동 능력이라고 부르지 않는다.'),
('R16','Hader et al. 2016, Metabolic Power Requirement of Change of Direction Speed','https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0149839','10.1371/journal.pone.0149839','출판사 공개 본문 Methods/Results','축구12명45/90도 방향 전환, 레이저/EMG. 제동 대사 추정과 근활성은 다르게 움직인다. 방향전환 총비용에 가감속을 다시 더하는 중복을 경계한다.'),
('R17','Cheng et al., Fatigue Affects Body Acceleration During Vertical Jumping and Agility Tasks','https://pmc.ncbi.nlm.nih.gov/articles/PMC11569694/','10.1177/19417381241245908','현 원논문 초록 및 이전15 전문 감사','청소년38명 점프/agility-T·L4-L5 IMU. 피로 후 모든 가속 지표가 일률적으로 낮아지지 않는다. 신체 IMU를 선수 최대가속도 감소율로 치환하지 않는다.'),
('R18','Lin et al. 2023, Neuromuscular fatigue and muscle damage after simulated singles badminton','https://pmc.ncbi.nlm.nih.gov/articles/PMC10192185/','10.1007/s00421-023-05148-w','이전15 전문 Methods/Results 감사 재사용','남자10명1시간 모의 경기와 경기 후 신경근 측정. 토크 변화/24시간 회복을 랠리 내 수초 최대 이동력으로 직접 환산하지 않는다.'),
('R19','Characteristics of split-step skills of the world’s top athletes in badminton','https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0316632','10.1371/journal.pone.0316632','출판사 공개 본문, 이전15 §2.6 감사','스플릿스텝 시작부터 발 이탈까지의 영상 정의와 방향/과제 조건이 있다. 약.25초를 모든 스트로크의 보편적 반응시간으로 쓰지 않는다.'),
('R20','Le Mansec et al. 2020, Impaired Performance of Smash Stroke Induced by Muscle Fatigue','https://pubmed.ncbi.nlm.nih.gov/30958057/','10.1123/ijspp.2018-0697','현 원논문 페이지·이전15 PubMed 초록 감사; 전문 미확보','17명 전후 스매시와 jump/lunge 피로. 속도·precision·실책의 차이는 직접 H 효과의 구조적 동기이며 감소율을 β나 실책률로 바로 변환하지 않는다.'),
('R21','Wang et al. 2026, Synergistic effects of physical-mental fatigue on badminton forehand smash','https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0337467','10.1371/journal.pone.0337467','현 출판사 전문·공개 S1/S2 재다운로드/재계산','논문24명, 수행표25명/100행 불일치와 평균 차이가 재확인됐다. 공개 파일 SHA도 이전과 같다. 삭제해 맞추지 않고 β의 정량 교정은 BLOCKED다.'),
('R22','Cohen et al. 2015, The physics of badminton','https://doi.org/10.1088/1367-2630/17/6/063001','10.1088/1367-2630/17/6/063001','현 출판사 색인·이전15 저자기관 전문 감사','이차 항력과 초기조건 의존 궤적. 단일 카메라2D 위치/착지 프레임만으로 신뢰할 유일3D 최소 요격 요구량을 주지 않는다.'),
('R23','Vial et al. 2020, Does an opponent affect object projection accuracy in elite athletes?','https://doi.org/10.1177/1747954120915670','10.1177/1747954120915670','이전15 출판사 초록 감사; 전문 미확보','실제 상대 요격과 비간섭 잠재 착지의 차이. 수신 위치를 의도 목표/잠재 착지로 치환하지 않는다.'),
('R24','Chan et al., A Markov process approach to untangling intention versus execution in tennis','https://arxiv.org/abs/2110.01527','','이전15 공개 전문 §4.1.3/Algorithm1 감사 재사용','잠재 의도와 실행 분리. 본 연구는 Gaussian 실행 오차를 필수 구현하지 않고, 관측 구획을 의도 행동으로 해석하지 않는다.'),
('R25','Wang et al. 2023, ShuttleSet','https://arxiv.org/abs/2306.04948','','현 원논문 초록·공식 pinned CSV248개 중 해당 source 전수 감사','주석 타구·위치·18구종. 원논문 표본과 현 고정 release 처리 부분집합의 분모를 구별한다. lose_reason 원문을 전수 대조한다.'),
('R26','Benchmarking Stroke Forecasting with Stroke-Level Badminton Dataset (ShuttleSet22)','https://arxiv.org/html/2306.15664v3','','현 공개 전문·pinned 원본 set CSV 전수 감사','challenge의 forecasting split과 현 full-match 분석 split은 다른 단위다. 일부 prefix/last-shot 자료만으로 완전 경기 실패 궤적을 관측했다고 하지 않는다.'),
('R27','BFMD dataset','https://ning-d.github.io/BFMD-Dataset/','','공식 페이지·원본72파일 신규 다운로드·12경기 terminal timeline/track 감사','2025년19경기 중 단식12경기. bounce/net_hit 시간·2D player/shuttle·점수를 읽었다. 자동 추적과 설명이 피로 원인 정답은 아니다. 비용 개발과 중복된 자료다.'),
('R28','TrackNetV3 official repository','https://github.com/qaz812345/TrackNetV3','','공식 문서, 기존 BFMD source_model=tracknet 원본 확인','프레임 추적 도구이며 임상적/생리적 실패 원인이나 유일3D 요구량을 제공하지 않는다. 새 전문가 접촉 라벨로 바꾸지 않는다.'),
('R29','Semiparametric accelerated failure time models with partly interval censoring','https://pmc.ncbi.nlm.nih.gov/articles/PMC13487988/','','원논문 검색 본문 likelihood 절 확인; 직접 전문 재접속 제한','구간 검열은 S(L)−S(R) 확률질량이다. 타수±범위를 임의 생성하지 않는다. 실제 물리적 요구량 구간을 관측하지 않은 경우 NA를 유지한다.'),
('R30','Galeano et al. 2022, Using Markov chains to identify player performance in badminton','https://doi.org/10.1016/j.chaos.2022.112828','10.1016/j.chaos.2022.112828','사용자 제공9977105.pdf 전문 텍스트 및 기존 구현','세 타구 위치 패턴과 흡수 EPV. 이 저장소의 수신 구획과 원논문 선수 위치 패턴이 완전히 같은 관측변수는 아니다.')]


def write(out):
    columns=['id','reference','url','doi','access','use_and_limits']
    d=pd.DataFrame(REFERENCES,columns=columns);d.to_csv(out/'literature_access_ledger.csv',index=False)
    lines=['# 문헌과 실제 접근 범위','', '확인일2026-12-02. “이전15 감사”는 현재 원문 전문을 새로 확보했다는 뜻이 아니다. 원문·초록·공식 데이터·접근 실패를 구별한다. 숫자를 임의 피로 계수에 끼워 맞추지 않는다.','', '| ID | 문헌 | 실제 접근 | 채택·한계 |','|---|---|---|---|']
    for i,title,url,doi,access,note in REFERENCES:lines.append(f'| {i} | [{title}]({url}) | {access} | {note} |')
    lines+=['','추가 검색: intrarally fatigue/no-contact return failure/interception/neuromuscular recovery/W′ intermittent running/competing-risk/threshold and interval-censoring/measurement error. 실제 피로 원인을 확정하는 추가 라벨은 확보하지 못했다. 기준 확률·용량의 비식별성은 `baseline_capacity_nonidentification.csv`에서 대수적으로 확인했다.','', 'M3 가중치의 기존 추가 출처: [Zago2018](https://doi.org/10.1016/j.jbiomech.2018.05.028), [Taboga/Kram2019](https://doi.org/10.7717/peerj.8222), [Hatamoto2014](https://doi.org/10.1371/journal.pone.0081850). 전자의 3D·접촉/무릎 자료와 현2D proxy는 다르고, 곡선 달리기0.6234를 배드민턴 급전환의 실측계수로 재해석하지 않는다. β+=1/β−=.25는 기존 가설이다.']
    (TOPIC/'LITERATURE_REVIEW.md').write_text('\n'.join(lines)+'\n')
    scales=json.loads((out/'training_scales.json').read_text())
    rows=[]
    def add(name,meaning,unit,value,ran,classification,source,locator,identification,conditions='',conversion='none'):
        rows.append(dict(parameter=name,physical_meaning=meaning,unit=unit,representative=value,allowed_range=ran,classification=classification,
            source=source,doi=next((r[3] for r in REFERENCES if r[0]==source),''),measurement_conditions=conditions,page_equation_table=locator,
            badminton_direct_measurement=(source in ['R6','R7','R8','R17','R18','R19','R20','R21']),conversion=conversion,
            fitted=(classification=='DATA_FITTED'),sensitivity='see policy_sensitivity/capacity_development_grid',identification=identification,
            effect='reported scenarios and prediction metrics; no causal interpretation'))
    add('kL','M0 net movement benchmark','J/kg/m',19.985,'fixed','PHYSICALLY_DERIVED','R8','Results','external benchmark; individual match metabolism unvalidated','14 athletes preplanned footwork',( '19.985=(19.59+20.38)/2'))
    add('kS','B to short resource scale','resource_m/equivalent_m',1,'fixed','SCENARIO_ASSUMPTION','research16','scale convention','only kS/S0 enters threshold')
    add('E0','long load proxy scale','J/kg',scales['Eunit']*5,'2/5/10 x train Q95','SCENARIO_ASSUMPTION','training_rallies','training_scales.json','physiological value UNIDENTIFIED')
    add('S0','short capacity proxy scale','equivalent_m',scales['Sunit'],'0.5/1/2/4 x train Q95','SCENARIO_ASSUMPTION','training_rallies','training_scales.json','physiological value UNIDENTIFIED')
    add('tau','short deficit recovery time','s',120,'30/60/120/300','LITERATURE_INFORMED_PRIOR','R11','Abstract recovery10/30/180s','not directly estimated in badminton','cycle 1x6s or5x6s')
    add('floor','positive Smax fraction at E=0','1',.25,'fixed primary; linear ceiling auxiliary','SCENARIO_ASSUMPTION','research16','MODEL_DEFINITION.md','not measured; prevents hidden forced exhaustion')
    for name,v in [('beta_v',0),('beta_plus',1),('beta_minus',.25),('beta_curve',.6234)]:add(name,'legacy M3 kinematic weight','1',v,'fixed primary','SCENARIO_ASSUMPTION','topic10 SOURCES','M3 numerator','not badminton metabolic fitted coefficient')
    add('normalizer','M3 pooled train normalization','1',2.117928286058064,'fixed','PHYSICALLY_DERIVED','BFMD train pseudo-labels','1+beta dot mu','descriptive pooled scale; not physiological proof')
    add('B_hat','conditional performed-load transfer','equivalent_m','frozen Gamma model','frozen topic11','DATA_FITTED','BFMD train8 matches','transfer_models.json correction_ridge_.01_shot_1','predictive performed-work proxy; not minimal required demand')
    add('L_hat','path length transfer','m','frozen excess Gamma model','frozen topic11','DATA_FITTED','BFMD train8 matches','transfer_models.json excess_gamma_0','tracking-noise/domain-shift uncertainty')
    add('D_beta_scenario','direct hitter terminal odds slope','1',.3,'0/.1/.3/1 development','SCENARIO_ASSUMPTION','R20','structure only','empirical added effect not adopted')
    add('D_gamma_primary','direct receiver terminal odds slope','1',0,'0 primary;.3 overlap sensitivity','SCENARIO_ASSUMPTION','research16','MODEL_DEFINITION.md','receiver double counting diagnostic')
    add('reach_terminal','landing-directed racket reach assumption','m',.5,'0/.5/1','SCENARIO_ASSUMPTION','research16','bfmd_terminal_demand_proxies.parquet','not measured individual reach')
    add('g','gravity for kinematic proxy','m/s2',9.81,'fixed','PHYSICALLY_DERIVED','classical mechanics','a v/g integrals','convention')
    add('initial_velocity_terminal','velocity for minimum interception','m/s','NA','NA','UNIDENTIFIED','BFMD tracking','terminal method','not inferred from actual terminal displacement')
    add('physical_failure_demand','minimum over possible interception times','equivalent_m','NA','NA','UNIDENTIFIED','ShuttleSet/BFMD','TERMINAL_DEMAND_ESTIMATION.md','landing proxies do not uniquely identify minimum')
    add('fatigue_failure_cause','counterfactual cause of missed reception','event','NA','NA','UNIDENTIFIED','raw terminal annotations','TERMINAL_EVENT_AUDIT.md','no verified fatigue positives')
    add('PCr_to_E_S','PCr percentage to reservoir fraction','1','NA','not performed','UNIDENTIFIED','R6','Tables2/3','energy supply contribution is not storage ratio')
    pd.DataFrame(rows).to_csv(TOPIC/'PARAMETER_REGISTRY.csv',index=False)
