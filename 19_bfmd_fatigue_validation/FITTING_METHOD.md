# 피팅 방법

12경기·원11,301타구 중 QC 통과10,989타구/1,028랠리. 주 평가7,542타구·822랠리. 완전 이력만은13랠리·6경기·79전체타구·38예측타구다. 결측 보완 전체표본과 완전표본을 각각 독립 재피팅했다.

외부6fold(2경기씩)/내부2fold, 완전표본6경기 leave-one-match-out/내부2fold다. BFMD 자체WLQ(alpha3/10/30/100)와 ShuttleSet pseudo-count0/10/50을 내부 NLL로 비교했다. 연도 중복을 검사했고 공통WLQ는 같은fold 모든모형에 공유했다. 외부시험으로 donor/절편/회귀변환을 학습하지 않았다.

Logistic5개/Additional·Calibrated3개를 비용별·목적별 독립 피팅했다. log factor[-6.907755,9.210341],beta[0,30],DE24iteration×2restart/popsize6,Powell120평가,경계해범위확장DE12iteration과 null/원18 warm start를 포함한다. 전역수렴을 주장하지 않으며 optimizer budget 종료를 보존했다. NLL·CRPS·Brier·동일비중정규화 목적을 각각 탐색했다. 탐색MC64/내부fold최대128시작,외부equal2048×3seed,다른목적256MC다. finite ensemble의 fair CRPS/Brier와 common random numbers를 사용했다.

전체 외부학습으로 donor/보정을 재구성하면 Calibrated feasible set이 변할 수 있다. 학습만으로 유효성을 다시 검사하고 내부순서의 다음 유효후보를 고른 뒤 FROZEN을 확정했다. 시험점수는 사용하지 않는다. 실제 미래 궤적/시간은 입력하지 않고 다음구종·종료·운동donor를 자유 생성한다. Bellman은 수행하지 않았다.

    python 19_bfmd_fatigue_validation/code/download_raw.py --dest RAW19
    python 19_bfmd_fatigue_validation/code/data.py --raw RAW19 --out results/runs/20261203-bfmd-v1
    python 19_bfmd_fatigue_validation/code/fit.py --fold 0
    # fold 0..5 각각 실행; 완료 후보는 캐시 재사용
    python 19_bfmd_fatigue_validation/code/complete_case.py --fold 0
    # 완전 표본도 fold 0..5
    python 19_bfmd_fatigue_validation/code/recover_summary.py
    python 19_bfmd_fatigue_validation/code/verify.py
    python 19_bfmd_fatigue_validation/code/test_research19.py -v
