# 유지한 모형

\(E'=Ee^{-c/E_0}\), \(S_{max}=S_0E/E_0\),
\(\dot S=-[P-P_c]_+ +[P_c-P]_+(1-S/S_{max})\).
두 선수는 독립 상태이며 첫 타구에서 E0/S0로 초기화한다. 첫3타 이력도 포함한다. S=0 자체로 패배시키지 않는다. 원18 scalar를 재사용했다.

Logistic: h=1-S/S0, e=sigmoid(a+beta_e h_H), f=sigmoid(b+beta_f h_R), L=e,W=(1-e)f,Q=(1-e)(1-f)q0/sum(q0). 학습 방문에서 평균L/W를 보존하도록 절편을 이분법으로 결정한다.

Additional: L=L0,Q=q0*r,W=1-L-sum(Q). Calibrated: b=q0/mean_train(r),Q=b*r,W=1-L-sum(Q), sum(b)<=1-L0 제약. 음수확률 clipping/재정규화는 하지 않았다.

B/C는 원연구의 [c-Pc*dt]+<=S_R 판정을 유지한다. D는 시간별 소모·회복·감소하는 상한과 raw shortfall을 계산한다. gross demand<=초기S를 필요충분조건으로 쓰지 않는다. 평균 일률의 전구간 판정은 별도 민감도다. 미래는 학습 경기 joint tuple(시간,양선수비용,파형)에서 생성하며 성공하면 같은 수행가능 donor 조건부분포를 사용한다. 실제 다음 운동은 입력하지 않는다. 성공 donor를 실패 요구량에 적용한 선택 편향은 남는다.

BFMD에는 원16구획 착지 history가 없어 공통 상태를 직전3개 구종+현재 구종, Q를 다음 구종으로 바꿨다. B는 원 lookup의 공간 평균 사영이며 직접 공간 lookup은 unavailable이다. 원 M3 계수/정규화/스윙을 보존했고 기존 비용 보정의 BFMD 노출을 독립 생리검증으로 취급하지 않는다. 프레임 스윙시간 배분과 원 주석의 온라인 인과성은 실측 사실이 아니다.

[판정/고정PR33전달](results/runs/20261203-bfmd-v1/diagnostics/physical_and_transfer.csv) · [적분 수렴](results/runs/20261203-bfmd-v1/diagnostics/integration_precision.csv)

학습 Calibrated 평균 WLQ의 최대 성분 오차는 3.82e-16다. Additional의 평균 추가 W는 fold에 따라 최대 약0.008이며 모든 체력효과가 꺼졌다고 할 수 없다. [학습보존감사](results/runs/20261203-bfmd-v1/diagnostics/calibration_preservation.csv)와 [시험0확률 건수](results/runs/20261203-bfmd-v1/diagnostics/zero_support.csv)를 보존했다. 적분 8→64 / native→8 검사는 fold0의 동결 파라미터에서 실시한 수치 민감도이며 전체fold 검사가 아니다.

