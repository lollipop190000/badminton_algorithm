# 비용 재구성

\[c_{p,n}=\frac{19.985}{2.117928286058064}(L+0X_v+X_++0.25X_-+0.6234X_{curve})+c_{shot}1_{p=H}.\]

원11 beta=(0,1,.25,.6234),v0=3.0492896829408895,정규화·8종스윙을 보존했다. X±는 접선 가감속*속력/g의 적분, Xcurve는 (sqrt(1+(a_n/g)^2)-1)*속력의 적분이다. 스윙은 한 번만 더하며 서비스는 기존8종 평균 스윙의 명시적 prefix proxy다.

B는 원2,097,152행 lookup을 구종·역할에 공간 평균했다. C는 과거 코트 sample,3Hz one-sided exponential 위치 필터,backward 차분의 궤적이다. 원자료 추정 자체가 온라인 인과적으로 생성됐는지는 미검증이다. 예전 양방향bw3 값은 사후 비교용이다.

D는 프레임 비용 합이C와 같고 P=delta_cost/delta_time이다. 스윙은 첫3개30fps프레임(더 짧으면 전체)에 배분한 가정이며 전이 균등 배분/8시간bin 민감도를 별도로 실행했다. C의 평균일률 분모는 실제 전체 전이시간이며 이동시간만 나누어 전체시간에 적용하지 않았다.

결측은 train-only joint donor로 보완하고 알려진 전체시간에 총비용 보존 resampling했다. 한 선수만 결측이면 관측된 다른 선수 값을 보존한다. 주 donor4,민감도8/16이다. history/current/next-shot fallback을 사용하며 미관측상태 보정 방문은 최대8개 deterministic train visits다. 원 공간계수·정규화의 과거 BFMD 노출은 남고 train-only Gamma 비용전달 대조를 별도로 제공한다.

[전이](results/runs/20261203-bfmd-v1/events.parquet) · [전체파형](results/runs/20261203-bfmd-v1/frame_costs.npz) · [C/D 총량검사](results/runs/20261203-bfmd-v1/sensitivity/equal_total_cost_checks.csv) · [가정민감도](results/runs/20261203-bfmd-v1/sensitivity/input_assumptions.csv)
