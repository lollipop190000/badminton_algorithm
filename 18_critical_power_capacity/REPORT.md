# 연구 18: Critical Power 모형 및 18-D 원인 진단

## 1. 원인 / 하는 이유 / 개요

기존 최적 체력 모형이 자연 종료보다 거의 개선되지 않는 이유를 실제 경기와 합성 데이터로 진단했다. 핵심 결과는 단기 체력의 상한 추종·요구량 비활성화, 국소 파라미터 식별 불안정, 현재 체력 변수의 작은 종료 예측 정보, 작은 MC 성능 차이의 seed 불안정이다.

## 2. 과정

기준 1893e81의 기존 core/stage1/stage2 및 stage1/2 결과·비용·WLQ를 보존했다. 63,410행 ledger, 91경기, 적격 44,461타구를 사용했다. 독립 해법 230조건, 실제 trace, 비용/연결 대조, profile, 24 합성 조건, 48~2,048 MC × 3 seed를 실행했다. Bellman은 실행하지 않았다.

실행은 [진단 코드](code/diagnostics/run.py)와 [입력 획득기](code/diagnostics/prepare_inputs.py)를 사용한다. 세부 예산·판정 기준은 [사전 규약](code/diagnostics/DIAGNOSTIC_PROTOCOL.md)에 있다.

## 3. 결과

- 동결 Logistic은 S≈Smax, Additional의 관측 비용은 약 99.998%에서 D=0이다.
- Calibrated 통제 격자 36개 중 14개가 유효했다. 미관측 상태만 제외해서 유효해진 격자점은 없었다.
- Logistic의 2,048회 MC ΔBrier는 seed에 따라 -0.000093~+0.000408로 부호가 바뀌었다.
- 실제 종료 예측의 유연한 연결에서도 현재 체력 변수의 추가 이득이 없었다. 다음 구종의 이득은 시간 통제 후 신뢰구간이 0을 포함했다.
- D≤S와 감소하는 상한을 고려한 전구간 수행 가능성은 다를 수 있다. 적격 인덱스 오류나 수치적분이 성능 부진의 주원인이라는 증거는 없었다.

[최종 진단 보고서](results/runs/20261203-diagnostics-codex/DIAGNOSTIC_REPORT.md) · [원인 판정표](results/runs/20261203-diagnostics-codex/ROOT_CAUSE_MATRIX.csv) · [구현 감사](results/runs/20261203-diagnostics-codex/IMPLEMENTATION_AUDIT.md) · [식별 진단](results/runs/20261203-diagnostics-codex/IDENTIFIABILITY_REPORT.md) · [복구 기록](results/runs/20261203-diagnostics-codex/DIAGNOSTIC_RESUME.md)

생리학적 체력이나 인과효과를 측정한 결과가 아니다. Profile/DE는 제한 예산이며 미수렴을 숨기지 않았다. 외부 독립 시험이 없으므로 실제 피로 효과가 없다고 결론 내리지 않는다.

## 이전 단계의 역사적 체크포인트 (아래 상태 문구는 현재 상태가 아님)

# Research 18 interim report

Status: INCOMPLETE, mathematical core checkpoint. Existing research folders and M3 costs have not been changed.

PR29 reported no incremental capacity prediction benefit (test 7,143 strokes, natural NLL 0.39023528). PR31 reported a small and statistically uncertain improvement against natural termination on 802 test rallies (natural winner Brier 0.249525, CRPS 3.8845; selected braking/direction model 0.249463, 3.8783). PR32 reported replacement model NLL 0.6551650 versus natural 0.3902353 on 7,143 strokes; no incremental evidence. These are historical PR-reported scores, NOT results for research18, and denominators differ.

11 local core tests passed. Repository connector access succeeded, direct git/network access in local compute failed. No actual fitting or final comparison has been performed. No Bellman calculation is justified at this stage. See RESUME.md, MODEL_DEFINITION.md, and REQUEST.md.

## Remote checkpoint 2026-12-03

Stage1.py and .github/workflows/research18-stage1.yml published. Workflow [47060895022](https://github.com/lollipop190000/badminton_algorithm/actions/runs/47060895022) at commit da4d02cd5f9a8c2bff35133e20f9c6d699636a10; job 144095816168. Verified: setup, install, core tests and pinned input download steps success; preliminary stroke optimization in progress. No artifact available/verified yet; do not launch duplicate. Full input hash validation occurs inside stage1 before scoring; download-step success alone does not establish hash equality. Draft PR #33 is open. Once run ends, inspect logs and checkpoint artifact before retrying. See FITTING_METHOD.md. Stage2 and all final evaluation remain unfinished.
