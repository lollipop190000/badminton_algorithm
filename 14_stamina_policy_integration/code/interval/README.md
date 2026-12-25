# 타구 간격과 단기 소진 확률

[기존 장기·단기 체력 실험](../long_short/README.md)의 M0 비용표와 직전 구종 상대, 강보정 행동 후보를 유지한다. 자연 종료 이후 두 선수의 동시 소진을 포함한 판정만 변경한다. 대표 설정은 `models.json`의 `Tmix2`다.

## 재현

저장소 루트에서 Python 3.13 및 [기존 의존성](../long_short/requirements.txt)을 사용한다. 결과와 큰 격자는 저장소 바깥에 둔다. 처음에는 비어 있는 경로를 사용한다. 기준 상대 반응 표는 #44와 같은 URL에서 내려받아 SHA256을 대조한다. 오프라인에서는 기존의 검증된 `opponent_response.npz`를 출력 경로의 `reference/cache/`에 둔다.

```sh
python 14_stamina_policy_integration/code/interval/pipeline.py ../interval-replay --compare
python 14_stamina_policy_integration/code/interval/pipeline.py ../interval-replay --learn --compare
python 14_stamina_policy_integration/code/interval/pipeline.py ../interval-replay --all --compare
```

첫 명령은 기존 모형과 Tmix2를 재계산한다. 둘째 명령은 같은 격자를 사용하면서 행동 모방, CQL, 강보정 CQL을 각각 5개 초기값으로 다시 학습한다. 셋째 명령은 21개 전체 격자와 근사 탐색, 반복 실험, 정책 재학습을 포함한다. 전체 실행은 격자만 약 6 GB를 쓴다. `--models Tdist Tpoint2 Gboth`처럼 일부만 지정해도 기존 모형은 포함된다. `--compare`는 기준 실행과의 재현 검사용이다. CPU, 라이브러리 버전, 부동소수점 차이로 경로가 갈리면 엄격한 일치 검사가 실패할 수 있다.

- `study.py`는 학습 62경기에서 구종과 구획에 조건을 둔 시간 분포를 만든다. `fps.csv`는 91경기 프레임 속도 감사표다. 관측 시간은 학습 및 사후 오차 계산에서만 읽고, 정책 계산은 후보 행동으로 예측한 분포를 조회한다. 두 선수의 소진은 같은 시간 구간에 조건을 두고 독립으로 계산한 뒤 결합 확률을 평균한다.
- `solver.py`는 기존 격자 보간과 동적계획을 유지하면서 동시 소진과 공동 생존을 적분한다. `rollout.py`는 소진의 주변 확률과 결합 확률을 이용해 두 선수의 결과를 공동 추출한다. 기존 정책 재생과 2,048개 지점의 식 검산은 `evaluate_all.py`에서 한다.
- `screen.py`, `refine.py`, `routes.py`, `dual.py`는 검증 14경기에서 상수 누적량으로 근사 선별한다. 8회 반복한 결과이며 최종 보상 표에 섞지 않는다. `models.json`에는 별도 전체 계산을 실행한 설정만 있다.
- `results/`에는 모형별 결과, 시간 오차, 헤어핀 전개, 경기 단위 재표집 결과가 생긴다. `interval-learning/`에는 학습 로그, 정책 가중치, 정책별 짝지은 비교 결과가 생긴다. `cache/`에는 게시에서 제외한 큰 격자가 생긴다. 원자료와 #44 결과를 바꾸지 않는다.
- 시험 15경기에서 환경을 다시 추정하며 행동을 고르는 쪽에는 학습 모형만 준다. 이전 시험 결과와 문제 사례를 검토하며 후보를 추가했으므로 탐색적 비교로 해석한다. 모의 보상, 실제로 계속된 경로의 단축 확률, 관측 승패를 구별한다.
