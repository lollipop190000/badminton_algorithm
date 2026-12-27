# 악셀센의 리턴을 반영한 제4구와 제6구 선택

## 입력

[타구 간격 실험](../interval/README.md)의 M0와 Tmix2를 사용한다. [필요한 패키지](../long_short/requirements.txt)를 설치한 뒤 저장소 루트에서 다음 명령을 실행한다. 그림을 다시 그릴 때는 Matplotlib 3.10.7을 사용하였다.

## 재현

    python 14_stamina_policy_integration/code/axelsen_interval/verify.py
    python 14_stamina_policy_integration/code/axelsen_interval/replay.py ../axelsen-replay
    python 14_stamina_policy_integration/code/axelsen_interval/make_figure.py ../axelsen-replay/ax.json ../axelsen-replay/fig

첫 명령은 저장된 수치를 확인한다. 두 번째 명령은 저장소 바깥의 새로운 폴더에 계산 결과를 쓴다. [실행기](../interval/pipeline.py)의 Tmix2 실행 폴더가 있으면 해당 경로를 주어도 된다. 캐시가 비어 있으면 #45 실행기를 호출한다. 기준 입력을 내려받고 해시를 검증하는 절차는 #44, #45를 따른다. 행동 모방과 두 CQL의 평가에는 [학습된 정책 15개](../../results/runs/20261225-interval-short/)를 읽는다. 여섯 타구 전개를 그리려면 마지막 명령을 실행한다.

- [cohort.py](cohort.py)는 20경기 전체와 시험에 겹치는 6경기를 뺀 14경기의 응답 분포를 각각 추정한다. 평활 가중치는 세 단계에서 구종에 1, 5, 200건, 목표 구획에 80, 20, 200건이다. [counts.npz](counts.npz)에는 직전 구종 및 구획에 따른 빈도, [profile_matches.json](profile_matches.json)에는 중복 확인용 경기 ID가 들어 있다. 원자료를 갖고 있으면 저장소 루트에서 'python run.py prepare' 후 'python 14_stamina_policy_integration/code/axelsen_interval/audit_source.py <데이터_상위_폴더>'로 기존 03의 파일별 SHA256과 두 조건의 집계를 검증할 수 있다. [03의 입력 명세](../../../03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison/file_checksums.csv)와 같은 디렉터리 구조를 사용한다.
- [run_ax.py](run_ax.py)가 악셀센 리턴 분포로 강 보정 Bellman 전략을 구한다. [paths_ax.py](paths_ax.py)는 고정한 여섯 시작 사례에서 첫 세 타구의 비용을 복원하고, 리턴에 따라 제6구를 구한다. [compare.py](compare.py)는 같은 모의 상대를 두고 정책을 바꾼다. [checks_ax.py](checks_ax.py)는 경기 단위 재표집과 응답 추정 경기 중복을 점검한다. [verify.py](verify.py)는 구종·목표 구획, 기대 보상과 민감도 결과를 검산한다.
- [기록된 결과](../../results/runs/20261226-axelsen-interval/REPORT.md)에서 그림의 확률은 제6구까지 이어졌을 때의 제5구 조건부 확률이다. 제6구 도달 확률은 ax.json의 arrival6이다. 두 번째 사례의 제6구 도달 확률은 매우 낮다.
