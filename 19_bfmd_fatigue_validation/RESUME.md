# 연구19 재개 기록

연구18 기준: `0cb3a347258323c761c1c7d97776b01a6f91feaa`; fitting source: `b8a9bd3d02534e92199421ea1a2dd509787a4152`. Stage0 결과는 원격 `2ac058040c681e4acce40f026a98c37bff0e8104`에 보존했습니다.

원자료 84개 주석(원08 해시 고정)을 사용했습니다. 12경기/유효10,989타구/1,028랠리, annotation-causal 완전 이력 4타구 이상 13랠리(6경기)입니다. 기존 양방향 평활화 자료에서는 같은 조건의 완전 랠리13개이며 사후 자료입니다. 기본 fitting은 train-only joint donor 보완에 의존하는 탐색적 비교입니다. 정확한 공간 lookup은 불가하여 원 M3를 구종·역할로 명시적으로 사영합니다. 모든 모형은 3타구 구종 history를 공통으로 사용합니다.

6개 외부 fold × 2개 내부 fold × B/C/D × 3 link × 4 objective를 독립 탐색 중입니다. 최초 JSON checkpoint 직렬화 오류는 수정했고 9개 핵심 검사를 통과했습니다. 완료 `_selected.json`과 `candidates.jsonl`을 재사용합니다. 후보 중복 계산 금지. outer-fold FROZEN을 모두 작성한 뒤 outer test 평가합니다.

재개: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python 19_bfmd_fatigue_validation/code/fit.py --fold 0` (각0..5). 기본 예산 DE24회×2초기값/popsize6, Powell120평가, 경계해 범위 확장; search MC64/128starts, equal 최종2048MC×3seed. 동일 fold의 `active.lock`이 잠겨 있으면 중복 실행하지 않습니다.

남은 단계: 각 fold fitting/evaluation 완료, validation.py(aggregate/kinematic/auxiliary), diagnostics.py(states/profile/synthetic/controls), 시각화·보고서·전체 검증·PR. 계산 성공 전에 완료로 표기하지 않습니다.
