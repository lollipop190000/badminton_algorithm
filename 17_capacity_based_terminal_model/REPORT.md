# 연구17: 수신 요구량에 기반한 종료와 비균일 자원 격자

## 1. 원인 / 하는 이유 / 개요

연구16의 W0 추가 구조를 대체하고, 성공과 실패에 같은 패턴 비용을 적용한다.
연구16 PR #29의 게시 commit b92d041a0809e6608c83b6a4ba76036d32759604에 의존한다.

## 2. 과정

원 비용표는 보존한다. [연구지시](REQUEST.md), [사전설정](code/configs/capacity_terminal.json).
실행: `python 17_capacity_based_terminal_model/code/scripts/run_capacity_terminal.py --stage all`.
단계별 중간 파일을 저장하여 이어서 실행한다. main에 직접 병합하지 않는다.

## 3. 결과

현재 구현 및 실행 중이다. 완료된 수치만 최종 보고서에 반영한다.

복구 감사: Actions의 보존 artifact를 확보했습니다. 기존 common/observed_assisted 재생 사이 이동시간 입력 변경으로 발생한 과거 지표 차이를 정확히 재현했고, 원 결과를 유지한 별도 복구 run에서 수정 지표를 검산했습니다. 416후보 재탐색 없이 기존 선택을 유지합니다. 전체 combined/additive3×5 해는 각각 Bellman 한 단계 검사로 재사용합니다. 상세 범위는 [복구 기록](RECOVERY_EXECUTION.md)입니다. 나머지 격자·분석 및 최종 검증은 진행 중입니다.

복구 계산 현황: 5×11 전체24780800상태의 잔차7.3683e-9, donor 해상도와 연속 MC 계산이 완료됐고 원격/Actions artifact에 보존되어 있습니다. 보고서 variant 중복 키 오류를 수정하고 누락된 타구별 Q 및 통제 정책 비교를 추가합니다. 완료 격자와 기존 분석은 재실행하지 않습니다.
