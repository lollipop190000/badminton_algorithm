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
