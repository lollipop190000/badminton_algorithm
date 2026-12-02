# 재개

기반 PR #29, b92d041a0809e6608c83b6a4ba76036d32759604. 기존 연구01~16 수정 금지.
첨부 지시 전체는 REQUEST.md, 사전 수치 기준은 code/configs/capacity_terminal.json.
run ID: 20261202-replace-v1. run 스크립트 --stage demand/fit/grids/analysis/report/verify.
완료된 stage0_audit.json 및 후보별 체크포인트를 다시 계산하지 않는다.
실패 요구량은 frozen M3 numerator에서 B 복원, W0 종료항 없는 C_replace를 구현한다.
실제 최소요구량/피로 원인 검증으로 과장하지 않는다. 모든 종료 지표를 proxy로 실제 산출한다.
