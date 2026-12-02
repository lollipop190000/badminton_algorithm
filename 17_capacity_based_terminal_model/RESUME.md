# 재개 및 결과 검사

브랜치 research/17-capacity-based-terminal. PR #29 기반, main 직접 병합 금지.
run=20261202-replace-recovery-v1. 완료된 demand/fit/grids/analysis 결과를 재계산하지 마세요.
`python run.py capacity-terminal --run-id 20261202-replace-recovery-v1 --stage verify`.
대체 W0 모형과 실패 요구량 추정은 구현·실행했습니다. 실패 종료 설명력은 낮으며 결과를 성공으로 바꾸지 마세요.
최종 게시 상태는 publication.json 및 PR 실제 HEAD/검사를 읽으세요.
전체 value_role0/1 및 actions_0000~3584는 모든4096이력을 보존합니다. checkpoint 파일은 완결 후 지웠으며 완료 파일로 이어갑니다.
추가 원본 Google Drive 다운로드는 자동 승인 검토에서 거절됐으므로 우회하지 마세요.
