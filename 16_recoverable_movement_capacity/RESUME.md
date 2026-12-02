# 재개 순서

환경 unavailable로 파일을 읽을 수 없으며 파일 소실 여부는 확인하지 못했다.
이 작은 체크포인트로 기존 로컬 원본을 덮어쓰지 않는다.

1. /workspace/scratch/9665fed553e8/github_publish 에서 git status/git log와 원본 보존 여부부터 확인한다.
2. 16_recoverable_movement_capacity/results/runs/20261202-capacity-v2 의 실제 파일·수정 시각·logs를 조사한다.
3. 동결된 피팅을 유지하고 전체192후보·기존 M0/M3 전체표를 불필요하게 재계산하지 않는다.
4. policy.log/full_history.log/bfmd_terminal_retry.log/research_tests.log의 종료 상태를 확인한다.
5. BFMD retry는 winner=None 처리 버그를 고친 뒤 실행 중이었다. 집계 파일을 읽기 전에는 후보/착지 수를 확정하지 않는다.
6. report.py는 작성됐지만 생성·검증되지 않았다. 시험 분모/절대 손실 등을 실제 v2 CSV와 대조한다.
7. figures.py와 verify_results.py는 아직 작성되지 않았다. wrapper의 모든 stage가 완성됐다고 오해하지 않는다.
8. 문헌 작성기 R5 저자는 원문 Christian Vassallo 등으로 수정한다. kL=19.985는 두 측정값 평균인 파생값이다.
9. 최소 core/test와 원래 전체 파이프라인의 runtime 소유권이 충돌하지 않게 통합한다.
10. 전체 검사·manifest 갱신·GitHub 파일/HEAD/CI 확인 후 남은 정확한 파일을 게시한다.

원래 작성한 stage 명령은 python run.py recoverable-capacity --run-id NEW_RUN --stage audit/fit/policy/full-history/diagnostics/report 이다.
각 stage는 별도 호출이며 **현재 GitHub 체크포인트에는 전체 실행기 구현이 포함되지 않는다**.
원래 로컬 파이프라인을 복구한 다음 필요한 미완료 단계만 실행한다.

현재 최소 core의 경계 테스트:
python -m unittest discover -s 16_recoverable_movement_capacity/code/tests -v

장애 전 core/소규모 해석해8개 테스트는 통과했으나 이후 병렬 solver 변경과 전체 연구 테스트의 종료는 미확인이다.
Git bundle과 미게시 전체 파일의 최종 크기/SHA256도 생성·확인하지 못했다.
