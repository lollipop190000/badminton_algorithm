# 현재 재개 지침

원 작업 폴더와6c7bbc5/5edb7ca, 미커밋 결과를 복구했다. 192후보 피팅, 추가3경기 평가,
전체 세 구획 A/C/D Bellman은 다시 실행하지 않았다. 원 결과 보존 해시는
results/runs/20261202-recovery-verification/preserved_results.csv에 있다.

1. results/runs/20261202-capacity-v2/verification.json과 policy_contract.json 확인.
2. results/runs/20261202-recovery-verification의 MC·민감도·테스트·RUN.json 확인.
3. publication.json과 PR #29의 실제 HEAD 및 CI 확인. 실패 항목만 수정·재검증.
4. figures.py/report.py/verify_results.py는 구현 및 실행 완료 상태다. FINAL_ANSWERS.md에25질문을 답했다.
5. 피팅 미식별·실패 시점 NA를 임의 수치로 채우지 않는다. 최종 데이터 제한은 유지한다.
6. 새 연구는 새 run ID에서 수행한다. 완료된 피팅·원 비용표·전체 격자를 재계산하지 않는다.
7. GitHub 게시 대상은 기존 research/recoverable-movement-capacity 및 PR #29다. 중복 PR·main 직접 병합 금지.

역사적 중단 체크포인트는 results/checkpoints/20261202-environment-interruption에 그대로 보존했다.
추가 검증만 재현: python run.py recoverable-capacity --run-id 20261202-capacity-v2 --stage verify
