# 프로젝트 상태

검증 가능한 축소 모형의 계산·검증을 완료했다. 주 예측모형은 F0다.
Stage0/1/4/5/6/7은 PASS_WITH_LIMITATIONS, Stage2/3/8의 실증 전체 기전·외부경기 검증은 BLOCKED다.
BLOCKED를 성공으로 바꾸거나 체력 효과를 강제로 만들지 않았다.

- Issue: #23. 브랜치: research/fatigue-dependent-natural-transition.
- 기준 main: ba8ee6c5429f1fa45ca5d107865196bdb08e086d.
- 실행 가능한 최종 코드 checkpoint: 9c6ded68833462ffcc60e5b063a04b56089789f1.
- 본 결과: results/runs/20261201-natural-v3. 기존 기록·실패 v1/v2도 보존한다.
- 연구 테스트183개, 저장소 규칙6개, 별도 PR22 소례3개 통과.
- 기존1888연구 파일/1,794,916,814bytes의 SHA256 일치.
- F0 시험7164타구 log loss0.401809, Brier0.201236. 부하 확장은 채택기준을 통과하지 못했다.
- 4정책 총120만 Monte Carlo, 검열0, Bellman과의 사전 허용오차 통과.
- 전체 확률 예측표·보정 비용표·kernel·19개 PNG/PDF를 완전한 파일로 게시 대상으로 삼는다.
- 약41~44MB 감사 중간 특징3개는 전송 요청16MiB 한도 때문에 별도 완전 복구 파일에 보존한다.
  OMITTED_ARTIFACTS.json에 원파일·복구 파일 크기와 SHA256, 재생성/복구 범위를 기록했다.
- 일반 git push 인증은 실패했다. 연결된 GitHub 앱으로 논리적 checkpoint별 tree를 동일하게 게시했다.
  code/configs/published_checkpoint_mapping.json에서 원로컬→게시 코드의 tree 일치를 확인할 수 있다.
- main에 직접 push·강제 merge·보호규칙 변경을 하지 않았다. PR의 팀원 검토와 CI는 별도로 확인한다.

재개/재현 명령은 REPORT.md에 있다. 실행한 코드는 code/ 원본이고 .runtime/를 수정하지 않는다.
다음 과학적 작업은 지정 의도·실패 요격 궤적·별도 생리 측정 및 새로운 독립경기 확보다.
이 자료를 확보하기 전까지 목표별 피로 전략의 실전 인과효과를 주장하지 않는다.
