# Stage 0: PASS_WITH_LIMITATIONS

## 1. 원인 / 하는 이유 / 개요

91경기 자료·분할·시계 감사, 기존63410행 비용 재현. 목표/생리/실패요격 관측 부족을 확인.

## 2. 과정

상위 검증 계획과 동일한 고정 분할·선택 기준을 사용한다. 실제 수행 범위와 BLOCKED 범위를 구별한다.

## 3. 결과

- [data_audit.json](../data_audit.json)
- [baseline_reproduction.json](../baseline_reproduction.json)
- [clock_audit.csv](../clock_audit.csv)
- [coverage.csv](../coverage.csv)
- [split_manifest.csv](../split_manifest.csv)

상위 RUN.json의 입력·설정·코드·출력 해시와 실행 이력을 함께 확인한다.
