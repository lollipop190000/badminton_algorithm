# 연구18-D 복구

기존 stage1/2는 재실행하지 않는다. DIAGNOSTIC_PROTOCOL과 EXECUTION,
RUN.json 및 *_DONE.json을 먼저 읽는다. 각 합성 조합 F_synthetic_*.json과
MC_seed_model.npz를 재사용한다. 실행 코드는 code/diagnostics/run.py.
core.py/stage1.py/stage2.py와 비용·WLQ는 기준 commit과 동일하다.
후속 성능 선택에 역사적 test를 사용하지 않는다. 보고서에 있는 미확정
가설을 다음 연구의 확정 사실로 인용하지 않는다.
