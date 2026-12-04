# 재개/검증

run: 20261203-bfmd-v1

원격Actions47093718038의6fold 성공결과를 재사용했다. 초기JSON직렬화/무효후보처리,전체외부학습Calibrated유효성guard,paired통계의pandas index명충돌을 수정했다. 후보/파라미터는 외부결과를 보고 재선택하지 않았다. 초기완전표본0개는 점수복원 후13개로 정정했다. 완료DONE·후보캐시를 우선사용하고 기존01~18/M3표를 변경하지 않는다.

    python 19_bfmd_fatigue_validation/code/download_raw.py --dest RAW19
    python 19_bfmd_fatigue_validation/code/data.py --raw RAW19 --out results/runs/20261203-bfmd-v1
    python 19_bfmd_fatigue_validation/code/fit.py --fold 0
    # fold 0..5 각각 실행; 완료 후보는 캐시 재사용
    python 19_bfmd_fatigue_validation/code/complete_case.py --fold 0
    # 완전 표본도 fold 0..5
    python 19_bfmd_fatigue_validation/code/recover_summary.py
    python 19_bfmd_fatigue_validation/code/verify.py
    python 19_bfmd_fatigue_validation/code/test_research19.py -v
