# BFMD 데이터 감사

12경기·원11,301타구 중 QC 통과10,989타구/1,028랠리. 주 평가7,542타구·822랠리. 완전 이력만은13랠리·6경기·79전체타구·38예측타구다. 결측 보완 전체표본과 완전표본을 각각 독립 재피팅했다.

BFMD에는 원16구획 착지 history가 없어 공통 상태를 직전3개 구종+현재 구종, Q를 다음 구종으로 바꿨다. B는 원 lookup의 공간 평균 사영이며 직접 공간 lookup은 unavailable이다. 원 M3 계수/정규화/스윙을 보존했고 기존 비용 보정의 BFMD 노출을 독립 생리검증으로 취급하지 않는다. 프레임 스윙시간 배분과 원 주석의 온라인 인과성은 실측 사실이 아니다.

| 항목 | 값 |
|---|---|
| raw_recorded_hits | 11301 |
| accepted_hits | 10989 |
| excluded_hits | 312 |
| metadata_rallies | 1058 |
| reconstructed_rallies | 1028 |
| historical_retrospective_complete_rallies_4plus | 13 |
| historical_complete_matches | 6 |
| causal_complete_rallies_4plus | 13 |
| accepted_terminal_labels | 1028 |
| eligible_strokes | 7542 |

[랠리 연속성](results/runs/20261203-bfmd-v1/rally_audit.csv) · [승자 복원](results/runs/20261203-bfmd-v1/winner_label_audit.csv) · [원주석84파일 해시](results/runs/20261203-bfmd-v1/quality/raw_inputs.json)

원08의19,922선수행·중간14,088행·완전T7,444행·완전적분7,206행을 재확인했다. 누락 프레임은 비용0이 아니다. null 승자는 점수 한쪽만 정확히1증가한 경우만 복원했다. 초기0개라는 수치는 승자 복원 전 집계이며 COUNT_CORRECTION.json에서13개로 정정했다. 마지막 타구/승자는 관측되지만 실패 운동 요구량과 종료 이후 outgoing 운동시간은 계측되지 않았다. bbox 하단중심, pose presence, 선수A/B, 코트·점프 QC를 유지했다.
