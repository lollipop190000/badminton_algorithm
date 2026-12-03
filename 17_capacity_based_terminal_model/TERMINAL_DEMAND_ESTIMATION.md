# 실패 수신 요구량

U 1825건 중 1768건(96.877%)에 추정량을 부여했습니다. 실패를 S보다 크게 만드는 사후 조정은 없습니다.

등가 길이 m의 운동학적 대리 요구량이며 최소 공중 요격이나 생리적 피로 원인의 직접 측정이 아닙니다.

표 키는 i,j,r,s,player,next_zone입니다. r=1-A hitter를 반드시 변환합니다. 원 B_A/B_B terminal NA는 그대로입니다.

| shot_type_standardized | exclusion_reason | n |
| --- | --- | --- |
| defensive_shot | pattern_or_action_or_zone_unavailable | 2 |
| drive | pattern_or_action_or_zone_unavailable | 2 |
| drop | pattern_or_action_or_zone_unavailable | 2 |
| hairpin | pattern_or_action_or_zone_unavailable | 4 |
| high_clear | pattern_or_action_or_zone_unavailable | 2 |
| long_service | pattern_or_action_or_zone_unavailable | 3 |
| push | pattern_or_action_or_zone_unavailable | 8 |
| short_service | pattern_or_action_or_zone_unavailable | 1 |
| smash | pattern_or_action_or_zone_unavailable | 26 |
| under_clear | pattern_or_action_or_zone_unavailable | 7 |


| split | method | n | mae | rmse | bias |
| --- | --- | --- | --- | --- | --- |
| train | table | 27061 | 0.5664274 | 0.7465933 | -0.04439303 |
| train | mean | 34269 | 0.7781135 | 1.025119 | -0.001189144 |
| train | median | 34269 | 0.7698473 | 1.034941 | -0.03622521 |
| train | coordinate | 34269 | 0.5687848 | 0.7416353 | 0.1621969 |
| validation | table | 6729 | 0.5594705 | 0.7408954 | -0.02385274 |
| validation | mean | 8312 | 0.7959539 | 1.050082 | 0.0215285 |
| validation | median | 8312 | 0.7999291 | 1.065005 | -0.009879714 |
| validation | coordinate | 8312 | 0.5636275 | 0.7402452 | 0.1781389 |
| test | table | 6342 | 0.7528262 | 0.9969232 | -0.03801011 |
| test | mean | 8093 | 0.796506 | 1.043195 | 0.006688731 |
| test | median | 8093 | 0.78803 | 1.049303 | -0.03438776 |
| test | coordinate | 8093 | 0.5533461 | 0.725202 | 0.1597991 |

BFMD 원본 추가 다운로드는 자동 승인 검토에서 출처·권한 미확인으로 거절됐습니다. 게시된 27후보·81개 reach proxy를 사용했습니다. 실패 주석에 구종/전체 이력이 없어 완전한 패턴별 BFMD 정답 비교는 수행하지 못했고, defensive_shot 가정 G와 가속도 proxy 비교를 별도 파일에 보존했습니다. 이 한계는 ShuttleSet 종료 재생을 차단하지 않습니다.

## 원본 필드와 좌표 기반 확장

| event | field | n | available | fraction |
| --- | --- | --- | --- | --- |
| U | landing_x | 1825 | 1825 | 1 |
| U | landing_y | 1825 | 1825 | 1 |
| U | landing_area | 1825 | 1825 | 1 |
| U | hit_x | 1825 | 1821 | 0.9978082 |
| U | hit_y | 1825 | 1821 | 0.9978082 |
| U | hit_height | 1825 | 1825 | 1 |
| U | type | 1825 | 1825 | 1 |
| U | opponent_location_x | 1825 | 1825 | 1 |
| U | opponent_location_y | 1825 | 1825 | 1 |
| U | lose_reason | 1825 | 1825 | 1 |

원본238개 CSV를 프레임 번호까지63410타구 전부와 일치시켰습니다. hit_height는 원본 필드의 존재를 뜻하며 실제3D 높이를 새로 측정한 것이 아닙니다.

패턴 표 추정1768건 이외의57건은 도착 구획이 유효하지 않은53건과 미지원 서비스4건입니다. 착지 좌표 자체는1825건 전부에 있습니다. 좌표+학습 구종 시간의 별도 proxy는1825건 전부에 부여했으며 서비스 외삽과 구획 계약 이탈을 표시하고 주 피팅에는 섞지 않았습니다.
