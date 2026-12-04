# 연구19 그림

1. **Lookup versus observed trajectory costs** — B는 공간 상태를 평균한 구종·역할 사영이며 원16구획 직접 lookup이 아니다.

![Lookup versus observed trajectory costs](figures/01.png)

[PDF](figures/01.pdf)

2. **Estimated path versus displacement** — bbox 지상 대리궤적의 거리이며 독립 위치 계측값이 아니다.

![Estimated path versus displacement](figures/02.png)

[PDF](figures/02.pdf)

3. **Equal total cost: mean and frame power** — 첫100ms 스윙 배분은 가정이다. C와D 총비용은 같다.

![Equal total cost: mean and frame power](figures/03.png)

[PDF](figures/03.pdf)

4. **Resources along one complete observed rally** — 독립 피팅한 각 모형의 정규화 상태이며 생리학적 체력 비교가 아니다.

![Resources along one complete observed rally](figures/04.png)

[PDF](figures/04.pdf)

5. **Depletion and recovery intervals** — Pc는 대리 척도이며 실제 회복은 현재S와 감소 상한에 달린다.

![Depletion and recovery intervals](figures/05.png)

[PDF](figures/05.pdf)

6. **Out-of-fold predictive improvement** — 양수는 개선이다. 무한대NLL은 삭제·clipping하지 않고 표시했다. paired구간은 결과표를 따른다.

![Out-of-fold predictive improvement](figures/06.png)

[PDF](figures/06.pdf)

7. **Held-out resource distributions** — 상한 추종과 소진 분포다. 관측된 생리 체력 분포가 아니다.

![Held-out resource distributions](figures/07.png)

[PDF](figures/07.pdf)

8. **Independently fitted parameters** — 6개외부fold의 극한해와 변동을 보존했다. 점추정이 생리학적 식별을 뜻하지 않는다.

![Independently fitted parameters](figures/08.png)

[PDF](figures/08.pdf)

9. **Past resources and subsequent movement** — 다음 구간 비용이 이전 체력에 들어가지 않았다. 산점도는 인과 증거가 아니다.

![Past resources and subsequent movement](figures/09.png)

[PDF](figures/09.pdf)

10. **Prospective kinematic prediction** — 같은 Ridge구조에서 자원변수만 추가했다. 서로 다른 종속변수의 절대RMSE는 직접 비교하지 않는다.

![Prospective kinematic prediction](figures/10.png)

[PDF](figures/10.pdf)

11. **Profiles and local identifiability** — 제한예산으로 다른좌표를 재최적화했다. 로그표시 하한1e-20은 원수치를 변경하지 않는다.

![Profiles and local identifiability](figures/11.png)

[PDF](figures/11.pdf)

12. **Full synthetic rally recovery** — 3개비용·active/near-null·각2seed의12자료. 상태/확률 복원오차도 별도 보존했다.

![Full synthetic rally recovery](figures/12.png)

[PDF](figures/12.pdf)

13. **Cost controls and dynamics ablations** — NLL 진단의 전체파라미터 재피팅이다. 주9개모형은 네 목적함수를 모두 탐색했다.

![Cost controls and dynamics ablations](figures/13.png)

[PDF](figures/13.pdf)

14. **Descriptive within-dataset relative effects** — 상태·Q사건·평가표본이 달라 절대성능이나 데이터우열 비교가 아니다. 무한대 값은 표에서 확인한다.

![Descriptive within-dataset relative effects](figures/14.png)

[PDF](figures/14.pdf)

15. **Match-level effects and uncertainty** — paired95%구간과 sign permutation은 paired_statistics.csv에 보존했다. 선수 반복은 추가 의존성이다.

![Match-level effects and uncertainty](figures/15.png)

[PDF](figures/15.pdf)

16. **Continuous-history availability** — 전체 운동학 행수와 처음부터 연속인 랠리 수를 구분했다. 완전 표본은13랠리/6경기다.

![Continuous-history availability](figures/16.png)

[PDF](figures/16.pdf)