# 일반 상대와 악셀센 상대 모의랠리 분석 재현

## 원자료

- [일반 상대 M0·M3 모의랠리](https://github.com/lollipop190000/badminton_algorithm/releases/tag/regular-rally-raw-20261206)
- [악셀센 상대 M0·M3 모의랠리](https://github.com/lollipop190000/badminton_algorithm/releases/tag/axelsen-rally-raw-20261205)
- [실제 악셀센 20경기의 원자료 출처와 체크섬](../20261202-axelsen-opponent-comparison/REPRODUCE.md)

두 릴리스의 모델별 ZIP과 `archive_manifest.json`을 받는다. 각 ZIP의 크기와 SHA-256은 릴리스의 manifest 및 [실행 설정](config.json)과 대조한다. 각 상대별 디렉터리에 M0·M3 ZIP을 풀면 해당 모델 폴더 아래에 `RUN.json`, `shots.parquet`, `rallies.parquet`가 생긴다. 실제 경기 ZIP은 기존 인계본 또는 아래 원자료 다운로드 명령으로 준비한다. 재포장한 ZIP은 전체 해시가 달라질 수 있으며, 개별 경기 파일과 재적합한 확률 배열을 검증한다.

## 실행

저장소 루트에서 `requirements-ci.txt`의 의존성을 설치한다. 다음은 Bash 예시다. Windows에서 그림 기본 글꼴은 맑은 고딕이다. 다른 환경에서는 설치된 한글 글꼴을 `--font`로 지정할 수 있다.

```bash
repo="$PWD"
work="$repo/.runtime/rally-analysis-inputs"
out="$repo/.runtime/rally-analysis-output"
reference="$repo/03_cql_v2_policy/results/runs/20261202-axelsen-opponent-comparison"
mkdir -p "$work"
gh release download regular-rally-raw-20261206 -R lollipop190000/badminton_algorithm -D "$work/regular-zip"
gh release download axelsen-rally-raw-20261205 -R lollipop190000/badminton_algorithm -D "$work/axelsen-zip"
for model in M0 M3; do
  python -m zipfile -e "$work/regular-zip/regular-rally-raw-$model.zip" "$work/regular"
  python -m zipfile -e "$work/axelsen-zip/axelsen-rally-raw-$model.zip" "$work/axelsen"
done
python 03_cql_v2_policy/code/scripts/download_axelsen_source.py \
  --manifest-directory "$reference" --archive "$work/axelsen-source.zip"
python run.py exec scripts/build_rally_baseline.py --regular "$work/regular" --axelsen "$work/axelsen" --output "$out/baseline"
python run.py exec scripts/analyze_rallies.py --regular "$work/regular" --axelsen "$work/axelsen" --output "$out/comparison"
python run.py exec scripts/first_shot_check.py --regular "$work/regular" --axelsen "$work/axelsen" --output "$out/comparison"
python run.py exec scripts/plot_rally_analysis.py --output "$out/comparison"
python run.py exec scripts/audit_axelsen_shot_mix.py --archive "$work/axelsen-source.zip" \
  --regular "$work/regular" --axelsen "$work/axelsen" --output "$out/calibration"
```

## 결과

- [기초 통계와 열 설명](baseline/README.md)
- [체력 조건, 종료 유형, 샷 선택과 랠리 전개](comparison/README.md)
- [실제 경기의 하이클리어·언더클리어와 모형 대조](calibration/README.md)
- [실행과 입력·출력 SHA-256](RUN.json)
