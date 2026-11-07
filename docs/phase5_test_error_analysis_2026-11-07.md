# Phase 5 — 고정 Test 오탐·미탐 이미지 분석

2026-11-07 (Asia/Seoul). **Head의 known 검색 개선은 Test에서도 유지됐지만 unknown 거절 성능은 Validation만큼 일반화되지 않았다.** 아래 내용은 완료된 한 번의 고정 Test에서 저장한 결과를 분석한 것이다. 모델·Threshold·분할·라벨을 바꾸거나 추론을 다시 실행하지 않았다.

## 확인한 자료와 전건 이미지 증거

Test 24 ID·128장에는 Gallery 19장, known Query 83장, unknown Query 26장이 있다. 저장된 두 모델의 각 Query–Gallery 2,071개 점수와 순위를 비교했고, 순위·수락 판정·Top-1/mAP/P/R/F1/FPIR/FNIR을 CSV에서 다시 계산한 차이는 모두 0이었다. 이 검산은 모델 추론이 아니다.

원본·승인된 대표 RGB pixel SHA를 128장 전부 다시 확인했다. 두 모델 중 하나라도 최종 known 식별에 실패하거나 unknown을 수락한 Query의 합집합은 **85장**이다. 이를 17장 시트에 모두 기록했으며, 고정 Gallery 19장의 전체 이미지와 crop은 별도 2장 시트에 기록했다. **19장 시트를 실제로 열어 전부 확인했다.** 각 오류 행에는 전체 Query와 crop 경계, 정확한 중앙 224 crop, 정답 Gallery crop(unknown은 없음), Baseline 예측 Gallery crop, Head 예측 Gallery crop, 두 점수·고정 Threshold·판정을 함께 표시했다. 확대·축소는 표시 목적이며 평가 입력을 바꾼 것이 아니다.

- [전건 이미지 HTML](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/index.html)
- [짝지은 Query CSV](../experiments/phase5-test-2026-11-07/error-analysis-v1/paired_query_changes.csv), [분석 요약](../experiments/phase5-test-2026-11-07/error-analysis-v1/summary.json), [crop 좌표 CSV](../experiments/phase5-test-2026-11-07/error-analysis-v1/test_crop_geometry.csv)
- 이미지 원본과 시트는 Git 밖의 `/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1`에 보관한다. 저장 위치의 파일 존재만으로 독립 외부 백업 완료를 주장하지 않는다.

## 오탐·미탐 수량

Baseline Threshold는 `0.656487264606105`, Head Threshold는 `0.3986330161015996`로 Validation에서 정한 값을 그대로 적용했다.

| 항목 | Baseline | 선택 Head |
| --- | ---: | ---: |
| Known Top-1 정답 / 83 | 32 | 66 |
| 올바른 known ID 수락 | 22 | 50 |
| 잘못된 known ID 수락 | 17 | 10 |
| Known 거절 | 44 | 23 |
| Unknown 오수락 / 26 | 15 | 13 |
| Unknown 거절 / 26 | 11 | 13 |

Known 오식별 수락은 FP와 FN 양쪽에 포함한다. 따라서 Head의 FN 33건은 오식별 수락 10건과 known 거절 23건의 합이다. 거절 23건 중 **16건은 Top-1 ID가 맞지만 점수가 고정 Threshold보다 낮은 경우**다. 높은 순위 정확도와 최종 수락 성공을 구분해야 한다.

같은 Query를 짝지으면 known Top-1은 오답→정답 37건, 정답→오답 3건, 정답 유지 29건, 오답 유지 14건이다. 올바른 known 수락은 새로 얻은 30건과 잃은 2건으로 순증 28건이다. Unknown은 기존 오수락 9건이 해소됐지만 7건이 새로 생겼고, 6건은 두 모델 모두 오수락했다. FPIR의 순감소는 **2/26=7.69pp**에 그친다.

| Unknown ID | Query 수 | Baseline 오수락 | Head 오수락 |
| --- | ---: | ---: | ---: |
| C149 | 4 | 3 | 3 |
| C30 | 6 | 3 | 4 |
| C37 | 6 | 6 | 2 |
| C40 | 5 | 1 | 2 |
| C45 | 5 | 2 | 2 |

C37의 개선과 C30·C40의 악화가 함께 존재한다. 평균 FPIR만으로 모든 unknown 유형에서 개선됐다고 해석하지 않는다.

## 실제 이미지에서 확인한 양상

이 관찰은 기존 Proxy ID를 사용한 설명이다. 비슷한 외형을 같은 실물의 증거로 간주하거나 라벨을 정정하지 않았고, 색·배경·crop의 인과적 기여율도 측정하지 않았다.

**유사한 금속 하드케이스의 known 혼동과 unknown 오수락.** C02의 은색 정면 Query는 Baseline이 C02로 0.76244에 정답 수락했지만, Head는 C150으로 0.56718에 오식별 수락했다. 정답 C02는 2위이고 점수 차이는 0.02117이다. C02와 C150 Gallery에는 은색 리브·모서리·손잡이 구조가 보이지만 Gallery의 방향과 촬영 구도가 다르다. C149의 은색 측면 Query `419005512_3_1784344858.webp`는 Baseline에서 0.57341로 거절됐으나 Head에서 C150을 0.46204로 새로 수락했다. Known 구분을 개선한 Head가 모든 비등록 케이스를 분리한 것은 아니다. [이미지 1](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-01.jpg) · [이미지 4](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-04.jpg).

**일부 색·무늬 및 측면 구조의 known 순위 개선.** C147의 화살표 무늬 정면 2장과 C162의 모노그램·지퍼·손잡이 여러 Query는 Baseline의 다른 ID 예측에서 Head의 정답으로 바뀌었다. C26의 초록색 Query 4장 중 Baseline의 최종 정답 수락은 0장이었고 Head는 3장이었다. 이와 달리 C162의 바퀴 근접뷰는 Head에서도 정답 2위·최고 점수 0.1935로 거절됐다. 식별 가능한 단서가 보이는 장면과 국소적인 부품 장면의 차이를 확인할 수 있지만, 특정 시각 단서가 개선의 원인이라고 단정하지 않는다. [이미지 3](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-03.jpg) · [이미지 7](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-07.jpg) · [이미지 9](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-09.jpg).

**Softcase의 전후·측면 차이와 남은 퇴행 사례.** C132의 검은색 정면/상단 Query 2장은 두 모델 모두 C141로 잘못 예측했다. C132 Gallery는 옆으로 눕힌 다른 면이고, C141 Gallery는 글자가 있는 정면이다. C89의 초록색 후면 Query `444878154_6_1793518500.webp`는 Baseline에서 0.72168로 정답 수락됐으나 Head에서는 C141을 0.55337로 오식별 수락했다. C89 Gallery는 손잡이·잠금장치가 있는 상단 근접뷰여서 Query의 본체 후면과 보이는 정보가 다르다. [이미지 2](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-02.jpg) · [이미지 15](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-15.jpg).

**Top-1은 맞아도 거절되는 known.** C112의 본체 표면 근접뷰 `444131116_9_1793268665.webp`는 두 모델 모두 정답 1위였으나 Head 점수 0.31090로 거절됐다. C153의 측면·늘린 손잡이 Query도 Head가 정답 1위를 회복했지만 0.3320/0.3322로 거절했다. 가장 국소적인 힌지 Query는 Head 정답 2위·최고 점수 0.38785로 거절됐다. Test를 보고 Threshold를 낮추지 않았으며, 이런 실패를 정답 검색 성공에 포함하지 않았다. [이미지 2](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-02.jpg) · [이미지 6](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-06.jpg).

**새로운 unknown 오수락은 여러 재질·색에 걸쳐 발생.** C30의 흰색 후면 Query `CleanShot 2026-11-02 at 10.36.41@2x.png`는 Baseline에서 C02·0.61922로 거절됐으나 Head에서는 C02·0.49644로 수락됐다. C45의 어두운 바닥·바퀴 Query `CleanShot 2026-11-02 at 11.11.56@2x.png`도 Baseline에서 거절, Head에서는 C172·0.54889로 수락됐다. 후자는 Head 1·2위 점수 차이가 0.13650이므로 큰 margin도 여기서는 실물 식별의 보증이 아니다. 반대로 분홍색 C37 정면 여러 장은 Head에서 거절돼 기존 오수락이 해소됐다. 단일 유형의 성공·실패로 unknown 전체를 대표할 수 없다. [이미지 10](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-10.jpg) · [이미지 11](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-11.jpg) · [이미지 13](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/all-errors-13.jpg).

## Gallery·중앙 Crop와 일반화의 한계

19개의 Gallery를 모두 확인했다. C89는 손잡이·잠금장치가 보이는 상단 근접뷰, C95는 옆으로 눕힌 부분뷰, C112는 좁은 측면뷰다. Query에는 전체 정면·후면·바닥·바퀴·로고 근접뷰가 함께 있어 한 장으로 각 ID를 대표하는 한계가 보인다. 같은 ID의 촬영 배경이 비슷한 사례도 있으므로 독립 세션·배경 일반화가 검증됐다고 주장하지 않는다. [Gallery 1](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/fixed-gallery-01.jpg) · [Gallery 2](/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/fixed-gallery-02.jpg).

고정 전처리는 짧은 변 256 bicubic resize→중앙 224 crop이다. 펼친 손잡이 끝과 바퀴가 잘리는 사례가 있고, C02 Gallery의 원본 면적 보존율은 43.08%다. 다만 Head의 known 최종 성공군과 실패군의 원본 면적 보존 중앙값은 모두 **57.48%**이고 평균도 59.51%/59.12%다. 이 값은 원본 사진 면적 비율이며 대상 정보량이나 실패 원인 비율이 아니다. 부분뷰 자체에 없는 정보는 crop 변경만으로 되살릴 수 없다. 대체 전처리를 평가하지 않았으므로 개선 효과를 주장하지 않는다.

선택 Head는 Validation Top-1 78.95%→Test 79.52%, mAP 0.85859→0.87390으로 known 순위를 유지했지만, 식별 Precision 83.08%→68.49%, Recall 71.05%→60.24%, F1 0.76596→0.64103, FPIR 20.83%→50%, FNIR 28.95%→39.76%로 달라졌다. 이는 이번 고정 Threshold의 오픈셋 수락·거절이 새로운 ID 집합에서 같은 수준을 유지하지 못했음을 보여준다. Test와 Validation의 ID·시점·unknown 구성은 다르며, 여러 모델·checkpoint를 골랐던 Validation의 선택 편향도 있으므로 차이의 원인을 과적합 하나로 확정하지 않는다.

Unknown은 5 ID·26장뿐이다. 사진들이 같은 ID에 묶여 있어 26개의 독립 현장 시행처럼 해석할 수 없다. Proxy 폴더 승인 라벨은 물리적 동일성·제품 모델·출처·독립 세션 일반화의 완전한 검증도 아니다. Baseline 대비 개선은 이 고정 Proxy Test의 결과이며 공항 운영 성능이나 낮은 FPIR 달성의 증거는 아니다.

다음 연구는 (1) 실물·출처가 확인된 다양한 unknown/동일 제품의 다른 실물과 독립 촬영 세션을 확보해 별도 개발·향후 평가 세트를 설계하고, (2) Train/Validation에서만 다중 시점 Gallery 및 전체 이미지 보존 전처리를 각각 Baseline부터 비교하며, (3) 운영상 허용할 FPIR 목표를 먼저 정한 뒤 별도 개발 데이터에서 수락 규칙을 검증하는 순서가 적절하다. 현재 Test는 이미 열람했으므로 후속 모델·Threshold를 이 Test에 맞춰 조정하고 독립 최종 성능으로 재보고하지 않는다. 이번 선택 모델과 Threshold는 그대로 보존한다.

## 분석 재현

아래는 모델을 실행하지 않고 완료된 결과만 분석하는 명령이다. 기존 출력이 있으면 거부하므로 재분석이 필요할 때는 새 분석 폴더를 사용한다. Test 실행 명령을 다시 호출할 필요가 없다.

```sh
/workspace/scratch/carrier-baseline-venv/bin/python scripts/analyze_locked_test_errors.py \
  --data-root /workspace/datasets/carrier-source \
  --phase2-dir /workspace/MyCarrier/recovery/2026-11-05/phase2-replay-v1/phase2 \
  --test-dir /workspace/carrier-runs/phase5-test-2026-11-07/test-v1 \
  --output-dir /workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1
```
