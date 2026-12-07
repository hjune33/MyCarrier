# 12월 1일 Proxy 동일 조건 모델 비교 — 2026-12-07

본 실험은 Frozen DINOv2, Head-only, LoRA, 11월 18일 Last2, 12월 1일 추가 학습 Last2 epoch 4의 기존 가중치를 사용했다. 주 비교의 Validation에서 선택된 조합은 **추가 학습 Last2·2장**이다. 같은 12월 1일 Proxy에서 이 조합은 Top-1 25/25와 FNIR 2/25를 기록했으나, **FPIR 3/36(8.33%)로 5%를 넘었다.** 같은 Proxy에서 **3장은 Top-1 25/25, FNIR 2/25, FPIR 0/36**이었다. 사전에 선택한 조합은 2장이고, 3장은 독립 평가에서 확인할 후속 후보로 남긴다.

## 평가 집합과 운영점

| 비교 | 등록 | Validation G / K / U | 개발 Proxy G / K / U | 비교 범위 |
| --- | --- | --- | --- | --- |
| 주 비교 `main_1to3` | 1·2·3장 | 33 / 44 / 60 | 14 / 25 / 36 | Validation의 Known이 가장 많은 집합에서 사전 조합 선택 |
| 보조 `common_1to4` | 1·2·3·4장 | 11 / 11 / 60 | 8 / 11 / 36 | 4장까지 공통 Query인 별도 부분집합 |
| 민감도 `sensitivity_1to5` | 1·2·3·4·5장 | 11 / 0 / 60 | 3 / 3 / 36 | 미등록 전용 Validation 보정과 소표본 Proxy |

G는 Gallery ID 수, K는 등록 ID에서 온 Known Query, U는 미등록 Unknown Query 수다. 12월 1일 봉인 데이터 109장과 v2 Validation 282장을 각각 추론해 같은 원본에서 모델별 임베딩을 만들었다. 각 비교 안에서 **모든 모델·등록 장수의 Gallery ID, Query, 전처리와 등록 순서가 동일**하다. 봉인된 원래 2장 조합을 고정하고 그 안에서 원본 SHA 순으로 1장을 정했다. 추가 뷰는 원래 Known 후보에서 SHA 순으로 고르며, 최대 장수에 들어간 등록 뷰와 반복 뷰는 모든 장수의 Query에서 제외했다. 각 입력 벡터를 정규화한 후 평균하고 다시 L2 정규화해 코사인 순위를 계산했다. Frozen은 768D CLS, 나머지는 128D 임베딩을 사용했다. 모델 모두 기존 RGB, bicubic 256, center crop 224, ImageNet 정규화로 처리했다.

임계값은 비교 집합 × 모델 × 장수별로 Validation에서 60개 Unknown의 최고 점수만 사용했다. 내림차순 4번째 점수보다 큰 최소 float64를 채택해 수락 조건 `score ≥ threshold`에서 3/60 이하가 되도록 했다. 점수 동률은 보수적으로 거절한다. 동일 규칙으로 결정한 60개 임계값을 파일로 저장한 뒤 Proxy를 채점했다. 주 비교의 Validation에서 **FNIR 최소, mAP 최대, Top-1 최대, 적은 장수, 모델 키** 순으로 조합을 선택했다. 5장 보정 집합은 5개 뷰가 있는 11 ID에 남는 Known이 없어 1~5장 모두 Validation Top-1·mAP·FNIR·P/R/F1을 공란으로 기록했다. 미등록 보정은 가능했고 Proxy의 5장 지표도 산출했다. 보조 집합은 주 비교와 분모가 다르므로 같은 선으로 연결하거나 조합 선택에 합산할 수 없다. [임계값](../experiments/model-family-proxy-2026-12-07/validation-policies.json)

## 주 비교 · 같은 2장 Gallery에서 모델별 결과

다섯 모델 모두 Proxy G14/K25/U36에서 비교했다. 순위 지표의 분모는 Known 25장이다. 표의 수치는 %이며, mAP는 100을 곱했다. Precision, Recall, F1은 ID를 맞게 수락했는지로 계산한다. 잘못된 Known ID 수락은 FP와 FN에 모두 포함된다.

| 모델 | Top-1 | mAP | FPIR | FNIR | Precision | Recall | F1 | MPS ms/장 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen DINOv2 | 44.00 | 61.26 | 5.56 | 92.00 | 33.33 | 8.00 | 12.90 | 11.940 |
| Head-only | 88.00 | 92.80 | 5.56 | 44.00 | 82.35 | 56.00 | 66.67 | 12.069 |
| LoRA | 92.00 | 95.00 | 2.78 | 44.00 | 93.33 | 56.00 | 70.00 | 13.173 |
| Last2 · 11/18 | 88.00 | 93.33 | 2.78 | 44.00 | 93.33 | 56.00 | 70.00 | 12.166 |
| Last2 epoch 4 · 12/01 | **100.00** | **100.00** | **8.33** | **8.00** | 88.46 | 92.00 | 90.20 | 11.937 |

시간은 Mac Studio MPS에서 동일 Proxy 109장을 배치 8로 3회 통과시킨 동기화 모델 forward와 출력 정규화 시간의 중앙값을 109로 나눈 값이다. 사진 해독·전송·검색은 제외했다. 한 Query는 등록 장수와 무관하게 이미지 임베딩을 한 번 계산한다. 장수가 늘어나면 오프라인 등록 시 필요한 임베딩 수가 증가한다. 위 값은 배치 이미지당 시간이다. [막대그래프 SVG](../experiments/model-family-proxy-2026-12-07/figures/top1-model-comparison.svg) · [전체 성능표 CSV](../experiments/model-family-proxy-2026-12-07/metrics.csv) · [추론 시간 CSV](../experiments/model-family-proxy-2026-12-07/inference-timing.csv)

## 등록 장수와 선택 해석

| 추가 학습 Last2 | 주 Validation FPIR / FNIR | 주 Proxy Top-1 | 주 Proxy FPIR / FNIR | 고정 임계값 |
| --- | --- | --- | --- | ---: |
| 1장 | 3/60 · 16/44 | 24/25 | 0/36 · 9/25 | 0.677230 |
| 2장 | **3/60 · 7/44** | **25/25** | **3/36 · 2/25** | 0.664337 |
| 3장 | 3/60 · 9/44 | **25/25** | **0/36 · 2/25** | 0.706494 |

2장은 주 Validation의 FPIR 5%에서 FNIR 15.91%로 선택됐다. Proxy에서 2장은 23/25를 정답 수락했지만 오수락 3건이 있었다. 3장도 23/25를 정답 수락했다. 2장 대비 Known 한 건을 회복하고 다른 한 건을 놓쳤으며, 세 Unknown 오수락을 모두 거절했다. 0/36은 관측 결과다. Unknown 36장은 8개 출처 그룹이므로 독립 실물에서 5% 목표 충족을 단정하기에는 부족하다.

- **4장 보조 집합**에서 epoch 4의 3장과 4장은 Top-1 11/11, FNIR 0/11이었다. FPIR은 0/36에서 2/36으로 늘었다. 더 많은 등록 뷰가 FPIR을 항상 낮추지는 않았다.
- **5장 민감도 집합**에서 epoch 4의 4장과 5장은 모두 Top-1 3/3, mAP 1.0, FNIR 0/3, FPIR 2/36(5.56%)였다. Known 한 건이 33.33%p이며, Validation G11과 Proxy G3의 규모 차이도 있다. 5장에 대한 정책 선택 근거는 제한적이다.
- **최종 발표 문장** — “같은 2장 Gallery에서 추가 학습 Last2의 Top-1은 100%였지만 미등록 오수락은 3/36이었습니다. 세 번째 사진을 넣어도 성공적으로 수락한 정답 수는 23/25였고, 같은 Proxy에서 오수락은 0/36이었습니다. 독립 촬영에서 이 결과가 반복되는지 확인해야 합니다.”

[1–3장 선그래프](../experiments/model-family-proxy-2026-12-07/figures/registration-main-1to3.svg) · [1–4장 보조 그래프](../experiments/model-family-proxy-2026-12-07/figures/registration-common-1to4.svg) · [1–5장 민감도 그래프](../experiments/model-family-proxy-2026-12-07/figures/registration-sensitivity-1to5.svg)

## 실제 오류 사례 · 주 Proxy

사례는 저장된 판정에서 선택하고 원본과 등록 뷰를 육안 대조했다. 점수는 정규화 벡터의 코사인 값이다. 사진 특징은 가능한 설명이며 원인 분리 실험은 수행 범위 밖이다.

| 사례 | 이전 판정 | 비교 판정 | 관찰 |
| --- | --- | --- | --- |
| E01 · Known 오식별 | Frozen 2장, 오답 수락 0.82240 ≥ 0.80804 | epoch 4 2장, 정답 수락 0.74110 ≥ 0.66434 | 질의와 오답 모두 어두운 소프트 케이스다. 정답 등록에는 넓은 정면이 없었다. |
| E02 · 정답 회복 | epoch 4 2장, 정답 1위 거절 0.62426 < 0.66434 | epoch 4 3장, 정답 수락 0.70702 ≥ 0.70649 | 은색 케이스 손잡이·잠금부가 질의에 크게 보인다. 추가 등록 사진도 손잡이 쪽 뷰였다. |
| E03 · 남은 미탐 | epoch 4 2장, 정답 1위 거절 0.49241 < 0.66434 | epoch 4 3장, 정답 1위 거절 0.59495 < 0.70649 | 질의에는 등판의 손잡이 레일이 보였고, 등록 사진에서 같은 구조가 충분히 드러나지 않았다. |
| E04 · Unknown 오수락 | epoch 4 2장, 오수락 0.70858 ≥ 0.66434 | epoch 4 3장, 거절 0.64532 < 0.70649 | 좁고 어두운 측면 윤곽이 비슷하다. 2장의 오수락 3건은 이 미등록 그룹 하나에서 나왔다. |

## 누출 검증과 재현

- 11월 v2 Train 1,254장과 12월 Train 1,472장 각각을 Validation 및 Proxy와 비교해 알려진 ID·출처 그룹·view group·원본 SHA 교차가 0이었다. 동일 기준으로 생성된 별도 보존 인벤토리에서 RGB SHA와 pHash 거리 6 이하 후보도 0이었다. 두 개발 집합, 과거 v2 Test 메타데이터, 모든 비교의 등록과 Query 경계도 검산했다. 근접 해시 기준은 알려진 자료 범위의 점검이며, 인터넷 원출처·미매핑 실물·사전학습 데이터 포함 여부는 확인할 수 없다.
- 저장 임베딩으로 성능 120행, 임계값 60개, Proxy 판정 2,830건을 별도 산식으로 재현했다. 원래 Phase 7 모델의 검증 캐시와 새 추론을 대조했고 Head-only의 최대 원소 차이는 4.18×10⁻⁷, 나머지의 비교된 캐시는 일치했다. 기존 관련 테스트 37개가 통과했다. 기존 모델·봉인 데이터는 SHA로 확인했다. 새 학습과 보호 Test 추론은 0회다.
- `scripts/model_family_proxy.py prepare`의 프로토콜 SHA는 `9b1d1332804f712f8eaecb43fe678e58ce8c45a51dfafc9e83644a15f103d813`이다. `scripts/model_family_proxy_extract.py`로 로컬 MPS 임베딩을 계산하고, `model_family_proxy.py evaluate`로 봉인된 프로토콜을 적용했다. 폴더와 원본별 판정은 `carrier-runs/model-family-proxy-2026-12-07/`의 별도 경로에 보존했다. 이 이미 본 12월 Proxy는 개발 비교용이며, 독립 실물 평가와 배포 결정은 별도다. [검산 영수증](../experiments/model-family-proxy-2026-12-07/independent-verification.json) · [추론 영수증](../experiments/model-family-proxy-2026-12-07/embedding-receipt.json)
