# 2026-10-15 — Frozen DINOv2의 동일/다른 실물 유사도 분리도 사후 분석

**상태: 기존 MPS 실측 CSV를 이용한 정량 기술 통계 계산 완료. 추가 추론·학습·독립 Test·새 자료 수집은 미실행.**

## 출처·공식

- 원본: `finetuning-study/results/positive-pairs.csv`, `finetuning-study/results/real-hard-negatives.csv`.
- 대상: 사용자 확인 05 제품군 4 physical ID의 기본 RGB12개. Positive: `partial_diagnostic=False` 21개 이미지쌍. Negative: 서로 다른 실제 물리 ID의 이미지쌍 45개/6 physical 관계. 동일 원본 사진에 함께 담긴 다른 물체 음성쌍 4개.
- 경험적 pairwise ROC-AUC = positive·negative 모든 점수쌍에서 `(positive>negative) + 0.5*(positive=negative)` 비율. 값은 이미지쌍 수준의 **개발 데이터 서술 통계**이며 통계적으로 독립한 Test-AUC가 아님.
- threshold는 새로 최적화하지 않았다. 결과를 보고 arm을 선택한 공식 정확도로 사용하지 않는다.

| arm | Positive 이미지쌍 | Negative 이미지쌍 | Positive 중앙값 | Negative 중앙값 | Pairwise AUC | 같은 원본 음성쌍 4개 제외 AUC |
|---|---:|---:|---:|---:|---:|---:|
| padded__letterbox224 | 21 | 45 | 0.585297 | 0.617636 | **0.480423** | 0.512195 |
| padded__center224 | 21 | 45 | 0.524086 | 0.606846 | **0.486772** | 0.511034 |
| tight__letterbox224 | 21 | 45 | 0.627486 | 0.620137 | 0.518519 | 0.550523 |
| padded__C4_mean | 21 | 45 | 0.684718 | 0.704785 | 0.493122 | 0.521487 |

**해석:** 기준 letterbox에서 동일실물 점수가 다른실물 점수보다 높게 분리되지 않았다. 0.4804는 '이 작은 개발 표본의 유사도 분리 실패'를 나타내며, 크기·색상·각도·ROI·배경이 모두 얽힌 4개 ID/6 physical 음성관계에서 계산됐다. 음성쌍을 같은 원본 제외시 AUC가 0.5122로 달라지므로 구성 민감도가 크다.

**한계:** (1) 21/45 이미지쌍은 상호 의존적이다; (2) 05 동일 상품 계열에 국한된다; (3) 같은 개발 실험의 사후 점수다; (4) 현재 독립 train/final Test 실물0, human ROI accept0; (5) DINOv2를 파인튜닝하면 효과가 개선된다는 근거는 없다. 서비스 실사용 정확도/공항 오탐률/통계적 유의성을 주장하지 않는다.

**발표에 사용할 수 있는 문장:** 'Frozen DINOv2로 같은 디자인 계열 실물4개의 Positive 21 이미지쌍과 Negative 45 이미지쌍을 비교했을 때 경험적 pairwise AUC는 0.480으로, 이 작은 개발 표본에서 서로 다른 실물의 특징 표현을 충분히 분리하지 못했다. 독립 자료에서의 파인튜닝 효과 검증은 후속 과제다.'

**계산 검증 방식:** 저장된 각 CSV를 행별로 읽어 `arm`과 `partial_diagnostic`/ `same_original_photo`를 필터링하고, 모든 양성×음성 점수 비교를 수행했다. 기존 추론 결과 파일은 변경하지 않았다.
