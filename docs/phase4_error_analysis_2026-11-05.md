# Phase 4 — Validation Baseline 오류·중앙 Crop 점검

2026-11-05. **이번 Head 비교는 기존 전처리를 그대로 사용한다.** 실제 Gallery/Query와 crop을 점검했지만, 다른 전처리가 더 낫다는 측정 근거는 없다. 전처리 변경 효과와 Head 효과를 섞지 않는다. 향후 crop 실험은 별도 버전에서 Baseline부터 재측정해야 한다.

## 실제 확인 범위와 재현 근거

- 기존 Validation 119장만 디코딩했다: Gallery 19장, Known Query 76장, Unknown Query 24장. 원본 raw SHA와 승인된 RGB 대표 이미지의 pixel SHA를 모두 재검증했다. Test 이미지는 열지 않았고 추론·평가도 실행하지 않았다.
- 기존 CLS 캐시로 기존 1,900개 Query–Gallery cosine을 독립 계산했다. 기존 Baseline CSV와 최대 절대 오차는 `1.1102230246251565e-15`였다. 새로운 모델 추론 결과가 아니다.
- Known Top-1 오류 47건 전체와 Unknown 오수락 12건 전체를 원본·crop 경계·실제 224 crop·정답 Gallery crop·예측 Gallery crop으로 그려 실제 확인했다. Known 정답 29건 중 점수 범위를 고르게 고른 6건도 확인했다. Gallery 19장은 원본과 실제 crop을 별도로 모두 확인했다.
- 결과: `/workspace/carrier-runs/phase4-head-2026-11-05/error-analysis-v2/`. `summary.json`에 입력 파일·스크립트 SHA, `validation_errors_enriched.csv`에 전건 점수·margin·정답 순위, `validation_crop_geometry.csv`에 119장 crop 좌표를 저장했다. 오류 sheet 10장, 정답 대조 sheet 1장, Gallery sheet 2장이다. 최초 `error-analysis/` 출력도 보존했다.

## 정량 결과

기존 Baseline은 Top-1 29/76 = 38.16%, mAP 0.55237, Validation 선택 threshold 0.656487264606105, 식별 F1 0.36496, FPIR 12/24 = 50%, FNIR 51/76 = 67.11%다. Top-1 정답이어도 threshold 미달인 4건이 있어 최종 정답 수락은 25건이다. Known 오식별 수락 24건, Known 거절 27건, Unknown 오수락 12건, Unknown 거절 12건을 구분한다.

| Query 집단 | 수량 | Top-1 cosine 중앙값 | Top-1/2 margin 중앙값 | 원본 면적 보존 중앙값 | 원본 면적 보존 평균 |
|---|---:|---:|---:|---:|---:|
| Known Top-1 정답 | 29 | 0.79749 | 0.09346 | 57.48% | 60.25% |
| Known Top-1 오답 | 47 | 0.67488 | 0.02426 | 57.48% | 58.71% |
| Unknown 오수락 | 12 | 0.72404 | 0.02592 | 76.56% | 69.39% |
| Unknown 거절 | 12 | 0.61190 | 0.03424 | 57.48% | 61.69% |

오답 47건의 정답 ID 순위 중앙값은 4, 평균은 5.49이며, 12건은 정답이 2위다. 오답의 작은 margin은 후보 사이 구분이 약한 상황과 일치하지만, margin을 새 거절 기준으로 채택하거나 이를 독립 성능 개선으로 해석하지 않았다. 자주 잘못 예측된 Gallery는 C140 8건, C51 7건, C18 6건, C160·C75 각 5건이다. Unknown 오수락은 C77 4건, C70 3건, C04·C78 각 2건, C156 1건이다.

## 실제 이미지에서 확인한 실패 양상

이 관찰은 Proxy 라벨을 바꾸는 검수가 아니며 물리적 개체 동일성을 판정하지 않는다. 아래 요인은 동시에 나타날 수 있고 원인별 기여율을 측정한 것은 아니다.

1. **한 장 Gallery의 시점·부분뷰 편향.** C107 Gallery는 바닥과 바퀴의 근접뷰이고, C113 Gallery는 펼친 손잡이와 본체 상단 일부가 대부분이다. C53 Gallery도 손잡이가 크게 보이는 기울어진 부분뷰다. C107은 Top-1 1/6, C113은 1/4(그 1건도 최종 거절), C53은 0/6이다. 정면·후면·측면·바퀴/잠금장치 Query를 이 한 장으로 대표하는 어려움이 보인다. 기존 원본 자체가 부분뷰인 경우에는 중앙 crop만 바꿔도 없는 본체 정보가 복구되지는 않는다.
2. **다른 Proxy ID의 비슷한 구조·시점으로 이동.** C140의 손잡이를 펼친 정면 Query는 C39의 펼친 손잡이 Gallery를 0.82633으로 예측했다. 정답 C140 Gallery는 좁은 측면뷰이고 정답 순위는 5다. C38의 빨간 정면 Query는 색이 다른 C18의 세로 리브 정면 Gallery를 0.80819로 예측했다. C29·C160 등에서도 리브·손잡이·프레임 구조가 비슷한 다른 Gallery를 선택했다. 이것이 실물 동일성을 뜻하지는 않는다.
3. **중앙 crop의 경계 정보 손실.** 기존 규칙은 짧은 변 256으로 bicubic resize한 뒤 중앙 224를 자른다. 정사각형도 원본 면적의 76.56%만 보존하며, 900×1200 이미지는 resize 256×341 후 224×224여서 57.48%를 보존한다. 펼친 손잡이 끝, 바퀴, 본체 상·하단이 잘리는 실제 사례가 있다. C98의 긴 손잡이 Query는 면적 44.55%만 보존하며 손잡이 끝과 본체 하단이 잘린다. 다만 이 수치는 **원본 면적** 보존율이며, 물체 면적 보존율이나 오류 원인 확률이 아니다. Known 정답과 오답의 보존율 중앙값이 같고, 50% 미만은 각각 1건이다.
4. **공유 촬영 배경과 비슷한 외형의 Unknown.** C77→C75 오수락은 같은 커튼/매트 계열 배경과 좁은 측면 구도, 유사한 리브·잠금 구조가 함께 나타난다. C77 측면 Query의 점수는 최대 0.84143이다. C70·C78의 노란 측면 Query도 C140 측면 Gallery를 높은 점수로 선택했다. 일부 오수락은 원본 면적 76.56%가 보존되어 crop 손실만으로 설명되지 않는다. 배경 또는 형태의 인과적 기여는 분리 측정하지 않았다.
5. **매우 국소적인 Query.** C35의 바퀴 근접뷰와 잠금장치 근접뷰는 정답 순위 17, cosine 0.28717 및 정답 순위 17, cosine 0.20842다. 같은 ID 내에도 전체뷰와 근접뷰가 섞여 있고, C140 잠금장치 Query는 Top-1은 정답이나 점수 0.19149로 거절됐다. 낮은 점수의 우연한 1위를 실제 식별 성공과 혼동하면 안 된다.

## Head 비교에 반영할 결정과 한계

- 입력·CLS 캐시·고정 Gallery/Query·평가 함수·현재 중앙 crop을 유지한다. 이번 audit은 Baseline 또는 라벨·분할·원본을 수정하지 않았다.
- 작은 margin과 세밀한 구조 혼동은 Head 학습 비교를 진행할 근거가 된다. 한 장 Gallery의 부분뷰나 누락된 이미지 정보가 Head만으로 해결된다고 보장하지 않는다.
- 각 Head threshold는 Validation에서 기존 규칙으로 선택한다. 학습·하이퍼파라미터 선택에 Test를 쓰지 않는다. Unknown은 학습 라벨에 편입하지 않는다.
- 다음 전처리 연구를 한다면 동일 원본과 분할에서 전체 이미지 보존 resize/pad 등 명시적 대안을 새 버전으로 비교하고, 해당 Baseline 및 CLS 캐시부터 다시 만든다. 현재 비교에 검증되지 않은 대안을 적용하지 않는다.

## 실행 명령

```sh
/workspace/scratch/carrier-baseline-venv/bin/python scripts/analyze_validation_errors.py \
  --data-root /workspace/datasets/carrier-source \
  --phase2-dir /workspace/carrier-runs/recovery-2026-11-05/phase2-replay-v1/phase2 \
  --baseline-dir /workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1 \
  --cache-dir /workspace/carrier-runs/recovery-2026-11-05/phase3-cls-train-validation-v1 \
  --output-dir /workspace/carrier-runs/phase4-head-2026-11-05/error-analysis-v2
```

새 출력 경로만 허용하며 기존 경로가 있으면 디코딩 전에 실패한다. 위 출력은 이미 존재하므로 재실행 시 새 버전 경로를 지정한다.
