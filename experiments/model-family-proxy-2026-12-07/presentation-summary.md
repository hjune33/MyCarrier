# 발표용 요약 · 12월 1일 Proxy 동일 조건 비교

**슬라이드 제목** — 고정 모델 비교에서 추가 학습 Last2의 검색 순위가 가장 높았다

**막대그래프 수치** — 등록 2장 · Gallery 14 ID · Known 25장 · Unknown 36장. Top-1은 각각 Frozen **44%**, Head-only **88%**, LoRA **92%**, 11/18 Last2 **88%**, 12/01 Last2 epoch 4 **100%**.

| 추가 학습 Last2 · 같은 Proxy Query | Top-1 | Known 정답 수락 | FPIR | FNIR |
| --- | ---: | ---: | ---: | ---: |
| 2장 · Validation 선택 | 25/25 | 23/25 | 3/36 (8.33%) | 2/25 (8.00%) |
| 3장 · 후속 검증 후보 | 25/25 | 23/25 | 0/36 (0.00%) | 2/25 (8.00%) |

**발표 멘트** — “임계값은 Validation에서 미등록 오수락을 5% 이하로 제한해 결정했습니다. 이렇게 고른 2장 조합은 Proxy에서 정답을 모두 1위에 올렸지만, 미등록 오수락 3건으로 목표를 넘었습니다. 같은 Query와 등록 ID에서 3장은 정답 수락 23건을 유지했고 오수락은 관측되지 않았습니다. 독립 실물에서도 이 판정 차이가 재현되는지 검증할 필요가 있습니다.”

**그래프 각주** — 고정 체크포인트 · Mean Pooling · 12/01 개발 Proxy · 등록 장수별 Validation 보정 후 고정. 5장 보조 집합의 Known은 3장으로, 주 비교의 선과 연결하지 않는다.

[Top-1 그래프](figures/top1-model-comparison.svg) · [1–3장 그래프](figures/registration-main-1to3.svg) · [전체 지표](metrics.csv) · [실험 보고서](../../docs/model_family_proxy_comparison_2026-12-07.md)
