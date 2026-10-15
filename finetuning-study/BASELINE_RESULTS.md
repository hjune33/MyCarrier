# 동결 DINOv2 실제 측정 결과

모든 새 비교는 이미 검토한 development 자료다. ROI human accept 0, 나머지17개 폴더 identity pending이다. 실제 공항 성능·독립 final Test·파인튜닝 개선을 검증하지 않았다.

실행 모델 facebook/dinov2-base, revision f9e44c814b77203eaa57a6bdbbd535f21ede1415, weights SHA d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841. 322개 입력/768D, mps, frozen/eval/inference mode, optimizer0. 모델 로드+배치 특징/체크포인트 단계 8.389초(원본 읽기·변환 시간 제외). 기존 processor와36개 tensor 완전 일치, 기존 letterbox18개 embedding 최대차0. 전체88개 비교를 아래에 빠짐없이 보고한다. 이 반복 결과88개는 독립 표본88개가 아니다.

basic4는4 Gallery ID·7Query(네이비S4/L3); matched4는 같은4Gallery에 paired Query5개; g1/g2는네이비2Gallery ID·동일Query5개다. Top3는2개 Gallery에서는 항상1이므로 판별력이 없다. per-ID/per-view는 CSV의 JSON 열과 confusion.csv를 참고한다.

고정5Query는 전부 현재 AI 시점 라벨상 상단이다. 기본7Query도 상단5/측면2이며 사람의 시점 승인은 아직 없다. 정면·후면을 포함한 보편적 시점 성능이나 자연 촬영의 전체 분포를 검증한 것이 아니다. 각 조건의 실물·시점 분모를 유지해 해석해야 한다.

| arm | design | match | Q | Top1% | Top3% | mean margin |
| --- | --- | --- | --- | --- | --- | --- |
| padded__center224 | basic4 | mean | 7 | 0.0 | 71.4 | -0.3693 |
| padded__center224 | matched4 | mean | 5 | 0.0 | 60.0 | -0.4015 |
| padded__center224 | g1 | mean | 5 | 60.0 | 100.0 | 0.0002 |
| padded__center224 | g1 | max | 5 | 60.0 | 100.0 | 0.0002 |
| padded__center224 | g2same | mean | 5 | 40.0 | 100.0 | -0.0381 |
| padded__center224 | g2same | max | 5 | 40.0 | 100.0 | -0.0395 |
| padded__center224 | g2diverse | mean | 5 | 40.0 | 100.0 | 0.0040 |
| padded__center224 | g2diverse | max | 5 | 80.0 | 100.0 | 0.0184 |
| padded__letterbox224 | basic4 | mean | 7 | 0.0 | 71.4 | -0.1267 |
| padded__letterbox224 | matched4 | mean | 5 | 0.0 | 60.0 | -0.1484 |
| padded__letterbox224 | g1 | mean | 5 | 60.0 | 100.0 | 0.0072 |
| padded__letterbox224 | g1 | max | 5 | 60.0 | 100.0 | 0.0072 |
| padded__letterbox224 | g2same | mean | 5 | 40.0 | 100.0 | 0.0038 |
| padded__letterbox224 | g2same | max | 5 | 40.0 | 100.0 | 0.0031 |
| padded__letterbox224 | g2diverse | mean | 5 | 60.0 | 100.0 | 0.0083 |
| padded__letterbox224 | g2diverse | max | 5 | 60.0 | 100.0 | 0.0050 |
| padded__long_axis_CW | basic4 | mean | 7 | 0.0 | 71.4 | -0.1267 |
| padded__long_axis_CW | matched4 | mean | 5 | 0.0 | 60.0 | -0.1484 |
| padded__long_axis_CW | g1 | mean | 5 | 60.0 | 100.0 | 0.0072 |
| padded__long_axis_CW | g1 | max | 5 | 60.0 | 100.0 | 0.0072 |
| padded__long_axis_CW | g2same | mean | 5 | 40.0 | 100.0 | 0.0038 |
| padded__long_axis_CW | g2same | max | 5 | 40.0 | 100.0 | 0.0031 |
| padded__long_axis_CW | g2diverse | mean | 5 | 60.0 | 100.0 | 0.0083 |
| padded__long_axis_CW | g2diverse | max | 5 | 60.0 | 100.0 | 0.0050 |
| padded__C4_mean | basic4 | mean | 7 | 0.0 | 42.9 | -0.1961 |
| padded__C4_mean | matched4 | mean | 5 | 0.0 | 40.0 | -0.1993 |
| padded__C4_mean | g1 | mean | 5 | 40.0 | 100.0 | 0.0046 |
| padded__C4_mean | g1 | max | 5 | 40.0 | 100.0 | 0.0046 |
| padded__C4_mean | g2same | mean | 5 | 40.0 | 100.0 | -0.0098 |
| padded__C4_mean | g2same | max | 5 | 40.0 | 100.0 | -0.0078 |
| padded__C4_mean | g2diverse | mean | 5 | 80.0 | 100.0 | 0.0067 |
| padded__C4_mean | g2diverse | max | 5 | 60.0 | 100.0 | 0.0033 |
| tight__center224 | basic4 | mean | 7 | 0.0 | 57.1 | -0.4444 |
| tight__center224 | matched4 | mean | 5 | 0.0 | 60.0 | -0.5117 |
| tight__center224 | g1 | mean | 5 | 60.0 | 100.0 | 0.0324 |
| tight__center224 | g1 | max | 5 | 60.0 | 100.0 | 0.0324 |
| tight__center224 | g2same | mean | 5 | 40.0 | 100.0 | -0.0252 |
| tight__center224 | g2same | max | 5 | 40.0 | 100.0 | -0.0268 |
| tight__center224 | g2diverse | mean | 5 | 80.0 | 100.0 | 0.0363 |
| tight__center224 | g2diverse | max | 5 | 80.0 | 100.0 | 0.0493 |
| tight__letterbox224 | basic4 | mean | 7 | 14.3 | 57.1 | -0.1564 |
| tight__letterbox224 | matched4 | mean | 5 | 0.0 | 40.0 | -0.2015 |
| tight__letterbox224 | g1 | mean | 5 | 40.0 | 100.0 | -0.0058 |
| tight__letterbox224 | g1 | max | 5 | 40.0 | 100.0 | -0.0058 |
| tight__letterbox224 | g2same | mean | 5 | 40.0 | 100.0 | -0.0122 |
| tight__letterbox224 | g2same | max | 5 | 40.0 | 100.0 | -0.0095 |
| tight__letterbox224 | g2diverse | mean | 5 | 60.0 | 100.0 | 0.0034 |
| tight__letterbox224 | g2diverse | max | 5 | 40.0 | 100.0 | 0.0091 |
| tight__long_axis_CW | basic4 | mean | 7 | 14.3 | 57.1 | -0.1564 |
| tight__long_axis_CW | matched4 | mean | 5 | 0.0 | 40.0 | -0.2015 |
| tight__long_axis_CW | g1 | mean | 5 | 40.0 | 100.0 | -0.0058 |
| tight__long_axis_CW | g1 | max | 5 | 40.0 | 100.0 | -0.0058 |
| tight__long_axis_CW | g2same | mean | 5 | 40.0 | 100.0 | -0.0122 |
| tight__long_axis_CW | g2same | max | 5 | 40.0 | 100.0 | -0.0095 |
| tight__long_axis_CW | g2diverse | mean | 5 | 60.0 | 100.0 | 0.0034 |
| tight__long_axis_CW | g2diverse | max | 5 | 40.0 | 100.0 | 0.0091 |
| tight__C4_mean | basic4 | mean | 7 | 0.0 | 42.9 | -0.1971 |
| tight__C4_mean | matched4 | mean | 5 | 0.0 | 40.0 | -0.2113 |
| tight__C4_mean | g1 | mean | 5 | 40.0 | 100.0 | -0.0103 |
| tight__C4_mean | g1 | max | 5 | 40.0 | 100.0 | -0.0103 |
| tight__C4_mean | g2same | mean | 5 | 40.0 | 100.0 | -0.0270 |
| tight__C4_mean | g2same | max | 5 | 40.0 | 100.0 | -0.0217 |
| tight__C4_mean | g2diverse | mean | 5 | 60.0 | 100.0 | -0.0021 |
| tight__C4_mean | g2diverse | max | 5 | 40.0 | 100.0 | 0.0064 |
| stress__low_resolution56 | basic4 | mean | 7 | 14.3 | 71.4 | -0.1087 |
| stress__low_resolution56 | matched4 | mean | 5 | 0.0 | 60.0 | -0.1324 |
| stress__low_resolution56 | g1 | mean | 5 | 40.0 | 100.0 | -0.0038 |
| stress__low_resolution56 | g1 | max | 5 | 40.0 | 100.0 | -0.0038 |
| stress__low_resolution56 | g2same | mean | 5 | 40.0 | 100.0 | -0.0014 |
| stress__low_resolution56 | g2same | max | 5 | 40.0 | 100.0 | 0.0062 |
| stress__low_resolution56 | g2diverse | mean | 5 | 20.0 | 100.0 | -0.0030 |
| stress__low_resolution56 | g2diverse | max | 5 | 40.0 | 100.0 | -0.0065 |
| stress__brightness065 | basic4 | mean | 7 | 0.0 | 57.1 | -0.1216 |
| stress__brightness065 | matched4 | mean | 5 | 0.0 | 40.0 | -0.1458 |
| stress__brightness065 | g1 | mean | 5 | 40.0 | 100.0 | 0.0103 |
| stress__brightness065 | g1 | max | 5 | 40.0 | 100.0 | 0.0103 |
| stress__brightness065 | g2same | mean | 5 | 40.0 | 100.0 | 0.0052 |
| stress__brightness065 | g2same | max | 5 | 40.0 | 100.0 | 0.0028 |
| stress__brightness065 | g2diverse | mean | 5 | 60.0 | 100.0 | 0.0089 |
| stress__brightness065 | g2diverse | max | 5 | 60.0 | 100.0 | 0.0032 |
| stress__occlusion10 | basic4 | mean | 7 | 0.0 | 100.0 | -0.0769 |
| stress__occlusion10 | matched4 | mean | 5 | 0.0 | 100.0 | -0.0824 |
| stress__occlusion10 | g1 | mean | 5 | 100.0 | 100.0 | 0.0233 |
| stress__occlusion10 | g1 | max | 5 | 100.0 | 100.0 | 0.0233 |
| stress__occlusion10 | g2same | mean | 5 | 60.0 | 100.0 | 0.0076 |
| stress__occlusion10 | g2same | max | 5 | 60.0 | 100.0 | 0.0018 |
| stress__occlusion10 | g2diverse | mean | 5 | 60.0 | 100.0 | 0.0120 |
| stress__occlusion10 | g2diverse | max | 5 | 60.0 | 100.0 | 0.0005 |

## Open-set: calibration만으로 threshold 결정

calibration known4/unknown1 Query(각1physical); transfer known4/unknown3(각1physical). physical/source 교집합0. black partial과그레이에서 정한 threshold를네이비에 고정했다. FMR=FP/(FP+TN), FNMR=FN/(FN+TP); watch-one knownness 과제라 accepted known은 해당 단일 Gallery ID다. 상관된3 unknown Query를3개 독립 실물로 계산하지 않는다. Precision/recall/rejection은 open-set-transfer.csv에 있다.

| arm | G | threshold | TP | FP | FN | TN | F1 | FMR | FNMR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| padded__center224 | 1 | 0.634389 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| padded__center224 | 2 | 0.646768 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| padded__letterbox224 | 1 | 0.656200 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| padded__letterbox224 | 2 | 0.623588 | 2 | 3 | 2 | 0 | 0.444 | 1.000 | 0.500 |
| padded__long_axis_CW | 1 | 0.656200 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| padded__long_axis_CW | 2 | 0.623588 | 2 | 3 | 2 | 0 | 0.444 | 1.000 | 0.500 |
| padded__C4_mean | 1 | 0.697670 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| padded__C4_mean | 2 | 0.741818 | 2 | 2 | 2 | 1 | 0.500 | 0.667 | 0.500 |
| tight__center224 | 1 | 0.617768 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| tight__center224 | 2 | 0.630132 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| tight__letterbox224 | 1 | 0.657187 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| tight__letterbox224 | 2 | 0.625310 | 2 | 2 | 2 | 1 | 0.500 | 0.667 | 0.500 |
| tight__long_axis_CW | 1 | 0.657187 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| tight__long_axis_CW | 2 | 0.625310 | 2 | 2 | 2 | 1 | 0.500 | 0.667 | 0.500 |
| tight__C4_mean | 1 | 0.725199 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| tight__C4_mean | 2 | 0.744122 | 2 | 2 | 2 | 1 | 0.500 | 0.667 | 0.500 |
| stress__low_resolution56 | 1 | 0.492989 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| stress__low_resolution56 | 2 | 0.525495 | 4 | 3 | 0 | 0 | 0.727 | 1.000 | 0.000 |
| stress__brightness065 | 1 | 0.654690 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| stress__brightness065 | 2 | 0.623268 | 2 | 3 | 2 | 0 | 0.444 | 1.000 | 0.500 |
| stress__occlusion10 | 1 | 0.682901 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |
| stress__occlusion10 | 2 | 0.676336 | 1 | 1 | 3 | 2 | 0.333 | 0.333 | 0.750 |

## 별도 촬영 추가 실험

| processor | Q | nominal rank1 | positive cosine range | >=old .79 |
| --- | --- | --- | --- | --- |
| center | 5 | 5 | 0.540336–0.647480 | 0 |
| letterbox | 5 | 5 | 0.538252–0.665970 | 0 |

Gallery30장을 SHA로 복구하고 과거4/5를 합친 명목9그룹이다. 두 처리 모두5/5 nominal rank1이지만, 서로 다른 실물이라는 나머지 관계가 미확인이라 **독립 physical-ID 정확도5/5가 아니다**. 한 영상5프레임이다. center 결과는 과거0.540–0.647과 일치하며0.79 수용0/5다. 새 threshold는 고르지 않았다.

## 과거 라벨 오류 감사

400개 기존 점수를 고정한 채8개 음성→양성을 재분류했다. 과거 threshold.79의 F1 0.820513→0.744186, TP/FP/FN/TN=32/6/8/354→32/6/16/346. 예전 Top1 40/40은 명목라벨 또는 동일실물 투영 결과이며10개 독립실물의 증명이 아니다. old threshold 재최적화·merged prototype 새평가·open-set 운영성능과 구분한다.
