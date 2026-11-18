# Phase 10 — 고정 v2 Proxy Test 최종 평가

2026-11-18 (Asia/Seoul). **기존 Last2 seed42·epoch3의 Test289장 추론을1회 완료했다.**
같은 Query에서2장 평균 등록은1장보다 검색 성능과 FNIR이 개선됐다.
미등록 오수락은5% 목표 운영점에서2→2건으로 같고,10% 목표에서3→2건으로 한 건 줄었다.
모델·Validation threshold·Gallery 정책은 결과 확인 후 바꾸지 않았다.

이는 개발에 미사용이던 **고정 v2 Proxy Test**의 결과다. 새로 독립 촬영한 실물·공항 성능을 의미하지 않는다.

## 사전 고정과 실행

| 항목 | 고정 값 |
| --- | --- |
| 모델 | Last2 seed42·epoch3, 추가 학습 없음 |
| Checkpoint SHA | `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973` |
| v2 Lock SHA | `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3` |
| 최종 프로토콜 파일 SHA | `d9a3379413bd5b17f3689cf6aa49ddb0422d0c63fdbe7d915de4900bd959f54a` |
| Test 전 GitHub commit | `cdc9e49f5d6f51e206248cdc1908ec7ab6a8732e` |
| 전처리 | 기존 short256 bicubic→center224→ImageNet, 증강 없음 |
| 실행 | 로컬 Mac Studio MPS·float32·batch8, fallback/유료 GPU 없음 |

프로토콜과 실행 코드13개의 SHA·고정 threshold·누출 검증·복원 증거를 먼저 GitHub에 Push하고 원격 SHA를 확인했다.
그 뒤 두 guard를 기록하고 전체289장의 임베딩을 한 번씩 생성했다. 두 방식과 두 threshold는 같은 벡터를 공유한다.
37개 batch shard·원래 행 순서·전체289×128 coverage를 검증했다.

Test 원본289장의 raw/pixel SHA를 사전에 확인했다. 새 인스턴스의 Validation282 복원 벡터는
기존 벡터와 **완전 일치(오차0)**했고,1장/2장·5%/10%의 고정 수락 판단도 같았다.
모든 parameter를 동결하고 eval/inference mode로 실행했다. 추론 전후 모델 상태 SHA가 같았다.
Test에서 threshold fitting·sweep·Margin·모델 선택·학습은 하지 않았다.

추론 구간12.10초, 관측 MPS driver 최대1.424GiB, 프로세스 최대 RSS0.948GiB, 관측 swap 증가0이었다.
시간에는 batch 저장·검증·자원 측정이 포함되며 모델 준비와 사전 Validation 복원은 별도다.
서비스 batch1 지연시간이나 모바일 처리속도로 해석하지 않는다. MPS/RSS는 합산하지 않는다.

[사전 프로토콜](phase10_v2_test_protocol_2026-11-18.md) ·
[최종 봉인 JSON](../experiments/phase10-v2-test-2026-11-18/sealed-v2/evaluation-protocol.json) ·
[추론 전 원격 확인](../experiments/phase10-v2-test-2026-11-18/pretest-github-verification.json) ·
[모델 복원](../experiments/phase10-v2-test-2026-11-18/model-preflight-v1/model-restoration.json) ·
[1회 완료 표식](../experiments/phase10-v2-test-2026-11-18/test-inference-completed.json)

## 같은 Query와 누출 검증

원래 Test는81 ID·289장(Gallery64·Known Query166·Unknown59)이다.
Phase8/9와 같은 점수와 무관한 최소 raw SHA Known Query1장/ID를2번째 등록으로 사용하는 별도 overlay를 만들었다.
추가 등록 사진·동일 반복 view를 **양쪽** Query에서 제외하고 원래 Lock/역할은 유지했다.

| 항목 | 1장 | 2장 평균 |
| --- | ---: | ---: |
| Gallery 사진 | 64 | 128 |
| Gallery ID prototype | 64 | 64 |
| Known Query | 102장·52 ID | 동일102장·52 ID |
| Unknown Query | 59장·17 Proxy ID | 동일59장·17 Proxy ID |

Query 행·순서·cohort SHA `2c3caec0e1af33de2d564776d0aa4fa2fd267e038e9e2e07757299db17200c68`가 같다.
Train/Validation/Test의 알려진 ID·출처 연결 성분·raw/pixel·반복 view 분리를 확인하고,
등록/Query raw/pixel/view 겹침과 Known/Unknown 출처 성분 겹침을 차단했다.
같은 ID의 등록/Query가 같은 source label인 것은 의도된 대응이며, 전체 촬영 출처의 독립성 입증과 구분한다.

C180/C224/C343/C374/C414/C415/C425/C427/C429/C462/C507/C510은2장 등록 후 남는 Known Query가 없다.
이12 ID는 Gallery distractor로 유지하고 Known 지표의 분모에서 빠지는 사유를 기록했다. 임의 보충은 없다.
원래 Known166 context-only 수치와 Known102 차이를 Gallery 개선 효과로 쓰지 않는다.

## 주 비교 결과

Top-1/mAP는 Known102장만 집계한다. mAP는 ID당 prototype 하나에서 정답 순위 역수의 평균이다.

| 등록 | Top-1 | mAP |
| --- | ---: | ---: |
| 1장 | 79/102 = 77.45% | 0.859252 |
| 2장 평균 | 92/102 = 90.20% | 0.948529 |

| Validation FPIR 목표 | 등록 | 고정 threshold | F1 | 실제 Test FPIR | Test FNIR | 목표 충족 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 5% | 1장 | 0.7094194513137506 | 0.602564 | 2/59 = 3.39% | 55/102 = 53.92% | 예 |
| 5% | 2장 | 0.7254211227258719 | 0.750000 | 2/59 = 3.39% | 39/102 = 38.24% | 예 |
| 10% | 1장 | 0.6890006260622897 | 0.634146 | 3/59 = 5.08% | 50/102 = 49.02% | 예 |
| 10% | 2장 | 0.7070059653125683 | 0.800000 | 2/59 = 3.39% | 32/102 = 31.37% | 예 |

2장 등록의 Top-1 차이는+12.75%p, mAP 차이는+0.089278이다.
FNIR 차이는5%/10% 목표 운영점에서 각각 **−15.69%p/−17.65%p**다.
실제 Test FPIR을 맞추기 위해 threshold를 바꾸지 않았으므로, 이는 사전 고정한 Validation 운영점의 비교다.

![고정 운영점 Test 비교](../experiments/phase10-v2-test-2026-11-18/summary-v1/fixed-threshold-comparison.svg)

F1은 identity F1이다. 잘못 수락한 Known은 FP와 FN 양쪽에 포함한다.
FPIR 분모는 Unknown59, FNIR 분모는 Known102이며 거절과 오인식을 함께 센다.

| 목표 | 등록 | Known 정답 수락 | Known 오인식 수락 | Known 거절 | Unknown 수락 |
| --- | --- | ---: | ---: | ---: | ---: |
| 5% | 1장 | 47 | 5 | 50 | 2 |
| 5% | 2장 | 63 | 1 | 38 | 2 |
| 10% | 1장 | 52 | 7 | 43 | 3 |
| 10% | 2장 | 70 | 1 | 31 | 2 |

[전체 운영점](../experiments/phase10-v2-test-2026-11-18/results-v1/metrics.csv) ·
[주 비교 CSV](../experiments/phase10-v2-test-2026-11-18/summary-v1/primary-comparison.csv) ·
[모든 예측](../experiments/phase10-v2-test-2026-11-18/results-v1/predictions.csv)

## 오탐·미탐의 paired 변화

| 목표 | Known 새 정답 수락 / 기존 정답 손실 | Known 순증 | Unknown 기존 오수락 해소 / 새 오수락 | Unknown 순감 |
| --- | --- | ---: | --- | ---: |
| 5% | 20 / 4건 | +16건 | 0 / 0건 | 0건 |
| 10% | 24 / 6건 | +18건 | 1 / 0건 | 1건 |

2장이 모든 Query를 개선한 것은 아니다. 일부 Known 정답 수락4/6건을 잃었지만 더 많은20/24건을 구제했다.
Unknown26/59장의 Top-1 Gallery ID도 달라졌다.

- 남는 Unknown 오수락은 C262와 C489에서 각1건이다.1장/2장 모두5%와10% 운영점에서 수락했다.
  C262의 예측은1장 C348(score0.73688)에서2장 C343(0.77466)으로 바뀌었다.
  C489는 두 방식 모두 C509로 예측했다(0.70948→0.75908).
- C210은1장10% 운영점에서 C239로 오수락(score0.69277)됐으나2장에서는 거절됐다.
  10% 목표에서 관찰한 FPIR 개선은 이 **한 건**이다.
- 2장 Known 오인식은 C390→C425 한 건(score0.76439)이며 두 threshold에서 같다.
  C425는 잔여 Known Query가 없는 ID지만 Gallery에 유지된 정상 검색 후보다.
- 2장 Known 거절은38/31건이다. C503은 그중5/4건이어서 해당 ID의 등록/Query 차이를 추가 검토할 대상으로 기록했다.
  결과를 보고 해당 ID·사진을 제거하거나 등록 사진을 바꾸지 않았다.

이번 Unknown은59장·17 Proxy ID·17개 알려진 source group이다. 같은 ID/출처 안의 사진은 독립 시행으로 세지 않는다.
오수락 한 건이 약1.69%p이므로,10% 운영점의 한 건 감소를 통계적으로 확정된 일반화나 미래 FPIR 보장으로 확대하지 않는다.

[Paired 변화](../experiments/phase10-v2-test-2026-11-18/results-v1/paired_comparisons.json) ·
[오류 목록](../experiments/phase10-v2-test-2026-11-18/results-v1/errors.csv) ·
[Unknown ID별 결과](../experiments/phase10-v2-test-2026-11-18/summary-v1/unknown-by-id.csv)

수치와 별도로 source ID/path 순서의9개 사례를 고정해 고유 사진28장을 표시용으로 검토했다.
모델을 다시 실행하지 않았고, contact sheet PNG3장은 로컬에만 보존했다.
C195·C289는 추가 등록에 Query와 가까운 정면/세운 시점이 있었다.
C217은 Query와 추가 등록의 측면 구도·배경이 매우 비슷해, 다른 view group이라도 독립 촬영 세션을 뜻하지 않음을 보여준다.
C245·C251은 Top-1 정답을 유지했지만 고정 threshold에서 거절됐고, C251의2장 score는10% threshold보다
약0.000163 낮았다. threshold를 이 사례에 맞춰 낮추지 않았다.
어두운 외형/리브·시점 유사성은 혼동 원인 후보로만 기록했다. 시각 검토로 실물 관계를 정정하거나 원인성을 입증하지 않았다.

[사례 선택 목록](../experiments/phase10-v2-test-2026-11-18/case-review-v1/selected-case-list.json) ·
[시각 검토와 한계](../experiments/phase10-v2-test-2026-11-18/case-review-v1/visual-observations.json)

## 검증·보존·현재 Test 상태

추론 전 자동 테스트 **251개 통과**. overlay/누출·고정 threshold·동시 claim·부분 실행·hash chain·
NPZ 변조/coverage·모델 복원·공통 metric/loader를 검사했다.
동시 이벤트 생성 오류는 Test 추론 전에 최소 재현/대조와 회귀 검증 후 수정했으며, 구 준비 JSON은 보존했다.
실제 추론에는 최종 sealed-v2 코드만 사용했다.

추론 후 별도 검증자가 저장된37개 shard와 합친289×128 NPZ의 완전 일치, 두 guard·완료 표식,
모델/Lock/코드13개/결과 파일 SHA, 전체 Test membership을 확인했다.
별도 cosine 정렬·reciprocal rank·TP/FP/FN/TN과 수락 mask로 모든 지표·paired 차이를 검산했다.
그 검증에는 새 모델 추론·Test threshold fitting·원본 이미지 읽기가 없었다.

[사전 자동 테스트](../experiments/phase10-v2-test-2026-11-18/pretest-final-tests.xml) ·
[별도 결과 검산](../experiments/phase10-v2-test-2026-11-18/independent-result-verification.json) ·
[결과 SHA](../experiments/phase10-v2-test-2026-11-18/results-v1/result-integrity.json)

원래 Phase5 Test·v2 Lock·기존 모델·Phase7~9 결과는 보존한다. 실물5개 예약 중 식별된 자료를 의도적으로
사용하지 않았고,3개 미매핑까지 기계적 제외가 입증됐다는 주장은 하지 않는다.
원래 Lock/config의 `new_test_inference_executed=false`/`test_inference=false`는 당시 상태로 유지한다.
**현재 v2 Test는 사용 완료**이며 새 guard·완료 marker가 우선한다. 옛 false 필드를 보고 재추론하지 않는다.

저장 벡터는 `carrier-runs/phase10-v2-test-2026-11-18/test-once-v1`에 있다.
후속 검증은 저장 벡터와 고정 결과만 읽는다. 모델·threshold·Gallery를 결과에 맞춰 바꾸거나 같은 Test를 다시 평가하지 않는다.

학습/평가의 봉인 코드13개가 그대로이며, 기존 파일2,118개 SHA와 AGENTS.md/projects.md/.gitignore의 원래 본문 보존을
확인했다. Test 원본289장은 추론 뒤 raw SHA도 다시 일치했다.
[보존 검증](../experiments/phase10-v2-test-2026-11-18/preservation-verification.json)을 따른다.

사례 검토 코드까지 포함한 최종 자동 테스트는 **262개 통과**했다.
[최종 XML](../experiments/phase10-v2-test-2026-11-18/final-tests.xml)을 따른다.
저장 벡터·봉인 조건·guard·결과·코드의 로컬 묶음은
`checkpoints/mycarrier-phase10-v2-test-20261118-results-v1.zip`이다.
1,301,305bytes, SHA `2f85c350284ac2f2205cdaa57789ff80c0e6c2e50f476f18221e0bfbaf3697d2`,
CRC와 내부94파일 SHA가 일치했다(총96 ZIP entries).
원본 사진·모델 가중치는 포함하지 않았고, 같은 Mac의 로컬 보존이며 새 외부 백업 완료는 아니다.
모델은 기존 Phase7/8 보존·외부 백업을 그대로 사용한다.

[로컬 보존 영수증](../experiments/phase10-v2-test-2026-11-18/local-result-preservation.json) ·
[새 임시 경로의 저장 결과 복원 검증](../experiments/phase10-v2-test-2026-11-18/archive-readback-saved-only-verification.json)

## 다음 서비스 개발 단계

1. **2장 등록을 로컬 서비스 prototype의 기준으로 구현한다.** 등록 순서·서로 다른 시점·전체 대상 확인을 받고,
   정규화 평균 prototype과 모델/전처리/Gallery 버전·SHA를 함께 저장한다. 등록 사진 한 장의 품질 부족을 자동 보완했다고 가정하지 않는다.
2. **검색과 미등록 거절을 함께 제공한다.** 고정 모델의 Top-1과 score-only 판정을 사용하고, 거절·불확실 상태를
   사용자에게 표현한다. cosine score를 정답 확률로 표시하지 않는다. 모델/등록 구성이 바뀌면 기존 threshold 유효성을 자동 가정하지 않는다.
3. **실제 사용 데이터의 검증을 분리한다.** 실물3개 ID 매핑과 별도 촬영된 등록/Query·다양한 Unknown을 확보하고,
   새 Calibration과 봉인 평가를 설계한다. 현재 두 Test를 재튜닝 자료로 사용하지 않는다.
4. **배포 품질을 측정한다.** batch1 지연시간·동시 요청·등록/삭제·오류/재시도·모델/벡터 백업 복원과 사진 개인정보 검수를 확인한다.
   이번12초 bulk 측정이나 Proxy 성능만으로 공항/실서비스 출시 준비가 끝났다고 하지 않는다.

2장 등록의 검색/FNIR 이득은 이번 고정 Test에서 관찰됐다. 미등록 오탐 개선은5% 운영점에는 없고,
10%에는 한 건 감소했다. 실서비스의 낮은 오탐률 보장과31.37%의 Known FNIR 해소는 아직 남아 있다.

두 운영점은 사전 고정값으로 평가·보고했으며, 이 Test에서 결과가 더 좋았다는 이유로10% 운영점을 사후 채택하지 않았다.
새 서비스의 운영 요구와 별도 Calibration 없이 threshold를 배포 추천값으로 바꾸지 않는다.

GitHub 결과 payload `85de074f08b2dd7cce2e269ef1cb62a44b997883`의 원격 SHA 일치를 확인했다. 사전 봉인 commit 뒤1회 추론이 완료됐고 main은 불변이다. [반영 검증 영수증](../experiments/phase10-v2-test-2026-11-18/git-push-verification.json)을 따른다.
