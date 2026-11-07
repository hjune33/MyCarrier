# Phase 5 — 고정 Head 최종 Test 결과

2026-11-07 (Asia/Seoul). **Head의 Test 검색 성능 개선을 확인했으나, 미등록 Query의
절반을 잘못 수락했다.** 선택 모델·전처리·분할·모델별 Validation Threshold를
그대로 사용해 Baseline과 Head를 한 번 평가했다. 재학습·Threshold 재조정·Test에
의한 모델 변경은 하지 않았다. 이 결과로 현장 자동 식별 배포 준비를 완료했다고 판단하지 않는다.

## 실제 Test 성능

고정 Test는 24 ID·128장이다. Gallery 19 ID·19장, known Query 83장,
unknown Query 5 ID·26장으로 두 모델의 입력·역할·검색 후보가 동일하다.
Top-1/mAP는 known Query 83장의 평균이며, ID당 prototype 하나이므로 AP는
정답 순위의 역수다. 기존과 같은 Query 평균 mAP를 주 지표로 사용했다.

| 지표 | Baseline | 선택 Head | Head − Baseline |
| --- | ---: | ---: | ---: |
| Known Top-1 | 38.55% (32/83) | **79.52% (66/83)** | +40.96pp |
| Known mAP | 0.5512 | **0.8739** | +0.3227 |
| 식별 Precision | 40.74% | **68.49%** | +27.75pp |
| 식별 Recall | 26.51% | **60.24%** | +33.73pp |
| 식별 F1 | 0.3212 | **0.6410** | +0.3199 |
| FPIR (낮을수록 좋음) | 57.69% (15/26) | **50.00% (13/26)** | −7.69pp |
| FNIR (낮을수록 좋음) | 73.49% (61/83) | **39.76% (33/83)** | −33.73pp |

| 최종 판정 건수 | Baseline | Head |
| --- | ---: | ---: |
| Known 정답 수락 | 22 | 50 |
| Known 다른 ID 수락 | 17 | 10 |
| Known 거절 | 44 | 23 |
| Unknown 오수락 | 15 | 13 |
| Unknown 정상 거절 | 11 | 13 |

수락 조건은 `top1_cosine >= threshold`다. Baseline Threshold는
`0.656487264606105`, Head Threshold는 `0.3986330161015996`으로 고정했다.
Known 다른 ID 수락은 식별 FP와 FN에 모두 포함한다. 따라서 TP/FP/FN/TN은
Baseline `22/32/61/11`, Head `50/23/33/13`이며 이 네 수를 일반적인 단일 이진
confusion의 상호 배타적 사건으로 해석하지 않는다. FPIR은 unknown에서만 계산한다.

[Test 비교 CSV](../experiments/phase5-test-2026-11-07/test-v1/comparison.csv) ·
[Baseline 상세](../experiments/phase5-test-2026-11-07/test-v1/baseline/metrics.json) ·
[Head 상세](../experiments/phase5-test-2026-11-07/test-v1/head/metrics.json)

## Validation에서 Test로의 변화

| 지표 | Baseline Val → Test | Head Val → Test | Head 변화 |
| --- | ---: | ---: | ---: |
| Known Top-1 | 38.16% → 38.55% | 78.95% → 79.52% | +0.57pp |
| Known mAP | 0.5524 → 0.5512 | 0.8586 → 0.8739 | +0.0153 |
| 식별 Precision | 40.98% → 40.74% | 83.08% → 68.49% | −14.58pp |
| 식별 Recall | 32.89% → 26.51% | 71.05% → 60.24% | −10.81pp |
| 식별 F1 | 0.3650 → 0.3212 | 0.7660 → 0.6410 | −0.1249 |
| FPIR | 50.00% → 57.69% | 20.83% → 50.00% | +29.17pp |
| FNIR | 67.11% → 73.49% | 28.95% → 39.76% | +10.81pp |

![Validation과 Test 비교](../experiments/phase5-test-2026-11-07/validation-test-comparison.svg)

Known 검색 순위 개선은 Test에서도 관측됐다. 반면 Validation에서 선택한 operating
point의 unknown 거절 성능은 유지되지 않았다. Head의 Test Top-1 정답 66건 중
16건은 고정 Threshold보다 점수가 낮아 거절됐고, 다른 ID 수락 10건도 남았다.
이는 이번 Test의 관찰이며 특정 loss·중앙 crop·Validation 선택 편향이 원인이라고
단정할 실험은 수행하지 않았다. Test에 맞춰 Threshold를 바꾸지 않았다.

Validation과 Test의 unknown은 각각 5 ID·24장, 5 ID·26장에 불과하며 같은 ID의
사진들은 독립 표본으로 보기 어렵다. Test FPIR의 Baseline 대비 감소는 **2장**이다.
이 차이만으로 안정적인 저오탐 성능이나 통계적 우월성을 주장하지 않는다.
Train에 없던 ID에 대한 이번 Proxy 분할의 성능이며, 물리적 동일성이 검증된 공항
현장·독립 촬영 세션·같은 제품의 다른 실물에 대한 일반화 증거는 아니다.
복구 버전의 메타데이터는 `reconstructed_recovery_version`으로 유지했다.
복원된 원본·고정 분할 검증을 과거 protocol 파일의 완전한 바이트 복원으로 확대하지 않는다.

[Validation/Test 원수치 CSV](../experiments/phase5-test-2026-11-07/validation-test-comparison.csv)

## 오탐·미탐과 이미지 증거

두 모델의 Query 109장을 경로로 짝지었다. Known Top-1은 기존 오답 37건이
정답으로 개선됐고 기존 정답 3건이 오답으로 바뀌었다. 정답 29건·오답 14건은
유지됐다. Threshold까지 포함한 known 정답 수락은 30건을 얻고 2건을 잃었다.
Unknown은 기존 오수락 9건을 해소했지만 새 오수락 7건이 생겼고, 6건은 두 모델이
모두 오수락했다. Head의 높은 Top-1만으로 오수락 해소를 대신할 수 없다.

어느 모델에서든 최종 오류가 발생한 **85개 Query 전부**를 17장 시트로 저장했다.
각 사례에는 원본 Query와 실제 중앙 crop, 정답 Gallery, 각 모델의 Top-1 Gallery,
점수·고정 Threshold·판정·정답 순위가 있다. Gallery 19장도 원본/crop 시트 2장에
모두 보존했다. 모든 Test 이미지 128장의 raw/pixel SHA를 다시 확인했다.
원본·시각화 이미지는 Git 밖에 유지한다.

- [이미지를 확인한 상세 오류 분석](phase5_test_error_analysis_2026-11-07.md)
- [전체 Query 짝지은 CSV](../experiments/phase5-test-2026-11-07/error-analysis-v1/paired_query_changes.csv)
- [오류 유형·crop 통계](../experiments/phase5-test-2026-11-07/error-analysis-v1/summary.json)
- 로컬 이미지 탐색: `/workspace/carrier-runs/phase5-test-2026-11-07/error-analysis-v1/index.html`

## 외부 백업과 무결성

Test 전에 선택 Head 가중치·설정·Threshold, 원본 잠금 JSON, Baseline Threshold의
5개 파일을 [사용자 소유 비공유 Drive 폴더](https://drive.google.com/drive/folders/1Nr37j6GIALmETyWUMVFxFZ0P5xvO_vU6)에
백업했다. [실제 백업 ZIP](https://drive.google.com/file/d/1aQeWvWlZ6l-mjNqlJNV6aJPt1w9g6Poz/view)은
371,944 bytes이며, Drive에서 raw fetch 후 별도 다운로드해 ZIP SHA·CRC와 내부
5개 파일 SHA를 전부 대조했다. provider checksum은 connector 응답에 없어
provider가 반환한 SHA라고 표시하지 않았다.

| 고정 입력 | SHA-256 |
| --- | --- |
| 외부 ZIP 및 다운로드 readback | `1bf2cb39027d59196e83f7861226b62bab8d21722db727deccc1adfe049281fd` |
| 선택 Head | `18549f53ec4de43eedf42f1f8df91458eaf2b9c9d2838fdf1af4d04c939754da` |
| Head config | `9d7255e6db1b26097a6230f18e68d2a77e608f851c4c9b3e1af7e7d598a6707c` |
| Head Threshold 파일 | `f0461fcb3baf10e533e834d71912f24cc4cfdcf36879ba0034b95e57688cb7d1` |
| Test 후보 lock | `46eb5178852170e1dbab613fd488ceb7f68ebff676469fb3c5eee23f13b5baeb` |
| Baseline Threshold 파일 | `241e38c38cb5c23e99673937746301b3f7bd31308ad4de369e952cb6587e84f1` |
| 고정 split manifest | `358cbdb96b1ba317e827b27b5955bae1a32d3538275ba034f22d4a8a3d962529` |
| 현재 protocol | `84c78077213da01b7f7b23c9d715540a4c0aef4cf04368f5a2007031bf97c4d2` |
| DINOv2 weight | `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` |

최초 복구 트리 전체를 포함한 업로드는 자동 검토에서 범위·소유권 사유로 거절됐다.
해당 요청으로 외부 파일은 생성되지 않았고, 사용자 소유권/비공유를 확인한 뒤
명시된 5개 후보 파일만 포함해 성공했다. 선택 후보의 백업 성공은 원본·Backbone·
모든 CLS·Test 이미지 증거의 전체 외부 백업 성공을 의미하지 않는다.

전처리는 EXIF/RGB/투명 흰 배경·검수된 MPO frame0 규칙,
짧은 변256 bicubic(`round`) → 중앙224 crop → ImageNet 정규화를 유지했다.
DINOv2 revision은 `f9e44c814b77203eaa57a6bdbbd535f21ede1415`이며 기존 로컬 가중치를
재사용했다. 공유 코드 6개·기존 CLS3파일·전처리·라이브러리 버전을 검증한 뒤
CPU float32/4 threads/배치8에서 실행했다. 실제 실행은 **51.18초**, Test CLS
128개 추출 **1회**이고 두 모델이 같은 CLS를 사용했다.

Backbone과 Head는 모두 동결·gradient0·상태 SHA 전후 동일했다. Test 실행 중에는
optimizer·학습·augmentation·Threshold sweep·유료 GPU 자원을 사용하지 않았다.
새 실행은 원본과 기존 실험 밖의 `test-v1`에 저장했고 독점적 ledger와 완료 marker를 남겼다.
원본과 과거 기록 1,666개 파일의 SHA 전후 비교와 저장 CSV의 독립 검산 결과는
아래 증거를 따른다. Test 이미지 추론은 검산 과정에서 다시 실행하지 않는다.

[외부 readback 검증](../experiments/phase5-test-2026-11-07/external-backup-verification.json) ·
[실행 무결성](../experiments/phase5-test-2026-11-07/test-v1/integrity.json) ·
[독립 검산](../experiments/phase5-test-2026-11-07/independent-verification-report.json) ·
[보존 비교](../experiments/phase5-test-2026-11-07/preservation-after.json)

실행 전 Python 테스트 **346개**(새 고정 Test 계약 테스트23개 포함)가 통과했다.
이 합성 테스트와 실제 Test 성능을 구분한다. 기존 Phase 4 결과 파일은 수정하지
않고 새 Phase 5 기록을 추가했다. Git에는 코드·설정·CSV·검증·보고서만 보존하며,
가중치·캐시 배열·원본/분석 사진은 넣지 않았다. 저장 위치와 전체 파일 SHA 범위는
[artifact-storage.json](../experiments/phase5-test-2026-11-07/artifact-storage.json)에 있다.
GitHub Push는 후속 `git-push-verification.json`의 실제 원격 SHA 확인을 근거로 기록한다.

## 다음 개선 우선순위

1. **Unknown 거절의 일반화.** 별도 수집한 다양한 미등록 ID·같은 제품의 다른 실물·
   독립 촬영 세션으로 개발/Validation 자료를 확보하고, 사용 목적에 맞는 FPIR 목표와
   거절 정책을 사전에 정한다. 현재 Test로 Threshold를 맞추거나 Head를 다시 고르지 않는다.
2. **등록/Query 시점 불일치와 부분뷰.** 손잡이·바퀴·내부 사진과 단일 Gallery의
   대응을 별도 개발 자료에서 검증한다. 다중 등록 이미지나 crop 변경을 연구하면
   새 버전의 Baseline부터 같은 조건으로 측정한다. 현재 분할·전처리는 보존한다.
3. **라벨과 Negative 근거.** Train Hard Negative Top30은 사용자 검증 전 후보다.
   물리적 실물·중복·제품/출처 관계를 확인하고, 확정된 Train 자료만 후속 학습 버전에
   반영한다. Test 오류를 임의의 새 라벨이나 학습 Negative로 바꾸지 않는다.
4. **새로운 독립 평가 자료.** 이번 Test는 소비된 최종 benchmark로 고정 보존한다.
   후속 개선을 모델 선택한 뒤에는 새 미사용 Test로 일반화를 평가해야 한다.

현재 결론은 **연구 Proxy 검색 개선 확인 / 저오탐 자동 운영은 추가 검증 필요**다.
이번 고정 Test는 완료됐으며, 이후 이 결과를 보고 후보·Threshold를 바꾸는 추가
실험은 수행하지 않았다.

GitHub 반영 확인: 실험 commit `6664fbb057fe5974bd371ce7e310c2575f2addc2`를
`codex/head-only-finetuning-20261105`에 Push하고 git ls-remote와 GitHub connector의
SHA 일치를 확인했다. [Push 검증 기록](../experiments/phase5-test-2026-11-07/git-push-verification.json).
