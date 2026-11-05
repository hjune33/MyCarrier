# Phase 4 — DINOv2 Head-only 실제 학습 결과

2026-11-05. **기존 동결 DINOv2 CLS에 Projection Head를 학습해 Validation 성능이 개선됐다.** 선택 모델은 **Linear + SupCon, seed 42, epoch 55**다. Backbone·원본·고정 분할·중앙 crop을 유지했으며, Test 추론·평가는 실행하지 않았다.

## Baseline 대비 결과

같은 Validation Gallery 19개 ID와 Query 100장(known 76장, unknown 24장)을 같은 공통 평가 함수로 비교했다. Top-1과 mAP의 분모는 known Query 76장이다. 식별 지표는 잘못된 known ID 수락을 FP와 FN에 모두 포함한다.

| 지표 | Phase 3 Baseline | 선택 Head | 변화 |
| --- | ---: | ---: | ---: |
| Known Top-1 | 38.16% | 78.95% | +40.79pp |
| Known mAP | 0.5524 | 0.8586 | +0.3062 |
| 식별 Precision | 40.98% | 83.08% | +42.09pp |
| 식별 Recall | 32.89% | 71.05% | +38.16pp |
| 식별 F1 | 0.3650 | 0.7660 | +0.4010 |
| FPIR | 50.00% | 20.83% | -29.17pp |
| FNIR | 67.11% | 28.95% | -38.16pp |

Baseline threshold는 `0.656487264606105`, 선택 Head threshold는 `0.3986330161015996`다. 각각 해당 모델의 Validation 식별 F1 최대 → FPIR 최소 → 높은 threshold 순으로 결정했다. 모델 간 score 분포가 달라 threshold 숫자의 대소 자체를 성능으로 해석하지 않는다.

개별 Query를 같은 경로·역할로 짝지어 다시 계산한 결과도 저장 지표와 오차 0으로 일치했다.

- known Top-1 오류는 **47건에서 16건**으로 줄었다. 이전 오답 34건이 정답으로 바뀌었고, 이전 정답 3건이 오답으로 바뀌었다. 기존 정답 26건과 오답 13건은 그대로였다.
- threshold까지 포함한 known 정답 수락은 **25건에서 54건**으로 늘었다. 정답 수락을 새로 얻은 Query는 29건이고 잃은 Query는 0건이다.
- unknown 오수락은 **12/24에서 5/24**로 줄었다. 기존 오수락 8건이 해소됐지만 새로운 오수락 1건이 생겼고, 4건은 계속 오수락했다.

[짝지은 비교 근거](../experiments/phase4-head-2026-11-05/comparison-analysis-v2/comparison_summary.json) · [개별 변경 CSV](../experiments/phase4-head-2026-11-05/comparison-analysis-v2/paired_query_changes.csv) · [전체 실제 실험 요약](../experiments/phase4-head-2026-11-05/summary.json)

## 여러 Seed와 Head·손실 비교

Linear `768→128`과 MLP `768→256→ReLU→128`을 SupCon 및 batch-hard Triplet과 조합했다. 모든 조합에서 seed 42/43/44를 사용해 총 **12개 실제 학습**을 실행했다. Head 입력은 기존 L2 정규화 CLS 768차원이며 출력도 L2 정규화했다.

아래는 각 seed에서 선택한 trained checkpoint 지표의 **3-seed 평균 ± 표본 표준편차**다. 신뢰구간이 아니며 세 seed를 독립 데이터셋 세 개처럼 취급하지 않는다. Baseline은 단일 동결 모델로 Top-1 38.16%, mAP 0.5524, F1 0.3650, FPIR 50.00%, FNIR 67.11%다.

| Head / 손실 | Top-1 | mAP | 식별 F1 | FPIR | FNIR |
| --- | ---: | ---: | ---: | ---: | ---: |
| LINEAR / supcon | 75.00 ± 4.74% | 0.8393 ± 0.0184 | 0.7378 ± 0.0621 | 22.22 ± 6.36% | 33.77 ± 11.94% |
| LINEAR / triplet | 75.00 ± 1.32% | 0.8365 ± 0.0085 | 0.6959 ± 0.0174 | 45.83 ± 11.02% | 31.14 ± 4.02% |
| MLP / supcon | 70.18 ± 2.74% | 0.8009 ± 0.0218 | 0.6462 ± 0.0086 | 19.44 ± 23.69% | 45.61 ± 5.48% |
| MLP / triplet | 71.93 ± 2.74% | 0.7997 ± 0.0125 | 0.6723 ± 0.0333 | 30.56 ± 19.69% | 35.09 ± 8.46% |

학습 전에 고정한 선택 규칙은 다음과 같다.

1. 각 학습의 checkpoint는 Validation mAP 최대를 우선하고, 동률이면 Top-1 → 식별 F1 → 낮은 FPIR → 이른 epoch 순으로 선택한다. epoch 0의 random Head는 대조군으로만 기록하고 학습 checkpoint 후보에서 제외한다.
2. 모델군은 세 seed의 best-checkpoint mAP 평균으로 고른다. 동률이면 평균 Top-1 → 평균 F1 → 낮은 평균 FPIR → 모델군 이름 순이다.
3. 선택 모델군 안에서 같은 Validation 기준으로 대표 seed를 고른다. 결과는 Linear + SupCon / seed 42 / epoch 55다. epoch 55 이후에도 사전에 정한 100 epoch 학습을 완료했고 최종 배포 후보에는 best checkpoint를 복원했다.

Linear + SupCon과 Linear + Triplet의 평균 mAP 차이는 **0.00275**로 두 모델군의 seed 표준편차보다 작다. 이번 비교에서 정해진 규칙에 따라 SupCon을 선택했지만, SupCon의 일반적 우월성이나 다른 데이터에서의 우월성을 입증한 것은 아니다. 두 Linear 모델군의 평균 Top-1은 모두 75%다.

선택 학습의 epoch 0 random Linear Head는 mAP **0.5425**, 학습된 epoch 55는 **0.8586**이다. Baseline mAP 0.5524도 함께 남겨 차원 축소만 한 대조군과 실제 학습을 구분했다.

[12개 개별 학습](../experiments/phase4-head-2026-11-05/study-v1/trials.csv) · [모델군 통계](../experiments/phase4-head-2026-11-05/study-v1/families.csv) · [평균과 seed 분산 도표](../experiments/phase4-head-2026-11-05/comparison-analysis-v2/head_family_comparison.svg)

## Baseline 오류와 중앙 Crop 결정

[오류 분석 보고서](phase4_error_analysis_2026-11-05.md)에서 Validation 119장의 raw/pixel SHA를 확인하고, known 오류 47건·unknown 오수락 12건·정답 대조 6건·Gallery 19장을 실제 이미지와 crop으로 점검했다. 손잡이·바퀴 근접뷰를 한 장 Gallery로 대표하는 시점 불일치, 다른 Proxy ID의 비슷한 리브·손잡이 구조, 공유 촬영 배경과 부분뷰가 주요 관찰이었다. 물리적 ID나 라벨을 변경하지 않았다.

중앙 crop이 손잡이 끝과 바퀴를 자르는 사례는 있었지만 known 정답과 오답의 원본 면적 보존 중앙값은 모두 **57.48%**였다. 면적 비율은 물체 정보 보존량이나 오류의 인과적 기여도가 아니다. 대체 전처리가 더 낫다는 측정 근거가 없어 **기존 짧은 변 256 bicubic resize → 중앙 224 crop → ImageNet 정규화와 MPO RGB frame 0**을 유지했다. 다른 전처리 효과를 Head 효과에 섞지 않았다.

따라서 기존 CLS 캐시 497장(Train 378 + Validation 119)을 그대로 재사용했다. 같은 공통 평가 함수로 Phase 3의 Top-1·mAP·P/R/F1·FPIR/FNIR·threshold를 재계산했을 때 모든 차이는 **0**이었다. 앞으로 전처리를 바꾼다면 별도 버전에서 Baseline과 CLS 캐시부터 다시 측정해야 한다.

## 학습 계약과 실제 실행

- 기존 Train **73 ID / 378장**만 loss와 optimizer에 넣었다. Validation은 checkpoint·모델·threshold 선택에만 사용했고 Test 특징은 만들지 않았다.
- AdamW, learning rate `0.001`, weight decay `0.0001`, 100 epoch, epoch당 12개 P×K batch(`P=16`, `K=2`)를 사용했다. SupCon temperature는 `0.07`, Triplet cosine-distance margin은 `0.2`다. 모든 모델군에 같은 optimizer·일정·차원·seed를 적용했다.
- 각 trial에서 optimizer update **1,200회**, 총 **14,400회**를 실제 실행했다. 모든 trial에서 Head의 유한한 nonzero gradient와 초기 대비 선택 가중치 변경을 확인했다. Triplet은 일부 batch에서 margin을 만족해 gradient가 0인 단계도 있으므로 14,400회를 모두 nonzero gradient라고 기록하지 않는다.
- `train_id_order.json`으로 관계 배열을 정렬했다. SupCon은 불확실 관계를 Positive와 분모 모두에서 제외하고, Triplet은 mining 전에 동일 target·불확실 관계를 제외한다. 동일 제품의 확인된 다른 실물은 유효 Negative로 유지한다. 유효 anchor가 없는 batch는 backward·optimizer·scheduler를 건너뛰도록 검증했다. 실제 이번 study의 무효 batch는 없었다.
- 실제 학습에는 Backbone 객체를 받지 않고, hash로 인증된 detached CLS만 사용했다. 별도 실제 pretrained Backbone probe에서도 **86,580,480개 parameter의 requires_grad/gradient 부재**, optimizer와 Backbone parameter 겹침 0, 상태 SHA 불변을 확인했다. SupCon·Triplet 각각에서 실제 Head gradient와 갱신도 확인했다.
- CPU 4 threads를 사용했고 study의 측정 wall time은 **57.82초**다. AI 이미지·일반 이미지 증강·Backbone 학습·유료 GPU 생성은 하지 않았다.

[학습 설정](../experiments/phase4-head-2026-11-05/study-v1/study_config.json) · [실제 gradient/freeze probe](../experiments/phase4-head-2026-11-05/backbone-gradient-probe.json)

## 저장한 모델과 검증

선택 모델은 안전한 tensor 형식인 `head.safetensors`로 저장했다. 선택 가중치를 디스크에서 새 Head에 다시 읽어 Validation을 재계산했으며, 저장된 projection 배열과 지표의 최대 절대 차이는 모두 **0**이었다.

- 실제 가중치: `/workspace/carrier-runs/phase4-head-2026-11-05/study-v1/selected/head.safetensors`
- 가중치 SHA-256: `18549f53ec4de43eedf42f1f8df91458eaf2b9c9d2838fdf1af4d04c939754da`
- 선택 threshold: `0.3986330161015996`
- 고정 protocol SHA-256: `84c78077213da01b7f7b23c9d715540a4c0aef4cf04368f5a2007031bf97c4d2`
- 기존 split manifest SHA-256: `358cbdb96b1ba317e827b27b5955bae1a32d3538275ba034f22d4a8a3d962529`

각 trial의 가중치·설정·epoch별 loss/Validation 이력·gradient counter·threshold·rank/similarity/error CSV와 전체 파일 SHA를 저장했다. 선택 모델의 497×128 projection 배열과 원래 index도 별도 저장했다. 가중치·배열·원본 사진은 Git 밖에 유지하고, 작은 지표·설정·해시·후보 목록은 버전 관리용 사본으로 보존한다. 저장 위치는 [모델 보관 기록](../experiments/phase4-head-2026-11-05/artifact-storage.json)을 따른다.

Python 테스트 **368개와 하위 검증 16개**가 통과했으며 JUnit의 tests 수는 384다. 별도로 Node 복원 recipe 검사도 통과했다. 별도 독립 검증은 12개 trial의 checkpoint 선택, CSV 지표 재계산, 가중치·배열·artifact SHA, 모델군 평균/표준편차와 winner, 실제 14,400 update를 확인했다. 기존 보호 대상 **934개 파일의 SHA가 전부 불변**이었다.

[독립 검증](../experiments/phase4-head-2026-11-05/independent-verification-report.json) · [Test 후보 고정 기록](../experiments/phase4-head-2026-11-05/test-candidate-lock.json)

## Train Hard Negative 후보

선택 Head의 Train 378장·73개 ID에서 기존 `negative_allowed`가 허용한 2,628개 unordered ID 쌍을 대상으로 최대 이미지 cosine이 높은 **서로 다른 ID 쌍 Top 30**을 추출했다. 중복 이미지·동일 target·불확실 관계를 제외하고 같은 쌍은 한 번만 제시한다. Baseline 점수와 prototype 점수도 함께 저장했다.

이 30쌍은 **사용자 검증 전 후보**다. 유사도나 외형이 다른 실물의 증거는 아니므로 확정 Hard Negative 라벨·관계 배열로 반영하지 않았다. Validation/Test 이미지는 이 후보 추출에 사용하지 않았다. 후보 30쌍과 5장 contact sheet를 저장했다.

[후보 CSV](../experiments/phase4-head-2026-11-05/hard-negative-top30/candidates.csv) · [후보의 범위와 출처](../experiments/phase4-head-2026-11-05/hard-negative-top30/candidates.json)

## 개선의 범위와 다음 Test 단계

**동일한 Validation 조건에서 개선은 확인됐다.** 그러나 여러 checkpoint·모델군·seed를 이 Validation으로 선택했으므로 선택된 수치를 독립 Test 성능이나 공항 실물 Re-ID 성능으로 해석하지 않는다. Unknown도 5개 ID·24장뿐이며, 남은 오수락 5건과 known FNIR 28.95%가 있다.

다음 Test 단계에 필요한 선택 가중치·전처리·분할·평가 규칙·threshold를 고정했고, 저장 가중치의 재로딩까지 검증했다. **공학적 준비는 완료했지만, 사용자 지시에 따라 Test는 계속 보류**한다. Test 전용 실행·Test 성능·현장 일반화는 미검증이다. 추후 승인되면 고정된 모델과 threshold로 한 번 평가하고 Test를 보고 다시 조정하지 않는다. Hard Negative 후보 검수는 후속 라벨 연구이며 이번 고정 후보의 검증된 라벨로 소급 적용하지 않는다.

GitHub Push와 외부 백업 상태는 조회만 했다. 조회 당시 원격에는 이전 Phase 3 로컬 복구 브랜치/커밋의 반영을 확인하지 못했고, 이번 Head 가중치·결과의 Push·업로드·readback은 수행하지 않았다. **외부 백업 검증은 미완료**다. Drive의 기존 원본 폴더 접근 성공이나 제한된 키워드 검색 결과를 새 실험 백업 완료의 근거로 사용하지 않는다. 선택 가중치·설정·threshold의 독립 보관과 readback 확인이 남아 있다.


## 최종 로컬 보존 및 원격 상태

실측·코드 스냅샷은 로컬 커밋 `b245c6f`로 보존했다. 코드·작은 결과 메타데이터와 전체 실행 산출물, 기존 CLS 캐시를 묶은 `/workspace/checkpoints/mycarrier-phase4-head-20261105.zip`은 **25,091,597 bytes**다. ZIP CRC·파일별 SHA 검사에 이어 **Head 가중치 13개와 원래 CLS 캐시 3개 파일을 ZIP에서 다시 읽어 전부 SHA 일치**를 확인했다. 전체 ZIP SHA-256은 `55aa147a5139e75f844d2a2ceeda3cf2d68acf80ab8f6c9bafb80e25f9402c72`다. 이 ZIP의 코드 스냅샷은 `b245c6f`이며 이후의 이 보존 상태 문구와 원격 조회 기록은 후속 메타데이터다.

최종 원격 조회에는 별도 `codex/head-only-finetuning-20261105` 브랜치의 `f15a653` 인수인계 문서 커밋이 존재했다. 그 커밋은 기존 코드 브랜치 위의 문서·규칙 4개 변경이며, **이 작업의 `codex/phase4-head-20261105` 브랜치와 학습 가중치의 원격 보관을 증명하지 않는다.** 이 작업은 Push·외부 업로드를 수행하지 않았다. 같은 Cloud 디스크의 ZIP readback이므로 독립 외부 백업은 여전히 미확인이다.

[로컬 ZIP 검증](../experiments/phase4-head-2026-11-05/local-checkpoint-verification.json) · [최종 원격 상태](../experiments/phase4-head-2026-11-05/remote-backup-status-final.json)


## 후속 GitHub 반영

사용자 요청 후 비공개 저장소의 `codex/phase4-head-20261105` 브랜치에 코드와 소형 결과 메타데이터를 Push하고, 최초 HEAD `f8af60199b1a23f3ed4806c17a17351220e38e11`의 원격 일치를 확인했다. 위의 미Push 기록은 실험 완료 당시의 상태다. [Push 확인 기록](../experiments/phase4-head-2026-11-05/git-push-verification.json)을 최신 상태로 따른다. 원본·가중치·CLS 캐시는 Git 밖에 있으며 모델/캐시의 독립 외부 백업은 여전히 별도 미검증이다.


## 후속 브랜치 정정

사용자가 지정한 기존 `codex/head-only-finetuning-20261105` 브랜치로 실제 작업을 통합하고 원격 반영을 확인했다. 앞서 잘못 만든 `codex/phase4-head-20261105` 브랜치는 통합 검증 후 삭제했다. 기존 인수인계 문서와 모든 작업 커밋·실험 결과를 보존했으며 모델 재학습·Test 평가·원본 변경은 없다. [브랜치 정정 확인](../experiments/phase4-head-2026-11-05/branch-retarget-verification.json)을 최신 위치 기록으로 따른다.
