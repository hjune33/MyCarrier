# Phase 8 — Last2 반복 검증과 오탐 개선 실험

2026-11-18 (Asia/Seoul). **Head-only·LoRA·Last2의 seed42/43/44 총9개 모델을 같은 v2 Validation에서 비교했다.**
새 학습6개와 새 인스턴스 복원을 마쳤다. Last2의 검색 성능 우위는 세 seed에서 관찰됐지만,
margin 규칙의 안정적인 오탐 개선은 확인하지 못했다. 2장 Gallery는 동일 축소 코호트에서
세 seed 모두 FNIR을 낮췄으나 독립 평가·목표 FPIR 보장을 뜻하지 않는다.

사전 규칙의 개발 대표 후보는 **기존 Last2 seed42·epoch3**다.
`production_recommended=false`, 독립 Test 검증 미완료로 잠갔다. 기존 모델을 교체하지 않았다.

## 입력·실행·보호

- 고정 v2 Lock: `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`.
- Train254 ID·1,254장, Validation81 ID·282장. 메인 Gallery64, Known Query158, Unknown Query60을 유지했다.
- Phase 7 산출물477개 SHA와 기존 모델 ZIP을 확인했고, 학습 전후 Train/Validation1,536장 raw/pixel·Lock 근거를 검증했다.
- Phase 5 Test·v2 Test는 학습·선택·모델 추론에 사용하지 않았다. Phase 8에서 v2 Test 이미지 읽기는0이다.
- 실물5개 예약을 유지했다. C09/C10 외3개는 source ID 미매핑으로, 임의 ID 연결이나 전체5개의 기계적 제외 입증은 하지 않았다.
- 기존 runner/core·원본·Lock·Phase 7 결과/가중치를 변경하지 않았다. 별도 Phase 8 경로만 사용했다.

Mac Studio M1 Max·32GiB에서 이미지 학습은 로컬 MPS, 작은 cached Head는 기존 CPU 조건으로 실행했다.
PyTorch2.8.0, transformers4.57.1, numpy2.3.5, Pillow12.3.0/pillow-heif1.8.1의 같은 환경이다.
유료 GPU는 사용하지 않았다. 네 이미지 반복 실행 모두 메모리 한도 중단·관측 swap 증가0이었다.
Last2 관측 MPS driver 최대 약1.45GiB, LoRA 약2.45GiB다(연속 peak 측정이 아닌 주기 표본).

[시작 검증](../experiments/phase8-local-2026-11-18/input-verification.json) ·
[학습 후 보존](../experiments/phase8-local-2026-11-18/post-training-preservation.json) ·
[실행 환경](../experiments/phase8-local-2026-11-18/analysis-environment.json) ·
[의존성](../dinov2-carrier-baseline/requirements-phase8.txt)

## 반복 방법과 선택 기준

각 seed의 Head를100 epoch(lr1e-3) 학습하고 해당 seed의 선택 Head에서 LoRA와 Last2를 시작했다.
LoRA는 Q/K/V rank4·alpha4, 5 epoch(lr1e-4), Last2는 마지막2블록+최종 norm+Head,
5 epoch(lr1e-5)다. P4K2·masked SupCon·고정256/224 전처리·증강 없음·매 epoch Train 전수 사용을 유지했다.
이는 **Head 초기값 변동을 포함한 전체2단계 과정의 seed 편차**이며, Head를 고정한 Last2-only 실험은 아니다.
모델별 예산이 다르므로 계산량을 통제한 아키텍처 우열 실험도 아니다.

Epoch 선택은 기존 **Validation mAP → Top-1 → identity F1 → 낮은 FPIR → 이른 epoch**다.
표 아래 F1/FPIR/FNIR은 그 선택 모델에서 Validation F1을 최대화한 score threshold의 값이다.
F1 목적과 mAP 목적은 다르므로 최대 F1 epoch를 사후에 대신 선택하지 않았다.

오탐 운영점은 score-only 또는 `s1≥t AND (s1−s2)≥d`의 정확한 후보 acceptance 상태를 탐색한다.
`s2`는 다른 Gallery ID의 두 번째 유사도이며, 같은 ID의 두 번째 사진이 아니다.
FPIR5/10% 제한은 Unknown60개 중 최대3/6개 수락으로 적용하고, 최소 FNIR → 높은 F1 →
낮은 실제 FPIR → 높은 score/margin threshold로 동률을 해소한다.

Family는 세 seed의 mean FNIR@5%(score+margin)를 최소화하고, 동률이면 mean FNIR@10%,
높은 mean mAP·Top-1·이름 순서로 고른다. 대표 seed는 해당 family의 FNIR@5% **median**이며 동률은 낮은 seed다.
이 사전 규칙은 개발 후보 선정용으로, margin의 실사용 채택을 뜻하지 않는다.

[사전 등록](../experiments/phase8-local-2026-11-18/pre-registered-protocol.json),
SHA `d6e6d6fd6d7aa704573d15c9b20c4a74c1c34ccfe9c3bc52d065be3f25efc676`.
[실제 명령](../experiments/phase8-local-2026-11-18/execution-events.jsonl)

## 모델·seed별 성능

평균 ± **seed 표본 SD(n−1, n=3)**. 신뢰구간이나 통계적 유의성의 증거는 아니다.
mAP는0~1, 나머지는%다. 같은 모델이라도 threshold를 다르게 고르면 FPIR/FNIR이 바뀐다.

| 모델 | Top-1 | mAP | identity F1 | FPIR | FNIR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head-only | 79.11 ± 1.90% | 0.8599 ± 0.0103 | 71.25 ± 1.00% | 33.89 ± 6.74% | 32.49 ± 3.60% |
| LoRA | 79.75 ± 0.00% | 0.8690 ± 0.0053 | 72.21 ± 0.21% | 33.33 ± 17.40% | 31.43 ± 7.31% |
| Last2 | 85.23 ± 1.46% | 0.9015 ± 0.0070 | 77.60 ± 1.86% | 40.00 ± 10.93% | 21.94 ± 5.67% |

| 모델 | seed | 선택 epoch | Top-1 | mAP | F1 | FPIR | FNIR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head-only | 42 | 100 | 81.01% | 0.8693 | 0.7197 | 41.67% | 28.48% |
| LoRA | 42 | 3 | 79.75% | 0.8721 | 0.7233 | 45.00% | 27.22% |
| Last2 | 42 | 3 | 86.08% | 0.9031 | 0.7926 | 38.33% | 18.99% |
| Head-only | 43 | 70 | 77.22% | 0.8489 | 0.7010 | 30.00% | 35.44% |
| LoRA | 43 | 5 | 79.75% | 0.8721 | 0.7233 | 41.67% | 27.22% |
| Last2 | 43 | 4 | 86.08% | 0.9076 | 0.7795 | 51.67% | 18.35% |
| Head-only | 44 | 83 | 79.11% | 0.8615 | 0.7167 | 30.00% | 33.54% |
| LoRA | 44 | 5 | 79.75% | 0.8628 | 0.7197 | 13.33% | 39.87% |
| Last2 | 44 | 5 | 83.54% | 0.8939 | 0.7559 | 30.00% | 28.48% |

Last2는 Head와 LoRA보다 세 seed 모두 mAP·Top-1이 높았다. 그러나 Last2의 F1 최적 FPIR은
30.00~51.67%로 변동했고, LoRA도 Top-1은 같지만 FPIR은13.33~45.00%였다.
검색 순위 안정성과 미등록 거절 안정성을 같은 것으로 판단하지 않는다.

[선택 모델 CSV](../experiments/phase8-local-2026-11-18/stability-v1/selected-by-seed.csv) ·
[seed 통계](../experiments/phase8-local-2026-11-18/stability-v1/family-statistics.csv) ·
[paired 비교](../experiments/phase8-local-2026-11-18/stability-v1/paired-delta-statistics.csv)

## Epoch 안정성

| Last2 seed | 선택 epoch | 선택 mAP | 마지막 epoch mAP | 마지막−선택 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 3 | 0.903060 | 0.871560 | -3.15%p |
| 43 | 4 | 0.907555 | 0.874279 | -3.33%p |
| 44 | 5 | 0.893896 | 0.893896 | 0.00%p |

손실과 Validation mAP는 단조롭게 함께 개선되지 않았다. 최적 epoch는3/4/5로 갈렸고,
seed42·43은 최적점 뒤 성능이 낮아졌다. 이는 추가 epoch의 이득을 보장하지 않으며,
과적합·최적화 변동 가능성을 분리하는 추가 검증이 필요하다. 수치만으로 원인을 확정하지 않는다.

![Last2 epoch별 성능](../experiments/phase8-local-2026-11-18/stability-v1/last2-epoch-stability.svg)

## Threshold·margin 효과

아래는 Last2 세 seed 평균이다. development는 같은 Validation에서 규칙을 최적화한 수치다.
Query OOF는 source leakage group별5-fold로 해당 Query를 제외한 나머지에서 threshold를 fit했다.
그러나 모델 checkpoint는 전체 Validation에서 선택됐으므로 **독립 모델 Test가 아닌 calibration 민감도 검사**다.

| 구간 | calibration FPIR 상한 | 방법 | 관측 FPIR 평균 | FNIR 평균 | 상한 충족 seed |
| --- | ---: | --- | ---: | ---: | ---: |
| development | 5% | score_only | 4.44% | 47.89% | 3/3 |
| development | 5% | score_and_margin | 4.44% | 46.41% | 3/3 |
| development | 10% | score_only | 10.00% | 44.73% | 3/3 |
| development | 10% | score_and_margin | 9.44% | 42.62% | 3/3 |
| query_oof | 5% | score_only | 5.56% | 49.37% | 1/3 |
| query_oof | 5% | score_and_margin | 7.22% | 50.84% | 1/3 |
| query_oof | 10% | score_only | 9.44% | 45.78% | 2/3 |
| query_oof | 10% | score_and_margin | 11.67% | 47.68% | 1/3 |

margin은 같은 Validation에서 FNIR을 소폭 낮췄지만, 5% Query OOF에서 세 seed 모두 FNIR이 악화됐고
목표 FPIR도1/3 seed만 충족했다. **안정적인 margin 개선은 확인하지 못했으므로 실사용 규칙으로 권하지 않는다.**
score-only도5% OOF 제약을1/3 seed만 충족했다. Unknown60개라는 작은 calibration으로 미래 FPIR을 보장할 수 없다.

![margin 개발/Query OOF 비교](../experiments/phase8-local-2026-11-18/operating-summary-v1/main-margin-dev-vs-oof.svg)

## 2장 Gallery — 별도 matched cohort

고정 v2에는 ID당 Gallery1장뿐이다. 알려진 ID마다 점수와 무관하게 최소 raw SHA Query1장을 등록에 추가하고,
그 사진·반복 view group을 평가 Query에서 제외했다. 원래 Lock/역할은 수정하지 않은 별도 overlay다.
2장 unit embedding을 평균하고 정규화한 ID prototype을 사용한다.

등록 사진128장·64 ID, 남은 Known Query94장(50 ID)·Unknown60장이다. Known14 ID는 남은 Query가 없어
이 보조 평가에서 성능을 확인하지 못했다. **single/mean2 모두 같은94+60 Query로 비교**했으며
원래158 Known의 메인 지표와 차이를 Gallery 효과로 해석하지 않는다.

Last2, score-only의 세 seed 평균:

| 구간 | calibration FPIR 상한 | FNIR single → mean2 | 실제 FPIR single → mean2 | FNIR 개선 seed | mean2 상한 충족 |
| --- | ---: | ---: | ---: | ---: | ---: |
| development | 5% | 49.29% → 39.01% | 4.44% → 5.00% | 3/3 | 3/3 |
| development | 10% | 46.81% → 34.04% | 8.89% → 8.89% | 3/3 | 3/3 |
| query_oof | 5% | 51.77% → 41.13% | 5.56% → 5.56% | 3/3 | 2/3 |
| query_oof | 10% | 48.58% → 34.40% | 9.44% → 10.00% | 3/3 | 2/3 |

이 matched 개발 코호트에서는 5/10% 상한 모두3/3 seed에서 FNIR 개선을 관찰했다.
OOF에서도 FNIR은 같은 방향이지만 실제 FPIR 목표 초과 사례가 있어, 독립 촬영·실물·운영 보장으로 확대하지 않는다.

![동일 Query에서 Gallery 효과](../experiments/phase8-local-2026-11-18/operating-summary-v1/matched-gallery-deltas.svg)

[모델별 상한 운영점](../experiments/phase8-local-2026-11-18/open-set-all9-v1/constrained-operating-points.csv) ·
[OOF 운영점](../experiments/phase8-local-2026-11-18/open-set-all9-v1/oof-operating-points.csv) ·
[집계/seed편차](../experiments/phase8-local-2026-11-18/operating-summary-v1/family-operating-summary.csv)

## 개발 대표 모델·threshold 잠금

선정된 모델은 Last2 seed42의 `epoch-003.pt`, SHA
`97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`이다.
새 seed43의 더 높은 mAP를 사후에 골라 대표로 바꾸지 않았다.

| 규칙 | FPIR 상한 | score t | margin d | 개발 FPIR | 개발 FNIR |
| --- | ---: | ---: | ---: | ---: | ---: |
| score_only | 5% | 0.709419451 | 0.000000000 | 5.00% | 48.73% |
| score_only | 10% | 0.689000626 | 0.000000000 | 10.00% | 44.94% |
| score_and_margin | 5% | 0.643599674 | 0.143392969 | 5.00% | 46.20% |
| score_and_margin | 10% | 0.684791576 | 0.070917205 | 8.33% | 43.67% |

위 margin 값은 재현할 **개발 운영점**이며 실사용 추천값이 아니다. 수치는 모델·전처리·Gallery와 함께 묶고
다른 seed에 임계값만 복사하지 않는다. Query OOF의 fold별 threshold를 단일 배포 threshold라고 하지 않는다.

[개발 후보 Lock](../experiments/phase8-local-2026-11-18/development-candidate-lock.json),
SHA `597f29a3ae1a09f0ae3f1c9538e4fbcc0fcec0a0cec6212e5ec5b3d8cafae3ad`.

## 테스트·복원·보존

자동 테스트 **281개 통과**. 기존 gradient/동결/누출/캐시 검증에 더해 반복 조건·timeout 보존,
정확한 운영점 탐색·cohort 분리·OOF·seed 통계·후보 선택·경로/파일/백업 검증을 검사했다.
새 모델6개는 새 인스턴스에서 Validation218 Query의 예측 ID·score·고정 threshold 지표가 일치했다.
전체9개 학습 이력·예산·대응 Head·선택 규칙·가중치/벡터 SHA도 교차 검증했다.

모든 epoch는 `carrier-runs/phase8-local-2026-11-18`에 그대로 있다. 선택6개는 optimizer/RNG·config·벡터·
후보/운영점/Gallery 규칙·코드와 함께 `checkpoints/mycarrier-phase8-local-20261118-repeats-v1.zip`에 묶었다.
327,471,180bytes, SHA `112013340f8d70e57a1382dc7de1fd3ddb639254387ac485b059a5aca66c5f7b`, CRC와 내부95파일 SHA 검증 완료다.

모델 복원에는 seed42/base/cache가 든 기존 Phase7 ZIP(493,299,331bytes,
SHA `014d1d00cb71a4af6e97bc8343ad4227a63d97037df72b8446036349afeb3360`)도 함께 필요하다.
또한 matching Git의 v2 evidence와 같은 runtime이 필요하며, 두 ZIP을 전체 원본 데이터 백업이라고 하지 않는다.
외부 백업은 [비공유 Drive 폴더](https://drive.google.com/drive/folders/1ViLHOuDy5tOtnw1_nau2XxQmDfI2jcGP)의
64MiB 조각+index로 보존하고 각 원격 readback·재조립 SHA·CRC/member SHA 영수증을 따른다.
인덱스 파일 ID를 단일 ZIP ID라고 표시하지 않는다. 원본 이미지·인증정보·공유 변경은 없다.

[테스트 XML](../experiments/phase8-local-2026-11-18/final-tests.xml) ·
[Phase7 외부 검증](../experiments/phase8-local-2026-11-18/external-backup/phase7-external-backup-verified.json) ·
[Phase8 외부 검증](../experiments/phase8-local-2026-11-18/external-backup/phase8-external-backup-verified.json)

## 다음 권장 작업

1. 기존 두 Test를 계속 보호한 상태로, 별도 등록2장·독립 Query/촬영 세션·다양한 Unknown을 갖춘 평가를 설계한다.
2. margin 채택을 보류하고 score-only를 대조군으로 유지한다. 2장 Gallery의 matched 이득을 새 독립 자료에서 확인한다.
3. 미매핑 실물3개의 ID를 확정한다. Proxy 성능을 실물5개·공항 일반화로 해석하지 않는다.
4. 추가 epoch나 더 큰 Backbone보다 등록 사진과 Unknown calibration의 범위를 먼저 검증한다.

현재 결과는 세 seed의 Validation 개발 비교다. 통계적 유의성·완전 수렴·독립 Test·실사용 품질 검증 완료를 주장하지 않는다.

외부 백업 최종 확인: 두 ZIP의 13개 조각·인덱스2개를 원격 raw fetch로 다시 받았고, 각 SHA·재조립 ZIP SHA·CRC·내부461파일 SHA가 일치했다. 원격15파일의 사용자 소유·비공유 상태를 재확인했다. 선택9개 모델과 base의 외부 백업 완료이며, 전체 epoch 체크포인트·원본 데이터 전체 백업 완료로 확대하지 않는다. `model-preservation.json`의 외부false는 패키징 당시 로컬 snapshot이고 현재 상태는 [전체 외부 검증 영수증](../experiments/phase8-local-2026-11-18/external-backup/all-selected-models-external-backup-verified.json)을 따른다.

GitHub 확인: payload `31d856fbf84b76cc6762705a6e010d2838506052`를 기존 비공개 Head-only 브랜치에 Push하고 원격 SHA 일치를 확인했다. main은 그대로다. [Push 영수증](../experiments/phase8-local-2026-11-18/git-push-verification.json)을 따른다.
