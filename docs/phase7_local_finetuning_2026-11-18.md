# Phase 7 — Mac Studio 로컬 파인튜닝 결과

2026-11-18 (Asia/Seoul). **v2 무결성 검증, 환경 점검, Head-only 100 epoch 재학습,
이미지 기반 LoRA·마지막 2개 블록 각각 5 epoch 학습 및 동일 Validation 비교를 마쳤다.**
이 수치는 모델·threshold를 선택한 Validation 개발 지표이며 독립 Test 성능이 아니다.

## 데이터와 보호 범위

- Lock SHA: `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`.
- Train **254 ID·1,254장**, Validation **81 ID·282장**, 새 Test **81 ID·289장**.
- Validation은 Gallery64·Known Query158·Unknown Query60이다. 네 모델에 같은 목록과 순서를 적용했다.
- 선택1,825장 전부 raw 크기·SHA와 대표 RGB pixel SHA, Lock 내부·외부 근거 해시가 일치했다.
  로컬1,257장+iCloud266장+Drive302장을 별도 mirror에 복원했다. 원본을 재인코딩하지 않았다.
- 학습 후에도 전체1,825장 raw/pixel과 고정 근거 해시를 재검증했다. 원본·확정 Lock은 변경하지 않았다.
- 기존 Phase5 Test24 ID의 전체 이미지·출처 연결 성분과 C09/C10을 v2에서 제외했다.
  새 Test는 무결성 검사만 했고 모델 추론·특징 추출·학습·선택에 사용하지 않았다.
- 실물 평가 총5개 예약을 유지했다. C09/C10 외3개의 source ID는 미매핑이므로
  전체5개의 기계적 제외가 증명됐다고 하지 않는다. 미확정 ID를 임의로 연결하지 않았다.

[확정 보고서](v2_dataset_finalization_2026-11-18.md) ·
[입력 무결성](../experiments/phase7-local-2026-11-18/data-integrity.json) ·
[학습 후 보존 검증](../experiments/phase7-local-2026-11-18/preservation-v2/post-training-data-verification.json)

## 환경과 구현

Mac Studio **M1 Max·통합 메모리32GiB**, macOS26.5.1, 초기 여유 SSD 약108GiB에서 실행했다.
샌드박스에서는 MPS unavailable이었지만 승인된 로컬 실행에서 MPS available과
실제 tensor forward/backward를 확인했다. 초기 swap은 약6.83GiB/8GiB였다.

별도 `.venv-phase7`은 Python3.12.14 arm64, torch2.8.0, transformers4.57.1,
numpy2.3.5, Pillow12.3.0, pillow-heif1.8.1, safetensors0.8.0을 사용한다.
기존 학습 패키지는 `.pth`로 읽고 고정 decoder는 새 venv에 설치했다. 기존 venv는 바꾸지 않았다.
[재구성 의존성](../dinov2-carrier-baseline/requirements-phase7.txt)과
[실행 환경](../experiments/phase7-local-2026-11-18/environment/training-runtime.json)을 보존했다.

DINOv2-base revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`,
가중치 SHA `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`,
config SHA `f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70`을 확인했다.
공식 가중치를 로컬에서 재사용했고 유료 GPU는 사용하지 않았다.

기존 pinned loader·전처리·Phase4/5 실행기는 수정하지 않았다.
새 [image_training.py](../dinov2-carrier-baseline/image_training.py)와
[local_finetuning.py](../dinov2-carrier-baseline/local_finetuning.py)는 다음 범위를 학습한다.

| 모델 | 학습 범위·parameter | 사전 고정 예산 | 장치 |
| --- | --- | --- | --- |
| Frozen | Backbone 고정 | 학습 없음 | MPS |
| Head-only | Linear768→128, 98,432 | 100 epoch, lr1e-3 | CPU |
| LoRA | 전체12블록 Q/K/V rank4·alpha4+Head, 319,616 | 5 epoch, lr1e-4 | MPS |
| Last2 | 마지막2블록+최종 LayerNorm+Head, 14,278,784 | 5 epoch, lr1e-5 | MPS |

이미지 모델은 **새 v2 Head**에서 시작했다. LoRA는 이미지에서 실제 gradient를 전파하고,
Last2는 앞10블록을 `no_grad`로 계산한다. 최종 CLS 캐시로 Backbone 학습을 대신하지 않았다.
모든 epoch에서 Train1,254장을 최소1회 사용하는 P4K2 sampler, 불확실 관계 마스크,
SupCon temperature0.07, AdamW weight decay1e-4, gradient clip L2=1, float32를 적용했다.
seed42 단일 실행이며 증강 없이 고정 resize256 bicubic→center224→ImageNet 정규화를 유지했다.

checkpoint는 Validation mAP→Top-1→identity F1→낮은 FPIR→이른 epoch로 선택했다.
threshold는 Validation identity F1 최대→낮은 FPIR→높은 threshold로 선택했다.
서로 다른 epoch·학습률·CPU/MPS 예산과 2단계 Head warm-start를 사용했으므로
계산량을 통제한 아키텍처 우열 실험은 아니다.
[사전 고정 조건](../experiments/phase7-local-2026-11-18/pre-registered-protocol.json) ·
[실제 명령](../experiments/phase7-local-2026-11-18/execution-commands.json)

## 같은 v2 Validation 비교

| 모델 | Top-1 | mAP | identity F1 | FPIR | FNIR | threshold | 선택 checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Frozen | 39.87% | 52.30% | 33.60% | 96.67% | 60.76% | 0.468986 | none |
| Head-only | 81.01% | 86.93% | 71.97% | 41.67% | 28.48% | 0.536132 | epoch-100.pt |
| LoRA | 79.75% | 87.21% | 72.33% | 45.00% | 27.22% | 0.511096 | epoch-003.pt |
| Last2 | 86.08% | 90.31% | 79.26% | 38.33% | 18.99% | 0.564457 | epoch-003.pt |

Top-1·mAP의 분모는 Known158장이다. ID당 Gallery1장이므로 AP는 정답 순위의 역수다.
FPIR은 Unknown60장 중 수락 비율, FNIR은 Known158장 중 정답 ID로 수락되지 않은
비율이며 거부·오식별을 모두 포함한다. identity F1은 오식별 Known을 FP와 FN 양쪽에 센다.

Last2가 이번 단일 실행의 검색·F1·FPIR/FNIR에서 가장 나았다. LoRA는 Head보다 mAP·F1이
소폭 높지만 Top-1·FPIR은 나빠 명확한 우월성을 확인하지 못했다. Last2도 F1 선택점에서
Unknown23/60을 오수락하므로 낮은 오탐 운영 준비 완료로 해석하지 않는다.

threshold별 sweep에서 제한 FPIR 이하의 최소 FNIR은 다음과 같다(실제 FPIR / FNIR).

| FPIR 제한 | Frozen | Head-only | LoRA | Last2 |
| --- | ---: | ---: | ---: | ---: |
| 0% | 0.00% / 95.57% | 0.00% / 69.62% | 0.00% / 68.35% | 0.00% / 58.86% |
| 5% | 5.00% / 89.24% | 5.00% / 57.59% | 5.00% / 53.80% | 5.00% / 48.73% |
| 10% | 10.00% / 84.81% | 8.33% / 49.37% | 10.00% / 45.57% | 10.00% / 44.94% |
| 20% | 16.67% / 80.38% | 20.00% / 37.34% | 20.00% / 39.24% | 20.00% / 29.11% |

**FPIR≤5%에서도 Last2 FNIR은48.73%다.** Unknown이60장이므로 FPIR 한 건은 약1.67%p다.
이 운영점 역시 같은 Validation에서 고른 개발 수치다.

![Validation threshold trade-off](../experiments/phase7-local-2026-11-18/comparison/validation-tradeoff.svg)

[전체 비교 CSV](../experiments/phase7-local-2026-11-18/comparison/comparison.csv) ·
[전체 threshold CSV](../experiments/phase7-local-2026-11-18/comparison/threshold-sweeps.csv) ·
[제한 FPIR 비교](../experiments/phase7-local-2026-11-18/comparison/fnir-at-fpir.csv)

## 시간·메모리 실측

| 모델 | epoch 학습 합계(s) | 실행 구간(s) | 프로세스 최대 RSS(GiB) | 관측 MPS driver(GiB) |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0.00 | 69.31 | 1.567 | 1.417 |
| Head-only | 37.95 | 39.76 | 0.855 | 0.000 |
| LoRA | 492.38 | 592.31 | 1.559 | 2.449 |
| Last2 | 376.39 | 473.41 | 1.724 | 1.451 |

실행 구간은 사전 이미지 무결성 검사·입력 해시 확인 뒤 시작하며 모델 준비·학습·Validation·복원을
포함한다. Frozen69.31초는 CLS추출+평가다. Head용 CLS추출 시간은 Head39.76초와 별도다.
MPS driver는 이미지 학습의 주기 표본 최대이며 Frozen은 종료 snapshot이다. 연속 peak가 아니다.
RSS와 MPS 메모리를 합산하면 통합 RAM을 중복 계상할 수 있으므로 더하지 않는다.

LoRA3배치 probe는 driver2.45GiB, Last2는1.45GiB였다. 두 본 학습 모두 관측 swap 증가0,
메모리 한도 중단0이었다. driver10GiB 또는 시작 대비 swap1GiB 증가 시 중단하는 검사를 사용했다.
초기 warmup 포함 예상이45분 이내임을 확인하고 시작했으며 watermark 해제·숨은 CPU fallback은 없다.
프로브 가중치는 본 학습에 재사용하지 않았다. 시간은 이 Mac 작업 중의 측정이며 통제된 benchmark는 아니다.

## 검증·모델 보존

- 관련 자동 테스트 **182개 통과**. gradient·동결 prefix·LoRA A/B·불확실 관계·누출 차단·캐시 결속,
  checkpoint·optimizer/RNG 복원, 결과 검산, 상대 경로 ZIP 보존을 합성 자료로 검사했다.
- 실제 Head·LoRA·Last2는 매 epoch 전체 Train을 사용했고 유한 gradient와 동결 불변을 통과했다.
- 세 선택 checkpoint를 **새 모델 인스턴스**에 복원해 Validation218 query의 ID·점수와
  고정 threshold 지표가 정확히 일치했다(최대 score 오차0). Validation282 임베딩을 NPZ에 보존했다.
- 독립 검산은 고정282장·Gallery64·Query218 목록을 대조하고 저장 full vector로 순위·mAP,
  수동 TP/FP/FN/TN·F1·FPIR·FNIR 및 모든 threshold sweep을 재계산했다.
- 보존 스크립트의 첫 상대 경로 오류는 archive 생성 전에 발생했다. 입력 경로 정규화와
  회귀 테스트로 수정하고 별도 `preservation-v2` 경로에서 재실행했다. 기존 체크포인트·원본은 불변이다.

[테스트 XML](../experiments/phase7-local-2026-11-18/final-tests.xml) ·
[독립 비교 검산](../experiments/phase7-local-2026-11-18/comparison/verification.json) ·
[Head 복원](../experiments/phase7-local-2026-11-18/head-fresh-restoration.json) ·
[LoRA 복원](../experiments/phase7-local-2026-11-18/lora-fresh-restoration.json) ·
[Last2 복원](../experiments/phase7-local-2026-11-18/last2-fresh-restoration.json)

원본은 `datasets/phase7-v2-source`, base는 `datasets/phase7-model-base`, 모든 epoch의
체크포인트·결과는 `carrier-runs/phase7-local-2026-11-18`에 있다.
선택3개 checkpoint·base·cache·Validation 벡터·결과의 별도 묶음은
`checkpoints/mycarrier-phase7-local-20261118-selected-v1.zip`이다.
[ZIP 보존 영수증](../experiments/phase7-local-2026-11-18/preservation-v2/model-preservation.json)의
전체 ZIP SHA·CRC·각 member SHA readback을 확인한다.

Git에는 코드·설정·작은 지표·해시만 보존한다. 원본·가중치·NPZ·대형 ZIP은 포함하지 않는다.
이 ZIP은 **같은 Mac 내부 SSD**의 사본이므로 독립 외부 모델 백업 완료가 아니다.
GitHub 원격 반영은 후속 push 영수증과 branch SHA 확인을 기준으로 기록한다.

남은 검증은 다중 seed·별도 촬영 세션·실물 매핑과 외부 모델 백업이다.
MPS 학습을 별도로 다시 수행한 비트 동일성, 긴 학습의 CLI 자동 resume는 검증/구현하지 않았다.
optimizer/RNG 함수 복원 테스트와 CLI resume는 구분한다. 이 결과를 검증된 물리적 ID·
독립 인터넷 출처·공항 현장 성능 또는 사용자 실물5개 평가로 확대하지 않는다.
새 Test는 별도 승인 없이 실행하거나 이번 결과로 수정하지 않는다.

GitHub 후속 확인: payload `6fa47e4d736b60b1d9a978524842ef6bd9ae3355`를 기존 비공개 Head-only 브랜치에 Push하고 원격 SHA를 확인했다. main은 그대로다. 상세 복원 명세·Drive 영수증·로그68개는 로컬에 남겼고 코드·요약 증빙만 전송했다. [원격 확인 영수증](../experiments/phase7-local-2026-11-18/git-push-verification.json)을 따른다.
