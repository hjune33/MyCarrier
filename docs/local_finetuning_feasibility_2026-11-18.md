# MyCarrier 로컬 파인튜닝 자원 검토

> 후속 범위 확정: 사용자가 7번 실제 Mac 점검을 이번 작업에서 제외했다. 아래 프로브/연결 설명은 시도 및 향후 참고 기록이며 현재 작업의 미완료 조건이 아니다. 학습 방식별 자원 비교는 실측 없는 이론 추정으로 유지한다.

2026-11-18. **현재 Mac의 실제 사양과 MPS 실행 가능 여부는 미확인이다.** 연결된
실행기는 Linux x86_64 Cloud다. 사용자 확인 후 앱 목록에서 Mac Studio의 기존
Codex Remote 호스트를 확인했다. Cloud의 SSH/VPN/portal 연결 부재와 Codex Remote
연결은 별개다. 현재 Cloud 도구에는 그 호스트에 새 명령을 보내거나 작업을 생성/이관하는
기능이 없어, Mac Studio Remote 작업에서 프로브를 실행한 결과가 필요하다.
아래 수치는 기존 DINOv2/Head 구조에서 계산한 계획용 추정이다. 이번 작업에서
모델 추론·학습·backward·가중치 변경·유료 GPU 생성은 하지 않았고, Mac에 패키지를
설치하거나 학습용 의존성을 설치하지 않았다. Cloud의 별도 검수 venv에는 이미지
디코딩·검수 테스트용 `pillow-heif`·`ImageHash`·`pytest`를 설치했다. 이 설치를
Mac 환경이나 학습 실행 가능성이 검증된 것으로 해석하지 않는다.

## 실제 Mac 확인 방법

새 [점검 스크립트](../scripts/probe_local_mac.py)를 **Mac에서, 학습에 사용할 Python
환경으로** 실행하고 JSON을 확인해야 한다. 경로는 실제 데이터를 저장할 기존 경로다.

```bash
python3 scripts/probe_local_mac.py \
  --storage-path /실제/데이터/저장경로 \
  --check-mps-tensor > mac-probe.json
```

이 명령은 CPU 모델·물리/논리 코어, GPU/Metal·GPU 코어(시스템이 제공하는 경우),
물리 메모리, 저장소 여유 bytes, macOS/architecture, 현재 Python과 PyTorch 버전,
`torch.backends.mps.is_built()`/`is_available()`를 읽는다. Apple Silicon으로 확인되면
물리 메모리가 CPU/GPU 공유 메모리임을 명시한다. 지원되는 PyTorch에서는 MPS의
권장 working-set 크기도 기록한다. `--check-mps-tensor`는 2×2 float32 행렬 연산만
수행하며 모델/데이터를 읽지 않는다. 설치된 torch가 없거나 MPS가 지원되지 않으면
오류/미지원 상태를 기록하며 설치나 CPU 대체 성공으로 덮지 않는다. 호스트·화면
일련번호와 로그인 계정 정보는 출력하지 않는다.

Cloud에서의 문법·비Mac 분기 검사는 통과했다. Cloud 출력의
`executed_on_mac=false`, `local_Mac_remains_unverified`는 Mac 점검 완료가 아니다.
Mac JSON이 도착하기 전에는 CPU/GPU 종류·통합 메모리 용량·여유 SSD·학습 가능
batch·소요시간을 확정할 수 없다. 작은 tensor 연산 성공도 DINOv2 전체 backward의
연산 지원·수치 안정성·메모리 적합성을 보증하지 않는다. 그 검증은 승인 후 별도 작업이다.

## 기존 구현과 재사용 범위

확인한 기준은 `codex/head-only-finetuning-20261105`의 Phase 4~5 기록과 코드다.
DINOv2-base Backbone은 **86,580,480 parameter**, hidden size 768, 12개 block이다.
Phase 4 선택 Head는 Linear 768→128+bias+L2, **98,432 parameter**다.

- `head_training.py`는 detached CLS 벡터만 받으며 Backbone·이미지 loader를 받지 않는다.
  `head_study.py`도 hash가 맞는 기존 캐시를 읽는 Head 전용 실행기다.
- `dinov2_features.py`는 frozen 모델과 `inference_mode`로 CLS를 추출한다.
  LoRA/부분/전체 Backbone 학습을 이 코드의 옵션 변경만으로 실행할 수 없다.
- Backbone을 조금이라도 바꾸면 최종 CLS가 달라진다. 과거 최종 CLS 캐시는 그
  Backbone 학습 입력을 대신할 수 없다. 과거 cache·모델·결과는 그대로 두고,
  승인된 후속 버전에서 이미지 경로·학습 graph·새 cache/provenance가 필요하다.
- 재사용 가능한 것은 검수 manifest·관계/불확실 쌍 마스킹·P×K 샘플링 원칙,
  deterministic 전처리와 공통 검색/고정 Threshold 평가 정의다. 과거 protocol 및
  라이브러리 hash 검사를 끄거나 과거 결과를 덮어쓰는 방식으로 구현하지 않는다.

Phase 4의 CPU 57.82초 Head 학습은 작은 CLS 학습 시간이다. 이미지 Backbone 학습
시간으로 확대 추정할 수 없다. Phase 5 Test Top-1 79.52%와 FPIR 50%는 고정된
과거 결과로 보존하며 v2 선택·재보정의 자료로 사용하지 않는다.

## 학습 방식별 계산량·메모리 비교

아래는 **학습을 실행하지 않고 계산한 float32 이론 최소 상주량**이다. 기존 Backbone
가중치, 학습 parameter의 gradient, AdamW의 두 FP32 moment를 합했다. activation,
optimizer 임시 buffer, attention workspace, allocator cache/fragmentation, Python,
이미지 디코딩·prefetch, OS·다른 앱과 checkpoint 로딩 중 중복 메모리는 포함하지 않았다.
따라서 아래 MiB만 확보하면 학습된다는 뜻이 아니다. mixed precision의 효과도 측정하지 않았다.

| 방식 | 학습 parameter(Head 포함) | 가중치+gradient+AdamW 최소 | 저장할 학습 가중치 FP32 | 주 계산 특성 |
| --- | ---: | ---: | ---: | --- |
| 기존 CLS Head-only | 98,432 | 약 1.50 MiB + CLS | 약 0.38 MiB | 이미지 Backbone 학습 없음 |
| Q/K/V LoRA rank4, 전체12block | 319,616 | 약 335.16 MiB | 약 1.22 MiB | Backbone 가중치 고정, 전체 깊이 역전파 |
| Q/K/V LoRA rank8, 전체12block | 540,800 | 약 338.53 MiB | 약 2.06 MiB | rank4와 activation 비용 차이는 작음 |
| Q/K/V LoRA rank16, 전체12block | 983,168 | 약 345.28 MiB | 약 3.75 MiB | 학습 자유도 증가, 성공률 우월성 미검증 |
| 마지막2block+최종norm+Head | 14,278,784 | 약 494.06 MiB | 약 54.47 MiB | 앞10block은 frozen/no-grad로 설계 가능 |
| 마지막4block+최종norm+Head | 28,457,600 | 약 656.33 MiB | 약 108.56 MiB | 학습 block과 저장 activation 증가 |
| 전체 Backbone+Head | 86,678,912 | 약 1,322.62 MiB | 약 330.65 MiB | 전체 역전파, 가장 큰 자유도/과적합 위험 |

LoRA 가중치 수는 query/key/value 각각 768→768 선형층 36개에 `r×(768+768)`을
적용한 가정이다. bias는 동결하고 norm·MLP·출력 projection은 LoRA 대상에서 제외했다.
구현에서 Q/V만 바꾸거나 fused QKV를 사용하면 수가 달라진다. 현재 LoRA 코드는
구현되어 있지 않다. 부분 학습 parameter는 block당 7,089,408개와 최종 LayerNorm
1,536개를 기준으로 계산했다. 실제 후속 구현에서 trainable 목록을 다시 검증해야 한다.

총 모델 parameter를 P, 학습 parameter를 T라 하면 float32 가중치가 모두 메모리에
있는 경우 최소량은 `4P + 12T bytes`다. LoRA는 P에 새 adapter parameter도 더한다.
Head-only 행은 Backbone을 로드하지 않는 기존 캐시 학습이므로 별도다. AdamW의
foreach/temporary 구현이나 AMP master weight가 있으면 추가 메모리가 필요하다.

**LoRA는 optimizer/gradient를 크게 줄여도 activation을 없애지 않는다.** 앞 block의
adapter를 학습하려면 뒤 block을 거쳐 gradient가 전달돼야 한다. 224입력·patch14의
257 tokens/12 heads에서 attention score 행렬 하나만으로 `B×12×257²×4 bytes`,
즉 block당 이미지 한 장에 약3.02 MiB다. 12block·batch32이면 이러한 행렬 한 종류만
약1.13 GiB이며, 실제 저장 graph에는 다른 tensor도 있다. 이는 전체 peak의 측정치나
엄격한 하한값 산정이 아니라, batch와 token 수가 parameter 수보다 중요할 수 있음을
보여주는 크기 예시다. attention kernel/fused 구현에 따라 행렬의 저장 방식도 달라진다.

부분 학습은 frozen prefix를 `no_grad`로 분리하면 prefix의 역전파 graph를 저장하지
않아 LoRA 전체 깊이보다 activation 비용이 작을 수 있다. 다만 마지막 block 입력을
캐시하려면 CLS가 아닌 patch-token 전체가 필요하다. 257×768 float32는 이미지당
약0.753 MiB로 CLS float32 3 KiB보다 크다. 이 prefix-token cache는 현재 없으며,
이번 작업에서 생성하지 않았다.

## Mac 통합 메모리별 조건부 권고

실제 Mac 측정 전의 보수적인 시작안이다. 아래 batch는 향후 승인된 메모리 probe로
조정해야 하며, 실행 성공이나 시간 추정 결과가 아니다. Apple Silicon에서는 GPU에
전용 VRAM이 따로 있다고 계산하지 않는다. SSD 여유와 swap이 RAM을 대신하지 않는다.

| 통합 메모리 | 조건부 권고 | 후속 승인 시 확인할 범위 |
| --- | --- | --- |
| 8 GiB | CLS Head-only 우선 | 이미지 Backbone 학습은 기본 권고에서 제외; 작은 LoRA도 OS/앱 경쟁과 swap 위험 |
| 16 GiB | rank4/8 LoRA 우선 검토 | 224입력, P=2/K=2(batch4)부터 별도 probe; 전체 학습은 우선안으로 두지 않음 |
| 24/32 GiB | rank4/8 LoRA 또는 마지막2block 비교 | P=2~4/K=2(batch4~8) 시작 후보; 실제 MPS peak·온도·처리량 검증 필요 |
| 64 GiB 이상 | LoRA/부분 학습을 먼저 기준으로 확보 | 전체 학습도 자원상 후보가 될 수 있으나 성능 우월성·데이터 충분성은 별도 검증 |

P×K 계약에는 서로 다른 ID와 각 ID의 다른 원본 사진이 필요하다. batch를 임의로
2장까지 줄이면 SupCon/Triplet의 유효 Negative가 사라질 수 있다. 기존 P16/K2의
batch32를 gradient accumulation으로 대체해도 한 loss에 보이는 Negative 집합이
같아지지 않는다. gradient accumulation·checkpointing·gradient caching은 각각
의미와 검증 범위가 다르므로 추후 별도 구현/테스트 없이 동등한 프로토콜이라고 하지 않는다.

MPS가 없으면 기존 CLS Head는 CPU로 실행 가능한 구조다. 이미지 LoRA/전체 학습도
CPU 이론 실행 가능성과 실제 유용한 소요시간은 다르다. CPU 기반 전체 학습은 현재
Mac의 처리량이 측정되기 전 기본 권고로 삼지 않는다. CUDA 전용 optimizer나 4-bit
QLoRA/bitsandbytes가 MPS에서 동일하게 동작한다고 가정하지 않는다.

## 저장 공간과 검수 완료 후의 권장 순서

Mac의 실측 free bytes가 필요하다. 보존할 원본 크기를 D, 사용 이미지 수를 N,
보존할 run 수를 R이라고 하면 원본/staging 이중 보존만으로 최대약2D가 필요하다.
기존 raw/normalized CLS 두 배열은 대략 `6,144N bytes`이고, 새 이미지 Backbone
학습 중 모든 원본을 RGB로 한꺼번에 메모리에 올리는 방식은 피해야 한다.

이번 Drive 검수에서 확인한 전체 업로드 원본은 **2,539장·780,449,685 bytes
(약0.727 GiB)**다. 이는 학습 채택 수가 아니라 기존·신규를 합한 원본 수량이다.
이 원본을 staging과 함께 이중 보존하는 단순 예시는 `2D=1,560,899,370 bytes`
(약1.454 GiB)다. 2,539장 전부에 raw/normalized CLS를 만들었다고 가정한 저장량은
`2,539×6,144=15,599,616 bytes`(약14.88 MiB)지만, 예약·과거 Test·검수 보류·중복
제외 전의 수량으로 계산한 예시일 뿐이다. 이번 작업에서 그 캐시를 추출하거나
이 2,539장을 학습용으로 승인하지 않았다. 이 저장량 계산으로 학습 시간이나 peak
메모리를 측정한 것으로 기록하지 않는다.

전체 FP32 모델 가중치 사본은 약331 MiB/run이다. gradient 없는 AdamW 재개
checkpoint도 모델+두 moment 기준 약992 MiB/run에 부가 상태가 더해진다. 추출
임시 파일·메타데이터·로그·시각검수 사진·다운로드 ZIP/해제본·기존 백업·OS 여유를
별도로 남겨야 한다. LoRA adapter만 백업하면 크기는 작지만 원래 Backbone의
revision/SHA와 Head/설정도 있어야 복원 가능하다.

권장 학습 규모는 업로드 수가 아니라 **사람 검수 통과 ID·고유 사진 수·관계/누출 그룹·
예약 holdout 제외·새 분할의 known/unknown 최소 수량**이 결정한다. 폴더 수 증가만으로
86.58M 전체 학습의 데이터 충분성을 보장할 수 없다. 불확실 라벨은 승인하지 않고
검수 목록에 남긴다.

승인 후의 우선 비교안은 새로 검수된 v2 Train/Validation에서 기존 frozen Backbone+Head를
기준으로 두고, rank4/8 LoRA와 마지막2block 중 제한된 후보를 비교하는 것이다.
현재 규모에서 전체 학습은 가장 먼저 선택할 방법이 아니다. 이유는 Mac 자원뿐 아니라
Proxy/물리적 ID 라벨의 불확실성, 적은 ID당 시점, 미등록 거절 일반화와 과적합 위험이다.
이번에는 이를 위한 **계획/환경 점검 도구만 추가했으며 학습 코드를 바꾸지 않았다.**

## PyTorch 공식 근거와 미확인 사항

2026-11-18 조회한 [MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)는
`is_built`와 `is_available`를 구분하며, MPS의 float64 미지원을 설명한다.
[torch.mps](https://docs.pytorch.org/docs/stable/mps.html)는 현재 tensor 메모리,
driver 메모리, 권장 working-set API를 구분한다.
[MPS 환경 변수](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)의
CPU fallback은 미지원 연산을 CPU로 보낼 수 있지만 Mac에서 해당 학습이 실행됐다는
증거가 아니며 처리량이 저하될 수 있다. MPS 메모리 제한을 무조건 해제하는 설정은
이 계획에서 권고하지 않는다. 실제 설치 버전의 macOS/연산 지원을 확인해야 하며
최신 문서의 요구조건을 과거 고정 Torch2.7.1 환경에 그대로 적용하지 않는다.

남은 확인은 Mac probe JSON, 현재 사용 Python 환경의 decoder/MPS 지원, 사용 가능한
정확한 데이터 규모와 라벨 품질, 승인 후 model forward/backward의 수치·peak-memory·
처리량이다. 이번 작업에서 그 학습 검증을 수행한 것으로 기록하지 않는다.
