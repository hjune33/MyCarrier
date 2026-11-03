# Phase 3 Proxy Baseline 실행 방법

`proxy_baseline.py`는 Phase 2의 확정 자료를 읽어 Train/Validation CLS 캐시와 Validation 검색 결과를 만든다. Test 추론·평가 및 Head 학습 명령은 없다. 기존 `main.py`의 전처리와 CLS/cosine 방식은 유지한다.

## 설치

현재 Linux CPU 환경에서 검증한 명령이다. macOS Apple Silicon에서는 CPU 전용 wheel 설치 명령을 생략하고 일반 PyTorch wheel을 설치한다. 실제 MPS 실행은 아직 검증하지 않았다.

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
python3 -m venv .venv-baseline
source .venv-baseline/bin/activate

# Linux CPU: CUDA 패키지 없이 CPU wheel 설치
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-baseline.txt -r requirements-dev.txt
python -m pytest tests -q
```

이번 작업의 실제 가상환경은 `/workspace/scratch/carrier-baseline-venv`다. `requirements-baseline.txt`에 Torch2.7.1/Transformers4.51.3과 Audit decoder·기존 main 호환 의존성을 분리했다. `.venv-baseline/`, 모델/캐시/대형 산출물은 Git에 포함하지 않는다.

## 실행

원본은 현재 존재하는 경로를 지정한다. 다른 환경에서 `/workspace` 경로를 임의로 가정하지 않는다. Source/Phase 2가 없거나 hash가 다르면 실행을 중단한다. 모든 출력은 원본·Phase 1/2 바깥 새 디렉터리에 둔다.

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
HF_HOME=/workspace/model-cache/hf-home \
HF_HUB_DISABLE_XET=1 HF_HUB_ETAG_TIMEOUT=15 HF_HUB_DOWNLOAD_TIMEOUT=30 \
/workspace/scratch/carrier-baseline-venv/bin/python proxy_baseline.py \
  --phase2-dir /workspace/carrier-runs/phase2-proxy-results-2026-11-02-r08 \
  --data-root /workspace/datasets/carrier-source \
  --cache-dir /workspace/carrier-runs/phase3-cls-train-validation-2026-11-03 \
  --output-dir /workspace/carrier-runs/phase3-baseline-validation-2026-11-03 \
  --model-cache-dir /workspace/model-cache/huggingface \
  --device cpu --threads 4 --batch-size 8
```

Hugging Face 공개 저장소를 조회해 immutable commit을 확정하고 config/safetensors만 내려받는다. 각 weight SHA를 고정 commit의 LFS metadata와 대조하고, 누락/예상외/shape 불일치 checkpoint key가 있으면 실패한다. HTTP 전송 옵션은 상속받은 proxy/TLS 정책을 유지한다. 현재 실행 환경에서 `huggingface.co`와 공식 파일 전송 도메인 `cas-bridge.xethub.hf.co` 접근이 허용돼야 한다. 설정 저장과 실행 중 환경 적용 상태는 별개다. 프록시 거부를 우회하거나 임의 mirror/랜덤 가중치를 사용하지 않는다.

이미 확보한 공식 safetensors snapshot은 `--model-dir /실제/모델/디렉터리`로 지정할 수 있다. 알고 있는 immutable commit은 `--revision <40자리 commit>`으로 지정한다. 로컬 파일은 architecture/weight SHA/완전한 checkpoint 로딩을 검증하되 출처를 `user_supplied_local_snapshot`으로 구분한다. 오프라인 캐시 재사용에는 이 로컬 경로를 사용한다.

`--device auto`는 이미 존재하는 CUDA→MPS→CPU 순으로 선택하며 외부 자원을 생성하지 않는다. 현재 환경은 CPU만 사용 가능하다. 캐시는 동일 설정이면 검증 후 재사용하며, 원본·pixel/정책·모델·전처리·라이브러리·순서·protocol이 다르면 덮어쓰지 않고 거부한다. 기존 결과 폴더도 덮어쓰지 않는다. 새 실험에는 새 경로를 지정한다.

## 고정 데이터와 전처리

- 공식 Phase 2 protocol SHA `51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd`, contract SHA `98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f`, review inventory SHA를 pin한다. 파일 간 hash·850개 원본 SHA·ID 소속·라벨·역할·누출·반복 대표·Holdout을 검증한다.
- Train73/Validation24/Test24 ID, 사용 이미지378/119/128을 유지한다. 모델 입력은 **Train378+Validation119=497장**뿐이다. Test 원본의 SHA를 무결성 목적으로 읽지만 임베딩/예측/threshold에 사용하지 않는다.
- 승인된 RGB 대표 frame0·EXIF 방향·Phase 2 pixel SHA를 검증한다. HEIC/PNG/WebP/JPG/MPO를 지원하며 손상/결측을 조용히 건너뛰지 않는다.
- 기존 전처리 그대로: 짧은 변256 bicubic resize(Python round) → 중앙224×224 crop → /255 → ImageNet mean/std. 일반 증강이나 AI 이미지는 추가하지 않는다.
- `eval()`·모든 parameter `requires_grad=False`·`inference_mode()`를 사용한다. 실제 forward 전후의 state hash와 gradient 부재도 검증한다.

## 결과와 지표

실제 추론·평가가 모두 성공한 뒤에만 결과 디렉터리를 원자적으로 발행한다. 실패가 정상 완료로 기록되지 않는다.

| 파일 | 내용 |
| --- | --- |
| 캐시 `embeddings.npz` | 이미지별 raw CLS와 L2 normalized CLS, float32 `[497,768]` |
| 캐시 `index.csv`/`metadata.json` | 각 배열 행의 경로·SHA·역할·순서와 모델/전처리/hash 연결 |
| `similarity_results.csv` | Validation Query100 × Gallery19의 cosine 1,900개 |
| `ranking_results.csv` | Query별 예측·정답순위·AP·accept/reject/오류 유형 |
| `threshold_metrics.csv` | Validation query-level threshold 전체 후보와 지표 |
| `threshold.json` | 선택한 실수 threshold·선택정책·protocol/모델/cache 연결 |
| `metrics.json` | known Top-1/mAP, open-set P/R/F1·FPIR/FNIR, 호환 pairwise 지표 |
| `retrieval_errors.csv` | 선택 threshold의 오류. 오류가 없으면 header만 저장 |
| `run_config.json`/`dataset_hashes.json` | 실제 장치·thread/batch·모델 revision/weight·전처리·구현/hash |
| `head_preparation.json` | Train/Validation 캐시 행, Phase 2 계약/ID 순서와 공통 평가 연결 |

Top-1/mAP는 Gallery 정답이 있는 **known Query76장**만 평균한다. Unknown24장은 AP 평균에서 제외한다. Gallery가 ID당1장인 현재 mAP는 평균 reciprocal rank와 같다.

주 지표는 query-level 식별 기준이다. 정답 known을 승인하면 TP, 잘못된 known을 승인하면 FP와 FN 모두에 포함한다. unknown 승인도 FP, known 거절은 FN, unknown 거절은 TN이다. FPIR=unknown 승인/전체unknown, FNIR=정답으로 승인되지 않은 known/전체known이다. 기존 main의 pairwise 지표는 동일 threshold에서 별도로 저장하며 둘의 분모를 혼동하지 않는다.

Threshold는 **Validation identity F1 최대 → FPIR 최소 → 높은 threshold** 순으로 결정한다. 후보는 Validation 최대 score의 고유값과 -1 및 `nextafter(1,+inf)`다. 비교는 `score>=threshold`이며 실수를 반올림하지 않는다. 이 지표는 Validation에서 맞춘 calibration 결과이고 독립 Test 수치가 아니다. Unknown은5 ID·24장뿐이므로 실제 공항 오탐률이나 낮은 FPIR 운영 보장을 의미하지 않는다.

Head 단계는 같은 cache·Gallery/Query·정답·공통 `retrieval_metrics.py`·threshold 선택정책을 재사용한다. 실제 SupCon/Triplet·gradient·sampler·checkpoint 테스트는 다음 단계다. 현재 `head_preparation.json`은 실제 추론 성공 후에만 생성되며 학습 성공을 뜻하지 않는다.
