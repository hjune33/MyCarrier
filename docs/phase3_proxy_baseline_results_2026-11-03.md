# Phase 3 Proxy Baseline 구현·검증 결과

2026-11-03(Asia/Seoul). **구현과 자동 테스트는 완료했으나, 실제 모델 다운로드가 현재 실행 환경의 프록시403으로 차단되어 실제 CLS 임베딩·Validation 성능·threshold 측정은 미완료다.** 이 보고서는 Baseline 실험 성공 보고가 아니다.

## 구현

기존 코드·projects.md·Phase 2 최종 결과를 먼저 확인했다. 기존 저장소 구조에 다음 파일을 추가하고 필요한 부분만 변경했다.

- `baseline_data.py`: 공식 protocol/contract/inventory hash pin, 원본850 SHA·소속·역할·분할·누출·대표·예약 검증, HEIC/MPO/EXIF/RGB 대표 읽기.
- `dinov2_features.py`: 기존 전처리와 동일한 RGB입력, frozen DINOv2 CLS 추출, raw/L2 캐시·model/source/order/hash 검증과 원자적 저장.
- `retrieval_metrics.py`: cosine 순위·known-only Top-1/mAP, open-set P/R/F1·FPIR/FNIR, Validation 전용 threshold 결정 및 호환 pairwise 지표.
- `proxy_baseline.py`: Train/Validation497장만 선택하는 실행 경로, 공개모델 commit/LFS SHA와 checkpoint 로딩 검증, backbone 전후 상태 검증, 결과·Head 연결 설정 저장. Test 평가/학습 명령은 없다.
- 기존 `main.py`: `threshold_metrics`만 공통 pairwise 함수로 위임했다. 기존 반환형식·지표·전처리·폴더 평가 동작은 유지한다.
- `requirements-baseline.txt`, Phase 3 테스트4개 파일과 실행 문서를 추가했다. `.venv-baseline/` 제외 규칙도 추가했다. 별도 웹앱이나 학습 시스템은 만들지 않았다.

## 실제 실행한 검증

| 검증 | 결과 |
| --- | --- |
| 전체 pytest | **219 passed, 0 skipped** |
| 기존 Phase 1/2 회귀 | 기존106개 포함 통과 |
| 신규 평가 지표·기존 main 연동 | 34개 통과 |
| 신규 feature/cache·freeze·전처리 | 26개 통과 |
| 신규 manifest/원본/decoder·보호 | 38개 통과 |
| 신규 pipeline/출력/누출·재호출 | 15개 통과 |
| 실제 Phase 2 로더 |625 used /632 split /850 inventory·hash·고정분할 검증 통과 |
| 실제 JPG/MPO/WebP/HEIF/PNG 표본 |각1장, 총5장 대표 RGB/frame0/pixelSHA·`[5,3,224,224]` finite float32 입력 통과 |
| 실제 DINOv2 가중치 forward |**미실행: 가중치 미확보** |

219개 중 모델 테스트는 synthetic/fake 모델로 API·동결·CLS 선택·실패/캐시 계약을 검증한 것이다. 실제 DINOv2 추론 성공을 뜻하지 않는다. 실제 사진의 전처리 검증과 모델 forward도 구분한다.

실행한 자동 테스트:

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
/workspace/scratch/carrier-baseline-venv/bin/python -m pytest tests -q \
  --junitxml=/workspace/scratch/phase3-tests.xml
```

가장 처음214개 통과 후 독립 리뷰에서 같은 Python프로세스의 Torch interop pool 재설정 문제를 발견했다. 재설정을 피하고 실제 pool 값을 기록하도록 수정하고5개 회귀 검사를 추가한 뒤 최종219개 모두 통과했다. 체크포인트 누락/shape 불일치·캐시 변조/순서/설정 변경·Test 유입·실패 중 성공폴더 발행도 차단한다.

## 실행 환경과 다운로드 차단

- Linux x86_64, Python3.12.14, CPU quota4코어, 메모리 limit16GiB. CUDA/MPS/`nvidia-smi` 없음. 새 장치·유료 GPU·RunPod를 생성하지 않았다.
- 별도 `/workspace/scratch/carrier-baseline-venv`에 Torch2.7.1+cpu, Transformers4.51.3, NumPy2.5.4, Pillow12.3.0, pillow-heif1.8.1을 설치했다. 기존 Audit 환경을 변경하지 않았다.
- 최초 sandbox의 network 미허용 후, 정상 proxy 경로에 network 권한을 부여해 재시도했으나 HTTP CONNECT403이었다. 사용자 허용 목록 수정/재시도 지시 뒤에도 같은 경로로 다시 시도했다.
- 실제 CLI는 `facebook/dinov2-base`의 `/api/models/facebook/dinov2-base/revision/main?blobs=True` 요청에서 `ProxyError: Tunnel connection failed: 403 Forbidden`으로 exit1 종료했다.
- 현재 관측된 실행 환경은 HTTP policy `restricted/enforced`, `spec_revision=1`, 사용자 추가 `allowed_hosts=[]`다. 사용자께서 저장했다고 알려준 허용 설정이 현재 실행 중인 정책에는 아직 나타나지 않는다. 저장된 환경설정의 ready 상태는 이 실행 환경의 적용 상태와 구분한다.
- 상속받은 proxy/TLS를 유지했다. 정책 파일 수정·proxy 우회·임의 mirror·랜덤 가중치로 대체하지 않았다. 현재 로컬에서 발견된 safetensors는 단위테스트용 작은 fixture뿐이며 pretrained 모델로 사용하지 않았다.

실제 재시도 명령과 같은 재개 명령은 [실행 방법](phase3_proxy_baseline_usage.md)에 있다. 실행 환경에 `huggingface.co`와 공식 전송 도메인 `cas-bridge.xethub.hf.co` 허용이 적용되거나, 기존 공식 로컬 safetensors snapshot 경로를 제공받으면 이 코드를 그대로 이어 실행할 수 있다. 로컬 파일은 user-supplied 출처와 architecture/weight SHA/완전 로딩을 기록하며 공식 원격 LFS검증과 구분한다.

## 원본·분할 보존과 미측정 항목

고정 Train73/Validation24/Test24 ID와378/119/128장, Phase 2 protocol SHA `51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd`를 유지했다. 모델용 선택은 Train378+Validation119=497장이다. Test는 무결성 SHA 확인 외 임베딩·예측·threshold에 사용하지 않는다. 데이터/라벨/Phase 1/2는 변경하지 않았다.

| 완료 기준 | 현재 상태 |
| --- | --- |
| 고정 manifest/protocol·소스 검증 | 완료 |
| 공통 평가·캐시 구현과 자동 테스트 | 완료 |
| 실제 facebook/dinov2-base 로딩·추론 | 미완료 |
| 실제 CLS497장 캐시 | 미생성 |
| Validation Top-1/mAP/P/R/F1/FPIR/FNIR | 미측정 |
| Validation 선택 threshold·성능CSV | 미생성 |
| 실제 캐시 기반 Head 준비 | 차단: 모델/캐시/실측 필요 |
| Test 임베딩·평가/Head 학습/실제loss·gradient | 미실행 |

실제 추론이 끝나기 전 성공 run 디렉터리·metrics·threshold를 생성하지 않는다. 테스트 임시 산출물을 실제 Baseline 결과로 사용하지 않는다. 데이터 준비의 `proxy_ready=true`는 그대로이며 모델 실행 완료를 의미하지 않는다.

후속 측정에서 Gallery19, known Query76, unknown Query24만 Validation에 사용한다. 임계값은 Validation 식별F1 최대→FPIR 최소→높은 threshold로 고정하며, Test 수치로 조정하지 않는다. Proxy/대부분 같은 게시물·세션의 성능은 실제 공항 물리적 Re-ID 정확도가 아니다. 실제 macOS/MPS 실행·메모리/속도·모델 성능도 아직 검증하지 않았다.
