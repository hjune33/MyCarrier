# Phase 5 고정 Test 실행과 결과 재사용

2026-11-07 사용자 요청으로 최종 Test 비교를 승인받았다. Phase 4의
`test-candidate-lock.json`은 당시 Test 미실행 상태를 기록한 원본이므로 수정하지 않는다.
최신 상태는 Phase 5 보고서와 별도 실행 ledger를 따른다.

## 외부 백업

`scripts/backup_locked_candidate.py prepare`는 선택 Head 가중치·설정·Threshold,
Test 후보 잠금 파일, Baseline Threshold의 **5개 파일**과 SHA manifest만 묶는다.
원본·복구 메타데이터 전체·다른 후보 모델은 이 백업에 포함하지 않는다.

```bash
python scripts/backup_locked_candidate.py prepare \
  --repo /workspace/MyCarrier \
  --selected /workspace/carrier-runs/phase4-head-2026-11-05/study-v1/selected \
  --baseline /workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1 \
  --archive /workspace/checkpoints/새로운-후보백업.zip \
  --output /workspace/checkpoints/새로운-후보백업-package.json
```

인증된 저장소 connector로 사용자 소유의 비공유 Drive 폴더에 업로드한다.
업로드 파일의 metadata를 확인한 뒤 raw fetch로 **실제 원격 파일을 다시 다운로드**한다.
같은 로컬 ZIP을 재검사하는 것만으로 외부 백업 완료로 표시하지 않는다.

```bash
python scripts/backup_locked_candidate.py verify \
  --package /workspace/checkpoints/새로운-후보백업-package.json \
  --readback /실제로/다운로드한/후보백업.zip \
  --external-file-id 실제-Drive-file-ID \
  --location 실제-Drive-file-URL \
  --output /새로운/외부백업검증.json
```

명령의 출력 파일은 기존 파일을 덮어쓰지 않는다. SHA/CRC 검증 실패는 실패로 남긴다.
검증 receipt의 `readback_local_path`는 다음 환경에서 실제로 복원한 파일 경로로
다시 작성·검증해야 한다. 과거 환경 경로가 존재한다고 가정하지 않는다.

## 실제 한 번 실행한 명령

아래 명령은 실행 이력이다. **완료된 Test를 재실행하기 위한 다음 명령이 아니다.**
재개할 때에는 저장 CSV·NPZ·보고서를 복원하고 SHA를 확인한다.

```bash
/workspace/scratch/carrier-baseline-venv/bin/python dinov2-carrier-baseline/locked_test.py \
  --phase2-dir /workspace/MyCarrier/recovery/2026-11-05/phase2-replay-v1/phase2 \
  --data-root /workspace/datasets/carrier-source \
  --recovery-contract /workspace/MyCarrier/recovery/2026-11-05/recovery-contract.json \
  --recovery-contract-sha256 e4037d8ef3c1d5420b43154eeed877f24ea2c7515260442e7d009e42023a71cd \
  --cache-dir /workspace/carrier-runs/recovery-2026-11-05/phase3-cls-train-validation-v1 \
  --baseline-dir /workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1 \
  --selected-dir /workspace/carrier-runs/phase4-head-2026-11-05/study-v1/selected \
  --candidate-lock /workspace/MyCarrier/experiments/phase4-head-2026-11-05/test-candidate-lock.json \
  --backup-receipt /workspace/carrier-runs/phase5-test-2026-11-07/external-backup-verification.json \
  --output-dir /workspace/carrier-runs/phase5-test-2026-11-07/test-v1 \
  --authorized-final-test
```

`locked_test.py`는 Threshold나 Head를 학습하지 않는다. 공유 코드 6개, 기존 CLS,
전체 원본·분할·선택 모델·전처리·라이브러리 버전·외부 readback을 검증한다.
원래 cache 위치에 연결된 `.locked-test-907c9757af4f280bfcbc5af8.json`을 `O_EXCL`로
생성한 후 Test를 시작한다. 출력 경로를 바꿔도 기존 ledger가 있으면 실행을 거부한다.
실행 중 실패해도 ledger와 부분 결과를 보존하고 자동 재시도하지 않는다.
이 파일이나 완료 marker를 삭제해 재평가하지 않는다. 새 환경에도 ledger를 복원한다.
이 로컬 guard는 외부 영구 저장소의 전역 잠금 서비스는 아니므로 환경 간 연속성 기록도 필요하다.

같은 CPU float32 Backbone에서 추출한 Test CLS 128개를 두 모델이 공유한다.
고정 Gallery/Query, 동점 ID 정렬, Validation에서 선택한 모델별 Threshold를 적용한다.
공통 `rank_embeddings`와 `open_set_metrics`를 사용하며 Validation threshold 선택 함수는
호출하지 않는다. 학습·Threshold sweep·augmentation 명령은 제공하지 않는다.

## 저장된 결과만 분석

```bash
/workspace/scratch/carrier-baseline-venv/bin/python scripts/analyze_locked_test_errors.py \
  --data-root /workspace/datasets/carrier-source \
  --phase2-dir /workspace/MyCarrier/recovery/2026-11-05/phase2-replay-v1/phase2 \
  --test-dir /workspace/carrier-runs/phase5-test-2026-11-07/test-v1 \
  --output-dir /workspace/carrier-runs/phase5-test-2026-11-07/새로운-오류분석
```

완료된 Test의 artifact SHA를 먼저 확인하고 CSV 점수에서 지표를 재계산한다.
새 모델 추론·학습·Threshold 선택은 하지 않는다. 원본과 실제 중앙 crop을 시각화한
분석 이미지는 Git 밖에 보존한다. 기존 출력 폴더는 덮어쓰지 않는다.
