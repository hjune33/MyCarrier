# Phase 4 Head 학습·검증 실행 방법

이 문서는 실제 실행한 Phase 4 Head 비교를 같은 조건으로 재개하는 방법이다. [실제 결과](phase4_head_results_2026-11-05.md)와 [고정된 Test 후보](../experiments/phase4-head-2026-11-05/test-candidate-lock.json)를 먼저 확인한다. Test 평가 명령은 제공하지 않으며, 별도 사용자 지시 전에는 실행하지 않는다.

## 입력과 현재 실행 환경

- 코드: `/workspace/MyCarrier/dinov2-carrier-baseline/head_study.py`, `head_training.py`와 기존 `proxy_baseline.py`, `retrieval_metrics.py`.
- 검증된 환경: `/workspace/scratch/carrier-baseline-venv/bin/python`, Python 3.12.14 / Torch 2.7.1+cpu / Transformers 4.51.3 / NumPy 2.5.4 / Pillow 12.3.0. 현재 CPU 4 threads에서 검증했다. RunPod 등 외부 자원을 생성하지 않는다.
- 기존 원본: `/workspace/datasets/carrier-source`. 원본 복원이 필요하면 [복원 절차](RECOVERY.md)를 따른다.
- 현재 Phase 2 메타데이터: `/workspace/MyCarrier/recovery/2026-11-05/phase2-replay-v1/phase2`.
- 명시적 복구 계약: `/workspace/MyCarrier/recovery/2026-11-05/recovery-contract.json`, SHA-256 `e4037d8ef3c1d5420b43154eeed877f24ea2c7515260442e7d009e42023a71cd`.
- 동결 CLS 캐시: `/workspace/carrier-runs/recovery-2026-11-05/phase3-cls-train-validation-v1`의 `metadata.json`, `index.csv`, `embeddings.npz`.
- 비교 Baseline: `/workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1`.

캐시는 raw/L2 CLS `[497,768]`과 Train 378장·Validation 119장만 포함한다. 학습 입력은 이 중 `split=train`, `role=train`인 378장의 **normalized CLS**다. 새 이미지·AI 이미지·일반 이미지 증강을 만들지 않는다. Head 입력에 Validation/Test 행을 섞지 않는다.

runner는 원래 loader로 원본·분할·검수 계약을 검증하고, 캐시 index/array/metadata SHA·행 순서·모델 revision/weight SHA·전처리·코드·라이브러리 버전을 Phase 3 기록과 대조한다. 원래 캐시가 없으면 새 Backbone 추론으로 조용히 대체하지 않고 실패한다. 원본 캐시와 공통 평가 함수로 Baseline 지표가 오차 `1e-10` 이내 재현되는지 검사한 후 학습한다. 환경·전처리가 달라졌다면 hash 검사를 끄지 말고 원인을 확인해야 한다. 전처리를 변경할 경우에는 Baseline과 CLS부터 새 버전으로 측정한다.

## 12개 실제 학습을 재현하는 CLI

저장소 루트에서 다음 명령을 사용한다. 아래 입력과 학습 인자는 이번 실제 실행과 동일하다.

```bash
cd /workspace/MyCarrier
/workspace/scratch/carrier-baseline-venv/bin/python \
  dinov2-carrier-baseline/head_study.py \
  --phase2-dir /workspace/MyCarrier/recovery/2026-11-05/phase2-replay-v1/phase2 \
  --data-root /workspace/datasets/carrier-source \
  --recovery-contract /workspace/MyCarrier/recovery/2026-11-05/recovery-contract.json \
  --recovery-contract-sha256 e4037d8ef3c1d5420b43154eeed877f24ea2c7515260442e7d009e42023a71cd \
  --cache-dir /workspace/carrier-runs/recovery-2026-11-05/phase3-cls-train-validation-v1 \
  --baseline-dir /workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1 \
  --output-dir /workspace/carrier-runs/phase4-head-2026-11-05/study-v1 \
  --device cpu --threads 4 --epochs 100
```

`study-v1`은 이미 완료된 결과가 있으므로 위 경로로 다시 실행하면 거부한다. 재현 실행에서는 `--output-dir`만 아직 없는 새 버전 경로로 바꾸고 기존 결과를 남긴다. 출력은 원본·Phase 2·캐시·Baseline과 겹칠 수 없다. 중단된 실행은 이름에 `incomplete`가 들어간 임시 폴더와 `failure.json`으로 구분하며 정상 완료로 표시하지 않는다.

기본 비교는 Linear `768→128` / MLP `768→256→ReLU→128` × SupCon / batch-hard Triplet × seed 42/43/44다. 모든 학습에서 AdamW learning rate `0.001`, weight decay `0.0001`, P=16/K=2, epoch당 12 batch, SupCon temperature `0.07`, Triplet cosine margin `0.2`를 사용한다. 각 batch의 동일 ID 두 view는 서로 다른 원본 파일이며, 캐시 벡터를 복제해 Positive를 만들지 않는다.

Validation은 epoch 0과 매 5 epoch 및 마지막 epoch에서 측정한다. epoch 0은 random projection 대조군으로만 기록한다. 실제 학습 checkpoint는 mAP → Top-1 → 식별 F1 → 낮은 FPIR → 이른 epoch 순으로 고른다. 세 seed의 checkpoint mAP 평균으로 모델군을 고르고 그 안의 Validation 최선 seed를 고른다. threshold는 각 모델에서 Validation 식별 F1 최대 → FPIR 최소 → 높은 threshold 규칙으로 결정한다. 이 기준을 Test를 본 뒤 바꾸지 않는다.

SupCon의 불확실 쌍은 Positive와 분모에서 모두 제거하고, Triplet은 mining 전에 제거한다. 유효 Positive/Negative가 없는 anchor는 평균에서 빼고 유효 anchor가 0인 batch는 backward·optimizer·scheduler를 건너뛴다. 최종 학습 성공에는 실제 optimizer update, nonzero Head gradient, 선택 Head 상태 변경과 입력 CLS 불변 확인이 필요하다.

## 저장물과 재로딩

실제 완료 폴더는 `/workspace/carrier-runs/phase4-head-2026-11-05/study-v1`이다.

| 경로 | 용도 |
| --- | --- |
| `study_config.json`, `baseline_reproduction.json` | 데이터·캐시·코드·모델 hash, 하이퍼파라미터, Baseline 재현 증거 |
| `summary.json`, `trials.csv`, `families.csv` | 12개 실제 학습과 3-seed 통계·선택 결과 |
| `<architecture>-<loss>-seed<seed>/head.safetensors` | 각 학습의 선택 checkpoint, pickle 사용 안 함 |
| 각 trial의 `config.json`, `history.json`, `training_counters.json` | 선택 epoch, 학습 loss/Validation 이력과 실제 update/gradient 증거 |
| 각 trial의 `metrics.json`, `threshold.json`, `ranking_results.csv` 등 | 모델별 Validation 지표·threshold·검색 결과·실패 사례 |
| `selected/` | 고정한 대표 Head와 동일한 결과 사본 |
| `selected/embeddings.npz`, `index.csv`, `projection_binding.json` | 선택 Head의 `[497,128]` projection과 원래 행 매핑·hash |
| `selected/checkpoint_roundtrip.json` | 저장된 safetensors를 새 Head에 다시 로딩해 배열·지표 재현 검증 |
| `artifact_hashes.json` | 결과 파일별 SHA-256 |

선택 가중치 SHA-256은 `18549f53ec4de43eedf42f1f8df91458eaf2b9c9d2838fdf1af4d04c939754da`다. `config.json`에도 같은 digest가 있으며 `load_saved_head`는 실제 파일 SHA를 확인한 뒤 정확한 architecture/dimension으로 읽는다. 학습된 Head만 포함하며 DINOv2 Backbone 가중치는 바꾸거나 합쳐 저장하지 않았다.

다음 예제는 기존 검증된 CLS를 다시 읽어 **Validation만** 공통 평가 함수로 재측정한다. 학습·이미지 추론·파일 출력은 하지 않는다.

```python
import sys
from pathlib import Path
sys.path.insert(0, "/workspace/MyCarrier/dinov2-carrier-baseline")
from head_study import (
    parse_args, load_study_inputs, load_saved_head,
    evaluate_head, evaluation_metrics,
)

args = parse_args([
    "--phase2-dir", "/workspace/MyCarrier/recovery/2026-11-05/phase2-replay-v1/phase2",
    "--data-root", "/workspace/datasets/carrier-source",
    "--recovery-contract", "/workspace/MyCarrier/recovery/2026-11-05/recovery-contract.json",
    "--recovery-contract-sha256", "e4037d8ef3c1d5420b43154eeed877f24ea2c7515260442e7d009e42023a71cd",
    "--cache-dir", "/workspace/carrier-runs/recovery-2026-11-05/phase3-cls-train-validation-v1",
    "--baseline-dir", "/workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1",
    "--output-dir", "/workspace/carrier-runs/phase4-verify-no-write",
])
dataset, identity, cache, baseline, train_rows, validation_rows = load_study_inputs(args)
head = load_saved_head(
    Path("/workspace/carrier-runs/phase4-head-2026-11-05/study-v1/selected"), "cpu"
)
evaluation, projected = evaluate_head(dataset, cache, head, "cpu")
print(evaluation_metrics(evaluation))
```

`load_study_inputs`는 메타데이터에 있는 Test 행의 무결성을 확인할 수 있지만 Test 이미지를 모델에 입력하지 않는다. 실제 원본·Phase 2 근거·기존 CLS·Head 파일이 필요하며, 과거 채팅의 ZIP 링크를 열 수 있어야 한다고 가정하지 않는다.

## Hard Negative 후보와 다음 단계

`/workspace/carrier-runs/phase4-head-2026-11-05/hard-negative-top30`에 Train의 허용된 다른 ID 쌍 30개를 저장했다. 기존 라벨은 바뀌지 않았고, 사용자 검증 전 확정 Hard Negative로 재학습에 넣지 않는다. 후보를 다시 계산할 때도 Train 378행만 extractor에 전달한다.

Test 단계에서는 [test-candidate-lock.json](../experiments/phase4-head-2026-11-05/test-candidate-lock.json)의 checkpoint·전처리·분할·threshold를 먼저 확인한다. 이번 선택 threshold는 `0.3986330161015996`이며 Test를 보고 재선택하지 않는다. 실제 Test 실행은 현재 사용자 지시에 따라 보류한다.

## 검증과 백업

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
/workspace/scratch/carrier-baseline-venv/bin/python -m pytest tests -q
```

이 비교의 집중 테스트는 `tests/test_head_training.py`와 `tests/test_head_study.py`다. 불확실 쌍의 분모/mining 제외, gradient, 무효 batch skip, Train/Validation/Test 혼입 거부, seed 선택과 안전한 checkpoint 재로딩을 검사한다. 독립 검증에서는 CSV 지표와 모든 checkpoint/hash도 재계산했다.

작은 지표·설정·후보 JSON/CSV는 `experiments/phase4-head-2026-11-05`에 보존하고 원본·CLS·Head 가중치는 Git 밖에 둔다. 실제 보관 위치와 hash는 [모델 보관 기록](../experiments/phase4-head-2026-11-05/artifact-storage.json)을 참조한다. 같은 Cloud의 ZIP을 외부 백업으로 취급하지 않으며 독립 저장소의 readback 확인 전에는 `external_backup_verified=false`를 유지한다. 이번에 GitHub Push·새 외부 업로드·readback은 수행하지 않았다.
