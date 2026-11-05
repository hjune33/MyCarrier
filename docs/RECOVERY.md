# 새 Cloud 환경 복구

현재 파일을 검사한 결과와 과거 작업 기록을 구분한다. 기존 결과를 덮어쓰지 않으며 과거 ZIP을 받을 수 없다는 이유로 라벨·분할을 수량과 seed에서 추정하지 않는다. 현재 복구 상태와 실제 실행 결과는 `projects.md` 및 날짜가 있는 복구 보고서를 따른다.

## 검증된 기존 코드 가져오기

2026-11-05에 확인한 기존 복구 브랜치는 `codex/phase2-phase3-restore-20261103`, 고정 commit은 `a0eaaa12b59d0d20296c6738ac9e8a1b2d8de5cf`이다. 기존 작업에 미커밋 파일이 있으면 별도 사본에서 복원하며 브랜치를 강제로 초기화하지 않는다.

```bash
git fetch origin codex/phase2-phase3-restore-20261103
git cat-file -e a0eaaa12b59d0d20296c6738ac9e8a1b2d8de5cf^{commit}
git worktree add /workspace/MyCarrier-existing-code a0eaaa12b59d0d20296c6738ac9e8a1b2d8de5cf
```

이 commit에는 기존 Audit/Review/Split/Baseline 소스·테스트와 ZIP 복원 도구가 있다. 원본 850장·Phase 2 CSV/protocol은 별도 자료이며 코드 checkout만으로 복원되지 않는다. 이번 `scripts/` 자동화와 `AGENTS.md`는 그 이후 작업이므로 현재 복구 작업의 Git commit도 함께 보존한다.

## Drive 원본 복원

연결된 Google Drive 도구로 기존 루트와 하위 폴더를 끝까지 열거하고 원본 파일 메타데이터를 저장한다. 원본을 인증된 파일 참조로 가져온 뒤 실제 로컬 파일로 materialize한다. 반환된 `workspace_path`가 없으면 `file_uri`를 경로로 바꿔 쓰지 않는다. CLI에는 완료된 로컬 staging plan을 전달한다.

### 1단계: 연결 도구에서 다운로드와 durable checkpoint

`scripts/drive_restore_recipe.js`의 `async run(tools, config)`는 도구 오케스트레이션 환경에서 실행한다. Node의 일반 shell 프로세스에는 연결 도구가 없으므로 shell에서 이 파일을 실행하는 것만으로 Drive를 읽을 수 없다. 소스를 도구 런타임에 읽어 `run`을 호출하는 예시는 다음과 같다.

```javascript
const loaded = await tools.exec_command({
  cmd: "cat /workspace/MyCarrier/scripts/drive_restore_recipe.js",
  max_output_tokens: 15000
});
const execute = new Function("tools", "config", loaded.output + "\nreturn run(tools, config);");
// Use a new checkpoint directory for each invocation, or resume the next unused
// sequence number after reading the last durable checkpoint from disk.
let sequence = 0;
const saveJson = async (path, value) => tools.apply_patch(
  "*** Begin Patch\n*** Add File: " + path + "\n" +
  JSON.stringify(value, null, 2).split("\n").map(line => "+" + line).join("\n") +
  "\n*** End Patch"
);
const result = await execute(tools, {
  rootDriveId: "1ahliT3jK5Zlo6y09JAUC4pXM9VfGnPoW",
  concurrency: 20, retries: 2,
  checkpoint: async snapshot => saveJson(
    "/workspace/carrier-runs/recovery-new/connector-checkpoints/" +
      String(sequence++).padStart(4, "0") + ".json", snapshot
  )
});
await saveJson("/workspace/carrier-runs/recovery-new/drive-download-plan.json", {
  files: result.entries
});
// Display counts/status only, never raw authenticated fetch responses.
```

루트 MOV는 다운로드에서 제외한다. 재귀 목록의 **174 ID·175 session·850장·401,271,709바이트**가 모두 맞아야 원본 다운로드를 진행한다. 각 파일은 MIME/Drive ID/원래 이름/크기를 metadata 도구로 먼저 확인한다. raw fetch는 `download_raw_file:true, include_base64:false`를 사용하며 최상위 `file_uri.file_id`의 Sediment 파일만 `download_file`로 materialize한다. signed URL·inline binary/base64는 checkpoint나 보고서에 저장하지 않는다.

callback이 저장한 JSON이 durable 상태다. 오케스트레이터의 `store()`나 채팅 tool output만을 백업으로 취급하지 않는다. 재개할 때는 저장된 checkpoint를 `config.resume`으로 읽고 `config.verifyLocal(entry)` callback이 현재 `workspace_path`의 실제 크기와 SHA를 다시 계산해 `{exists,bytes,sha256}`을 반환해야 한다. 이 callback이 없으면 과거 로컬 경로를 신뢰해 건너뛰지 않는다. 검증된 Drive ID만 재사용하며 개별 파일 재시도는 기본 2회, 동시 실행은 기본 20개·최대 50개다.

동명 파일은 서로 다른 Drive ID·materialized 경로로 보존한다. C21 두 파일을 비롯한 충돌에는 임의 접미사를 붙이지 않는다. `config.exactNamingMap`은 Drive ID→과거의 정확한 상대 경로이며 `namingMapProvenance`가 필요하다. 매핑을 주지 않은 충돌은 `relative_path:null`로 남고 `ready_for_local_plan=false`다. 다운로드 후 아래의 인증된 원본 manifest로만 정확한 이름을 연결할 수 있다.

### 2단계: 로컬 SHA 계산·과거 이름 연결·원본 복사

복구된 과거 source manifest의 고정 SHA는 `32ff7097fb7f22c17d4c3558d9b5a5751f766b05ecf0c13d8ce5ab9b6d13e89e`다. `prepare-plan`은 raw 다운로드의 Drive ID·원래 이름·metadata 크기·실제 바이트 수를 비교하고 로컬 SHA-256을 계산한다. 원본 manifest의 ID 매핑을 이용해 C21의 기존 별칭도 그대로 복원한다. 이 단계는 source manifest의 이름/ID/크기 연결을 인증하며 과거 이미지 SHA와 동일하다는 검증을 대신하지 않는다.

```bash
python scripts/recover_project.py prepare-plan \
  --downloads /workspace/carrier-runs/recovery-2026-11-05/drive-download-plan.json \
  --source-manifest /workspace/scratch/forensic-recovery/carrier-source-manifest.exact.json \
  --expected-manifest-sha256 32ff7097fb7f22c17d4c3558d9b5a5751f766b05ecf0c13d8ce5ab9b6d13e89e \
  --report /workspace/carrier-runs/recovery-2026-11-05/staging-plan.json
```

원본 manifest가 없는 경우에는 충돌 없는 기존 상대 경로만 사용할 수 있다. 중복 경로는 거부한다. `prepare-plan` 출력은 `provider_checksums_verified=false`, `checksum_provenance=local_download`로 표시하며 SHA를 사람이 옮겨 적을 필요가 없다. 아래는 staging plan의 형식 설명이다.

```json
{
  "entries": [{
    "relative_path": "C01/session01/original.jpg",
    "workspace_path": "/workspace/staging/download-001.jpg",
    "drive_id": "verified-provider-file-id",
    "size": 12345,
    "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "checksum_provenance": "local_download"
  }]
}
```

위 항목은 형식 예시이며 실제 데이터가 아니다. SHA-256은 materialize된 실제 바이트에서 계산한다. Drive가 provider MD5를 제공하면 `md5Checksum`에 보존하고 `checksum_provenance=drive_metadata`를 사용한다. provider checksum이 없을 때 로컬 MD5를 provider digest로 표시하지 않는다. SHA-256 또는 MD5 중 적어도 하나가 필요하며 모든 제공된 값은 검사한다. JSON에는 토큰·서명 URL을 저장하지 않는다. 원래의 174개 ID·850개 파일을 기준으로 복원하되 실제 Drive가 달라졌으면 수량을 맞추기 위해 파일을 추가하지 않는다.

```bash
python scripts/recover_project.py restore \
  --plan /workspace/carrier-runs/recovery/staging-plan.json \
  --data-root /workspace/datasets/carrier-source \
  --expected-count 850 --expected-ids 174 \
  --report /workspace/carrier-runs/recovery/source-restored.json
```

이 명령은 경로 이탈·중복 경로/Drive ID·digest/크기 불일치·symlink를 거부한다. 기존 파일은 덮어쓰지 않으며 같은 plan으로 재실행하면 기존 바이트를 다시 검증한다. 새로 복사한 원본은 기본 mode `0444`로 게시한다. 보고서 경로는 새로 지정해야 한다. 파일 형식은 확장자로 집계하며 디코딩 성공 또는 과거 Phase 1과의 동일성을 이 단계에서 주장하지 않는다. `provider_checksums_verified`는 `drive_metadata` provenance와 실제 비교한 provider MD5가 모두 있는 경우에만 true다.

### 역사적 원본 바이트의 독립 검증

과거 Phase 1 `inventory.csv`는 재실행 결과가 기존 SHA **`e2ffe6364aa7d4c43fe60de79591ca440388d2b745c271d19041d69c2bcecda7`**와 정확히 같으면 내부 850개 raw 이미지 SHA도 역사적 기록으로 인증된다. 이 작은 CSV를 코드와 별도로 보존하면 다음 환경에서 contact sheet를 모두 다시 생성하지 않고 원본 바이트를 비교할 수 있다.

```bash
python scripts/recover_project.py inventory \
  --data-root /workspace/datasets/carrier-source \
  --expected-count 850 --expected-ids 174 \
  --historical-inventory recovery/2026-11-05/phase1-authenticated/inventory.csv \
  --historical-inventory-sha256 e2ffe6364aa7d4c43fe60de79591ca440388d2b745c271d19041d69c2bcecda7 \
  --report /workspace/carrier-runs/recovery-next/source-historical-bytes.json
```

`restore`에도 같은 두 옵션을 줄 수 있다. CSV 자체 SHA·중복 없는 전체 경로 소속·각 파일의 크기와 raw SHA가 모두 맞아야 `historical_phase1_byte_identity_verified=true`가 된다. 하나라도 다르면 실패하며 성공 보고서를 발행하지 않는다. 옵션이 없을 때는 false를 유지한다. 이 검증은 이미지 디코딩이나 모델 추론을 하지 않으며 과거 Phase 2 검수 CSV/protocol의 정확한 복원과도 구분한다.

## 과거 Phase 2 연결

```bash
python scripts/recover_project.py verify-phase2 \
  --phase2-dir /workspace/carrier-runs/phase2-proxy-results-2026-11-02-r08 \
  --data-root /workspace/datasets/carrier-source \
  --report /workspace/carrier-runs/recovery/phase2-gate.json
```

고정된 protocol·contract·review inventory의 SHA-256이 모두 일치해야 기존 `baseline_data.py`가 원본·검수 CSV·manifest·역할·관계 계약을 검증한다. `phase3_ready=false` 또는 종료 코드 2이면 과거 r08 Baseline을 실행하지 않는다. 누락된 항목을 근거에 따라 재구축한 새 버전은 아래의 명시적 recovery contract 경로를 사용해야 하며 과거 r08 복원으로 표시하지 않는다. 이 도구에는 합성 라벨이나 임의 분할 생성 기능이 없다.

### 누락 항목만 재구축한 새 버전의 명시적 계약

과거 파일의 정확한 바이트를 회수할 수 없고 사용자 승인 기록은 회수한 경우, 해당 기록을 재연한 결과는 **새 protocol 버전**이다. `proxy_baseline.py --recovery-contract PATH`로만 명시적으로 선택한다. 이 옵션이 없으면 과거 r08의 기본 SHA pin은 그대로 유지된다. recovery contract에는 다음 항목이 필요하다.

```json
{
  "schema": "mycarrier-recovery-contract-v1",
  "source_manifest_path": "../carrier-source-manifest.exact.json",
  "source_manifest_sha256": "32ff7097fb7f22c17d4c3558d9b5a5751f766b05ecf0c13d8ce5ab9b6d13e89e",
  "historical_protocol_sha256": "51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd",
  "model_input_splits": ["train", "validation"],
  "expected_protocol_sha256": "NEW_PROTOCOL_SHA256",
  "expected_contract_sha256": "NEW_TRAINING_CONTRACT_SHA256",
  "expected_inventory_sha256": "NEW_REVIEW_INVENTORY_SHA256",
  "reconstruction_proof_path": "recovery_provenance.json",
  "reconstruction_proof_sha256": "ACTUAL_PROOF_SHA256"
}
```

대문자 값은 형식 설명이며 실제 값은 완성된 파일에서 계산한 64자리 digest여야 한다. 상대 경로는 contract 파일의 부모에서 해석한다. 필요하면 CLI의 `--recovery-contract-sha256`으로 contract 문서 자체의 독립 기록 SHA도 검사한다.

proof의 schema는 `carrier-phase2-recovery-v1`이며 `source_map_historical_sha_verified`, `human_decisions_replayed`, `no_unrecorded_human_approval`은 true, `historical_manifest_byte_equality_verified`는 false여야 한다. proof는 정확한 source map SHA, `reconstructed_file_sha256`의 새 protocol/contract/inventory 3개 SHA, `current_review_inputs_sha256`의 검수 CSV 6개 SHA를 연결해야 한다. 원본 850개 경로·Drive ID·이름·크기·세션이 과거 source map과 일치하는지 검사하고 기존 loader가 실제 이미지 SHA와 manifest/관계 계약을 검증한다. 고정 73/24/24 ID와 모델 입력 Train378+Validation119는 유지한다.

캐시·실행 설정·지표에는 `dataset_identity=reconstructed_recovery_version`, `historical_manifest_byte_equality_verified=false`를 저장한다. 복구 이전과 동일한 실험 조건으로 추정하거나 새 결과를 과거 manifest의 정확한 복원으로 보고하지 않는다. Test 입력을 recovery contract로 추가할 수 없다.

Phase 3는 검증된 가중치와 기존 `proxy_baseline.py`를 사용한다. 검증 후 새 출력 경로를 정하고 Train+Validation 497장만 처리한다. Test 추론·평가와 Head 학습은 별도 사용자 지시 전까지 실행하지 않는다.

## checkpoint와 독립 백업

```bash
python scripts/recover_project.py backup \
  --include /workspace/carrier-runs/recovery \
  --output /workspace/checkpoints/mycarrier-recovery-20261105.zip \
  --report /workspace/checkpoints/mycarrier-recovery-20261105.json
```

코드와 지정한 메타데이터의 파일별 SHA, ZIP CRC와 전체 SHA를 검사한다. 원본·모델은 기본 제외하며 꼭 필요하면 `--include-raw-model`과 해당 외부 폴더의 `--include`를 지정한다. 기존 실험의 결과 이미지와 CSV는 보존한다. `train_relations.npz`와 `training_contract.json`이 SHA로 참조하는 16MiB 이하 `.npy/.npz` 메타데이터도 보존하며 무관한 CLS 캐시는 제외한다. `.git`, 비밀 파일·키·환경 파일·가상환경은 포함하지 않는다.

로컬 checkpoint는 `external_backup_verified=false`다. 외부 저장소로의 사용자 승인된 복사와 readback을 확인한 뒤 별도 위치·파일 ID/버전·해시를 기록한다. 검증된 별도 복사본이 준비될 때까지 원래 작업과 원본 데이터를 삭제하지 않는다.

```bash
python -m unittest discover -s scripts/tests -v
node scripts/tests/test_drive_restore_recipe.js
```
