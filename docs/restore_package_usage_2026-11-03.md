# Phase 2/3 복원 패키지 — 2026-11-03

이 문서는 새 Codex Cloud 환경에서 같은 원본과 고정 분할을 복원하는 방법이다. 원본과 기존 결과를 다시 생성하거나 변경하지 않는다. 패키지별 실제 SHA와 최종 실행 결과는 패키지 폴더의 `SHA256SUMS`, `RESTORE_VERIFICATION.json`에 저장한다.

## 보관 대상

| 파일 | 내용 |
|---|---|
| `carrier-data-2026-11-03.zip` | 원본 850장, source manifest 2개 사본, 초기 판정, Phase 1 전체, Phase 2 r08 입력/결과 전체, r00 테스트 근거 summary, Phase 3 실패·테스트 기록 |
| `carrier-code-2026-11-03.zip` | Git에 반영한 저장소의 코드·테스트·설정·문서 스냅샷. 원본·가중치·실행 환경은 제외 |
| `MyCarrier.repository.bundle` | 동일 코드 커밋과 이전 Git 이력의 오프라인 백업 |
| `SHA256SUMS` | 위 파일과 복원 도구·검증 기록의 SHA-256 |
| `DATA_RESTORE_MANIFEST.json`, `CODE_RESTORE_MANIFEST.json` | ZIP 내부와 같은 파일별 SHA·바이트 수·모드 및 출처 메타데이터 |
| `restore_package.py` | Python 표준 라이브러리만 사용하는 검증·복원 도구. 저장소의 같은 파일 사본 |

데이터 ZIP은 기존 파일 1,138개(487,125,060 bytes)를 담는다. 원본은 174 ID·850장(401,271,709 bytes)이다. C138은 없고 C21/C24는 포함한다. C21의 같은 이름을 가진 다른 Drive 파일은 기존 로컬 별칭을 그대로 보존한다. Phase 1의 174 Contact Sheet 및 r08의 검수 CSV·사용자 확인·MPO 비교·manifest·protocol·training contract·관계 배열·고정 ID 순서를 포함한다.

중간 r01~r07 전체와 재설치 가능한 venv/cache는 필수 복원 범위가 아니다. 누락 파일을 임의로 만들지 않았다. r08 및 r00 테스트 근거, 기존 Git 문서의 진행 기록으로 최종 판정과 근거를 보존한다. 과거 저장소에 이미 추적되던 작은 CSV/그림은 코드 이력에 포함되며 새 Phase 3 실측 결과가 아니다.

## 먼저 장기 보관

현재 Cloud의 `/workspace/restore-packages/2026-11-03/`는 임시 보관 위치다. 환경 종료 전에 두 ZIP과 `SHA256SUMS`, 복원 도구, manifest, 검증 기록, Git bundle을 Mac/PC로 내려받고 개인 Google Drive 또는 외장 디스크에 복사한다. 채팅 다운로드 링크와 같은 Cloud 디스크는 장기 백업이 아니다. 외부 저장소 복사 및 복사본 SHA 확인은 사용자가 완료해야 하며 이번 작업에서 완료로 기록하지 않는다.

같은 폴더에서 Linux는 `sha256sum -c SHA256SUMS`, macOS는 `shasum -a 256 -c SHA256SUMS`를 실행한다. 저장소만 Git에 올려도 원본과 Audit은 복구되지 않으므로 데이터 ZIP을 반드시 보관한다.

큰 파일 전송이 어려우면 `data-parts/`의 25 MiB 조각 19개와 `parts-index.json`을 **모두** 내려받는다. 32 MiB 업로드 제한이 있는 환경에서도 조각별 전송할 수 있다. JSON과 조각은 같은 폴더에 두고 재조립한다.

```bash
python3 restore_package.py join \
  --parts-index data-parts/parts-index.json \
  --output carrier-data-2026-11-03.zip
```

각 조각과 합친 ZIP의 크기·SHA·순서를 확인한다. 조각이 없거나 손상되면 실패한다. 사용자가 보관한 `SHA256SUMS`의 전체 ZIP SHA도 대조한다.

## 새 환경 복원

Python 3.10 이상인 Linux/macOS의 비어 있는 디렉터리에서 복원한다. POSIX 파일 모드를 지원하는 로컬 파일시스템을 사용한다. 필요한 공간은 ZIP/조각 보관 방식에 따라 최소 수 GB를 확보한다. 기존 체크아웃에 덮어쓰기보다 별도 빈 루트를 사용한다.

```bash
sha256sum -c SHA256SUMS
python3 restore_package.py extract \
  --archive carrier-code-2026-11-03.zip --destination /workspace/restored
python3 restore_package.py extract \
  --archive carrier-data-2026-11-03.zip --destination /workspace/restored
python3 restore_package.py verify-tree \
  --archive carrier-code-2026-11-03.zip --destination /workspace/restored
python3 restore_package.py verify-tree \
  --archive carrier-data-2026-11-03.zip --destination /workspace/restored
```

`extract`/`verify`에 `--sha256 <보관한 ZIP SHA>`를 추가할 수도 있다. 도구는 ZIP 안의 모든 항목을 먼저 검증하고 경로 탈출·심볼릭 링크·누락·미선언 파일·기존 다른 파일 덮어쓰기를 거부한다. 같은 SHA의 기존 파일은 수정하지 않는다. 원본 사진은 0444로 복원한다. ZIP 루트 `RESTORE_MANIFEST.json`은 추출하지 않아 두 패키지가 충돌하지 않는다.

복원 후 구조:

```text
/workspace/restored/
  MyCarrier/                     # 실제 코드·문서·테스트
  datasets/carrier-source/       # 850장
  datasets/carrier-source-manifest.json
  datasets/prior_visual_decisions.csv
  carrier-runs/phase1-audit-2026-11-02/
  carrier-runs/phase2-proxy-inputs-2026-11-02-r08/
  carrier-runs/phase2-proxy-results-2026-11-02-r08/
  carrier-runs/phase2-proxy-results-2026-11-02-r00/summary.json
  carrier-runs/phase3-baseline-status-2026-11-03/
```

이전 산출물의 `/workspace/...` 절대 경로는 역사적 기록으로 보존한다. 이동한 환경에서는 CLI의 `--data-root`, `--phase2-dir` 등 경로 인수를 새 루트로 지정한다. 기존 protocol/contract를 경로 치환하거나 재분할하지 않는다.

Git 이력까지 필요하면 스냅샷 ZIP 대신 빈 목적지로 bundle을 복제한다.

```bash
git clone MyCarrier.repository.bundle /workspace/restored/MyCarrier
```

이번 작업은 로컬 `codex/phase2-phase3-restore-20261103` 브랜치에 커밋했다. 원격 push는 전송 대상에 대한 명시적 승인 부족으로 자동 승인 검토가 거부했으며 원격 반영은 완료되지 않았다. 승인 후 push가 완료된 경우에만 원격에서 해당 브랜치를 선택하고 `CODE_RESTORE_MANIFEST.json`의 커밋과 대조한다. 기본 브랜치 병합도 가정하지 않는다. 현재는 bundle 또는 코드 ZIP으로 복원하면 된다. Git bundle은 원본 데이터를 포함하지 않는다.

## 동일 데이터·분할 확인

기존 사용법대로 별도 venv를 만들고 `requirements-baseline.txt` 및 `requirements-dev.txt`를 설치한다. 모델 가중치 다운로드 없이 메타데이터와 원본 SHA를 검증할 수 있다.

```bash
cd /workspace/restored/MyCarrier/dinov2-carrier-baseline
python3 -m venv .venv-baseline
.venv-baseline/bin/python -m pip install -r requirements-baseline.txt -r requirements-dev.txt
.venv-baseline/bin/python - <<'PY'
from pathlib import Path
from baseline_data import load_phase2_dataset
r = Path('/workspace/restored')
d = load_phase2_dataset(
    r / 'carrier-runs/phase2-proxy-results-2026-11-02-r08',
    r / 'datasets/carrier-source')
assert len(d.inventory_rows) == 850
assert len(d.rows) == 625
assert len(d.rows_for('train', 'validation')) == 497
for split, ids, count in [('train', 73, 378), ('validation', 24, 119), ('test', 24, 128)]:
    rows = d.rows_for(split)
    assert len(rows) == count
    assert len({x['target_id'] for x in rows}) == ids
print('850 source hashes / 625 selected / 73-24-24 fixed split: verified')
PY
.venv-baseline/bin/python -m pytest -q
```

위 검증은 Test의 메타데이터 무결성만 확인하며 이미지 추론·모델 평가는 수행하지 않는다.

고정 SHA:

- protocol: `51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd`
- training contract: `98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f`
- `split_dataset.py`: `a014ca5bb742e5ab65fd18efe35195b755ed6d842655d7d9504b843df75cdaa3`

개행 변환으로 `split_dataset.py`를 변경하면 계약 검증이 실패한다. ZIP 또는 Git의 LF를 유지한다. Holdout은 C09/C10과 사진 대기 aux03~05의 5개 예약 상태이며 모든 Proxy 분할에서 제외한 채 유지한다.

## 복원 후 상태와 다음 작업

Phase 2는 저신뢰 Proxy 121 ID·632장 채택, 10장 제외, 208장 보류다. 반복 대표 미사용 7장을 빼고 625장을 고정 분할한다. `proxy_ready=true`이나 `physical_reid_ready=false`, `physical_aux_ready=false`다. 실물 평가와 Proxy를 구분한다.

Phase 3의 실재하는 코드·자동 테스트·실패 기록을 보존했다. 현재 환경의 Hugging Face proxy 403으로 공식 DINOv2 가중치, 실제 CLS cache, Validation 지표·threshold는 없다. 임의 가중치나 가상 결과는 포함하지 않는다. 새 환경에서 공식 다운로드를 허용하고 [Phase 3 실행 방법](phase3_proxy_baseline_usage.md)의 Train+Validation 전용 명령으로 재개한다. Test 평가·Head 학습·RunPod는 이번 작업에서 실행하지 않았다.
