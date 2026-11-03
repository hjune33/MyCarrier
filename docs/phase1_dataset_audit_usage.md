# Phase 1 데이터셋 Audit 사용법

`dinov2-carrier-baseline/audit_dataset.py`는 학습 없이 원본을 읽고 별도 디렉터리에 검사 결과와 검수용 Contact Sheet를 생성한다. 기존 Baseline과 의존성을 분리했으며 torch/transformers를 설치할 필요가 없다.

## 설치와 경로

Python 3.10 이상이 필요하다(이번 검증: Linux x86_64/Python 3.12.14). macOS Apple Silicon 또는 Linux에서 실제 checkout의 `dinov2-carrier-baseline`로 이동한다. Mac에서 설치·실행한 결과는 아직 없으며, GPU/MPS는 이 CPU Audit 도구의 필수 조건이 아니다.

```bash
python3 -m venv .venv-audit
source .venv-audit/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

전체 원본은 Git 밖에 복원한다. 원본은 다음 구조여야 한다.

```text
실제_원본_부모/
  C01/session01/사진.jpg
  C02/session01/사진.webp
  ...
  C15/session01/사진.jpg
  C15/session02/다른사진.jpg
  C21/session01/사진.HEIC
```

임의 기본 경로는 없다. `--data-root` 또는 `CARRIER_DATA_ROOT`가 실제 존재하는 ID 부모 폴더를 가리켜야 한다. 동기화 placeholder도 실제 읽을 수 있어야 하며 symlink 입력은 거부한다. 출력은 원본 외부의 새 디렉터리여야 한다.

현재 클라우드의 복원본과 ID 매핑은 `/workspace/datasets/carrier-source`, `/workspace/datasets/carrier-source-manifest.json`이다. 이는 Drive 원본의 별도 로컬 사본이며 다른 기기에서 자동으로 존재하지 않는다. C21의 동명 HEIC 두 장은 file ID를 이름에 추가했고 manifest의 `name`에 원래 이름을 보존했다. Drive 원본은 변경하지 않았다.

## 전체 검사

```bash
export CARRIER_DATA_ROOT="/실제로/복원한/원본_부모"
export CARRIER_RUN_ROOT="/실제/원본과_저장소_밖/검사결과"
python audit_dataset.py \
  --data-root "$CARRIER_DATA_ROOT" \
  --output-dir "$CARRIER_RUN_ROOT/audit-v1"
```

Drive file ID·원래 이름·상대 경로·크기 매핑 JSON이 있으면 다음 옵션을 추가한다.

```bash
python audit_dataset.py \
  --data-root "$CARRIER_DATA_ROOT" \
  --source-manifest /실제/경로/carrier-source-manifest.json \
  --output-dir "$CARRIER_RUN_ROOT/audit-v2"
```

manifest 형식은 `{ "files": [{ "relative_path": "C01/session01/photo.jpg", "id": "실제_Drive_file_ID", "name": "원래_파일명.jpg", "bytes": 1234, "source_label": "C01", "session": "session01" }] }`이다. 전체 파일과 경로/크기가 일치해야 한다. 파일명만으로 서로 다른 원본을 덮어쓰지 않는다.

기본은 174개 ID(C01~C175, C138 제외), 850개 파일을 모두 요구한다. JPG/JPEG·PNG·WebP·HEIC/HEIF의 대소문자 확장자를 지원하며 HEIC는 pillow-heif가 필요하다. `verify()` 후 재오픈하여 모든 프레임을 전체 디코딩한다. EXIF 방향과 투명 이미지의 고정 흰 배경 RGB 표현을 해시에 반영한다. 애니메이션/다중 프레임과 포맷 불일치는 검토 대상으로 남긴다.

`--expected-ids 0 --expected-images 0`은 작은 소프트웨어 fixture 검사에서만 수량 제한을 해제하는 옵션이다. 실제 데이터에서 일부 파일만 검사하고 전체 검사 완료로 보고하는 데 사용하지 않는다. `--no-contact-sheets`도 명시적 부분 검사 옵션이며 주 Phase 1 실행에는 사용하지 않는다.

## 결과와 종료 상태

| 파일 | 용도 |
| --- | --- |
| `summary.json`, `report.md` | 검사 수량·환경·원본 불변·실패·다음 단계 진입 여부 |
| `inventory.csv` | 전체 파일별 포맷·크기·SHA-256·pixel SHA-256·pHash·상태 |
| `id_summary.csv` | ID별 파일·세션·고유 해시·판정·우선 검토 사유 |
| `duplicate_candidates.csv` | 바이트 동일/디코딩 픽셀 동일/pHash 거리 ≤6 후보 쌍과 교차 ID 여부 |
| `approved_manifest.csv` | 실물/출처 근거를 입력하고 검증 규칙을 통과한 승인 행만 포함 |
| `excluded.csv`, `review_required.csv` | 제외와 미판정을 구분한 전체 행 |
| `review_decisions_template.csv`, `identity_map.csv` | 사람이 수정할 판정 양식과 라벨 종류 매핑 |
| `index.html`, `contact_sheets/*.png`, `contact_index.csv` | 모든 ID의 전체 사진, 실패 placeholder, 셀↔원본 경로/해시 매핑 |
| `ignored_files.csv` | OS 메타데이터·입력 구조 밖 비이미지 등의 처리 기록 |

CSV는 UTF-8 BOM으로 저장해 한글을 보존한다. Contact Sheet는 EXIF 보정 후 비율을 유지한 썸네일이며 학습 입력을 생성하지 않는다. HTML은 로컬 정적 페이지라 네트워크 없이 볼 수 있다. CJK 폰트가 없으면 전체 원래 파일명은 HTML/CSV에서 확인한다.

SHA-256은 바이트 중복, pixel hash는 EXIF/RGB 정규화 후 픽셀 중복을 찾는다. pHash는 ImageHash 4.3.2의 표준 phash(hash_size=8, highfreq_factor=4), 즉 32×32 휘도 DCT-II의 8×8 저주파 64비트 표현이다. 알고리즘과 패키지 버전을 저장한다. 거리 ≤6은 유사 이미지 후보이며 실물 동일성 판정이 아니다. 어떤 후보도 자동 라벨 병합/자동 제외하지 않는다.

- 종료 코드 0: 목록·디코딩 등 요청한 기계적 검사를 마침. 사람 검수 완료를 뜻하지 않는다.
- 종료 코드 2: 원본 부재/빈 데이터/수량 불일치/구조·decoder·손상·원본 변경 등 실패. 가능한 경우 실패 보고서도 남긴다.
- `next_stage_ready=false`: 실물/출처·중복 검수 또는 승인 실물당 고유 사진 수 등 후속 조건이 충족되지 않음. 성공 종료만 확인하고 분할/학습으로 넘어가지 않는다.

## 사람 검수와 재실행

기본은 전부 `review_required`, `label_scope=unknown`이다. C05/C06의 크기 혼합, C15의 기존 ID/세션 관계, C21의 파일명 충돌 등은 우선 검토 사유를 추가한다. 알려진 문제의 파일명이라는 이유만으로 자동 승인/제외하지 않는다. 이전 육안 판정을 재사용하려면 그 파일의 SHA-256에 묶인 판정 CSV를 명시적으로 제공한다.

`review_decisions_template.csv`를 원본 데이터 폴더 밖에 복사해 다음 정보를 채우고 새 출력 디렉터리로 재실행한다.

| 필드 | 의미 |
| --- | --- |
| `relative_path`, `sha256` | 판정 대상의 정확한 경로와 내용. 불일치/없는 행/중복 판정은 거부 |
| `decision` | `approved`, `excluded`, `review_required` |
| `label_scope` | `unknown`, `provisional_listing`, `verified_physical` |
| `listing_id` | 판매 게시물 단위 잠정 라벨. 물리적 실물 ID로 사용하지 않음 |
| `product_model_id` | 제품 모델/SKU 그룹. 같은 모델의 다른 실물 구분에 사용 |
| `physical_instance_id` | 촬영·소유·고유 표식 등 근거로 검증된 물리적 실물 |
| `reviewer`, `reviewed_at`, `evidence` | 검수자·YYYY-MM-DD 날짜·판정의 구체 근거 |
| `provenance` | 승인에는 `verified_real` 필요. 확장자/육안만으로 실사 출처를 확정하지 않음 |
| `duplicates_reviewed` | 중복 후보를 실제 검토한 경우 `yes`, 근거는 evidence에 함께 기록 |

`approved`에는 정상 단일 프레임 디코딩, `verified_physical`, 비어 있지 않은 실물 ID·검수자·날짜·근거, `verified_real` 출처가 모두 필요하다. 같은 제품이나 판매 게시물만 확인된 사진은 주 Re-ID에 승인하지 않는다. 손상/decoder 차단 이미지는 승인할 수 없다. 제외도 검수자·날짜·근거를 요구한다(자동 디코딩 실패 제외는 별도 사유 기록).

```bash
python audit_dataset.py \
  --data-root "$CARRIER_DATA_ROOT" \
  --decisions /실제/검수한/review_decisions.csv \
  --output-dir "$CARRIER_RUN_ROOT/audit-reviewed-v1"
```

이미지 부족·실물 미확인·같은 상품의 다른 실물·중복 불확실성을 각각 기록한다. 어떤 사진이 정상으로 읽힌다는 사실만으로 미검수 ID를 승인하지 않는다. 이 단계에서는 Train/Validation/Test 생성, DINOv2 추론, Head 학습, 최종 Test를 실행하지 않는다.
