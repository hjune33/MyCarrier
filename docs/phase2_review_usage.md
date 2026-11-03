# Phase 2 검수·분할 사용법

Phase 1의 원본·CSV·PNG를 보존하면서 사람의 검수 입력을 별도 버전으로 적용한다. 새 웹앱이나 모델은 없다. 기존 Audit용 가상환경과 의존성을 사용한다. 이 도구가 실물 동일성·출처·AI 여부를 자동 판별하지는 않는다.

## 실행 순서

실제 클라우드 입력은 다음과 같다. 다른 기기에서는 해당 자료를 복원한 실제 경로를 사용한다.

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
export CARRIER_DATA_ROOT=/workspace/datasets/carrier-source
export CARRIER_AUDIT_ROOT=/workspace/carrier-runs/phase1-audit-2026-11-02

/workspace/scratch/carrier-audit-venv/bin/python review_dataset.py prepare \
  --audit-dir "$CARRIER_AUDIT_ROOT" --data-root "$CARRIER_DATA_ROOT" \
  --output-dir /workspace/carrier-runs/phase2-next-inputs
```

`prepare`는 미판정 양식과 기존 시트를 연결한 `index.html`, MPO 프레임 비교 PNG를 만든다. 프레임 0과 해시가 제시돼 있어도 승인한 것이 아니다. 출력은 기존 디렉터리를 덮어쓰지 않으며 원본·Phase 1 내부 출력도 거부한다.

검수 CSV를 실제 사람이 작성한 뒤 새 결과 디렉터리로 컴파일한다. 변경 이력을 보존하려면 검수 입력 폴더도 버전별 복사본을 사용한다.

```bash
/workspace/scratch/carrier-audit-venv/bin/python review_dataset.py compile \
  --audit-dir "$CARRIER_AUDIT_ROOT" --data-root "$CARRIER_DATA_ROOT" \
  --reviews-dir /workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r08 \
  --output-dir /workspace/carrier-runs/phase2-next-results
```

미판정 입력 그대로의 컴파일은 차단 사유를 보고하기 위한 정상 작업이다. 종료 코드 0은 `proxy_ready=true`를 뜻하지 않는다. 원본 부재·SHA/구성 변경·잘못된 입력·모순 관계는 비정상 종료한다. 사람이 입력하지 않은 검수자·근거를 만들어 통과시키지 않는다.

현재 확정 입력/결과는 `phase2-proxy-inputs-2026-11-02-r08` / `phase2-proxy-results-2026-11-02-r08`다. 후보121 ID의 라벨·사진 기술 판정을 반영해 Proxy632장 채택, 제외10장·보류208장이다. 반복 대표 미사용7장을 제외한625장을 분할했고 `proxy_ready=true`다. [최종 결과](phase2_proxy_dataset_final_2026-11-02.md)를 기준으로 한다. 이전 승인 전r00과 `phase2-five-*` 입력/결과는 보존했다. 위 `prepare` 예시는 새 양식을 만들 때 사용한다. 기존 판정을 이어가려면 현재 입력 폴더를 새 버전으로 복사해 수정하고 `--reviews-dir`에 그 경로를 지정한다. 기존 결과 폴더를 출력 경로로 재사용하지 않는다.

## 입력 CSV

| 파일 | 사람이 입력할 것 |
| --- | --- |
| `id_reviews.csv` | ID별 묶음의 판정, 잠정/실물 라벨, 제품·출처 그룹, 신뢰도와 검수 근거 |
| `image_reviews.csv` | 이미지별 제외·보류·세부 라벨. 빈 판정은 ID 판정을 상속 |
| `pair_reviews.csv` | 후보 12쌍 및 추가 관계의 실물·제품·출처·반복 뷰 판정 |
| `frame_reviews.csv` | MPO 22개 대표 프레임 검수. `pending`을 확인 후에만 `approved`로 변경 |
| `holdouts.csv` | 캐리어 5개와 기존 C-ID·영상·제품·출처의 예약 매핑, 미촬영 ID 구분 |
| `evaluation_reviews.csv` | 불확실 라벨의 점수 확인 전 `retain`/`hold` 선택 |
| `review_context.json` | Phase 1/ID 구성 해시. 사람이 편집하지 않음 |

CSV는 UTF-8 BOM이며 스프레드시트/텍스트 편집기로 수정할 수 있다. 경로·SHA·membership 해시·헤더를 임의 변경하지 않는다. 새 파일이나 변경된 원본은 기존 일괄 승인을 상속하지 않는다.

### ID 판정과 이미지 제외

`review_state`는 `verified_physical`, `provisional_listing`, `review_required`, `excluded` 중 하나다. 기본은 미판정이다. ID 판정은 ID 내 `(relative_path, sha256)` 전체 목록에 연결한다. 이미지 판정으로 다른 제품/크기별 Proxy를 나누거나 일부만 제외할 수 있다. 명시적 이미지 override에는 필요한 검수 필드를 함께 입력한다.

채택·제외 판정에는 실제 `reviewer`, YYYY-MM-DD `reviewed_at`, 구체적 `evidence`가 필요하다. 기존 제외 2장은 ID 일괄 채택으로 되살아나지 않는다. Phase 1 사유는 `audit_reason`으로 보존한다.

Proxy 채택에는 다음을 입력한다.

- `proxy_label_id`: 실제 검수자가 정한 잠정 묶음 ID. 출력에서는 `proxy:` 접두사가 붙는다.
- `source_type`: 확인한 실제 출처 유형 `marketplace`, `catalog`, `own_capture`, `video_crop`. 유형을 모르면 저신뢰 `provisional_listing` + `folder_reviewed` + `reviewed_photo` 조합에서만 명시적 `unknown`을 허용한다. 시각적 제안이나 실사라는 확인만으로 출처 플랫폼/촬영 경로를 만들어 채우지 않는다. 빈 값·임의 유형과 엄격한 실물/출처 검증의 `unknown`은 허용하지 않는다.
- `evidence_tier=folder_reviewed`: URL 없이 묶음 일관성을 검수한 저신뢰 Proxy. `provenance=reviewed_photo`로 기록하며 `verified_real`을 주장하지 않는다.
- `evidence_tier=source_verified`: 원 게시물/페이지/수집 기록을 확인한 경우. `source_ref`에 근거 위치를 기록한다.
- `ai_status=reviewed_no_ai`: 사람이 출처·사진을 검토한 경우에만 지정한다. `unknown`/`confirmed_ai`는 채택하지 않는다. 이 필드는 자동 AI 판별 결과가 아니다.
- `product_model_id`, `listing_id`, `source_group_id`: 실제 확인한 관계에만 입력한다. 모르는 게시물 ID를 Cxx 이름으로 지어내거나 같은 색상/플랫폼을 그룹 ID로 쓰지 않는다.

Proxy에는 검증된 `physical_instance_id`를 기입하지 않는다. `verified_physical`은 별도의 실물 근거와 `source_verified`·`verified_real`을 요구한다. 독립 세션은 명시적 `capture_session_id`와 `independent_session_verified=yes` 및 검수 근거로만 기록한다. `session01/session02`라는 폴더명만으로 확인 처리하지 않는다.

사용자가 현재 원본 850장 전체의 실사·AI 미사용을 확인했으므로 새 검수 입력에는 그 근거를 `reviewed_no_ai`로 기록했다. 동일한 확인을 다시 요구하거나 AI 여부만으로 차단하지 않는다. 이 사실은 묶음별 Proxy 승인이나 물리적 동일성 승인이 아니다. 원본 inventory SHA와 사용자 확인 원문은 `user_confirmations.json`에 연결했다.

### 관계 판정

양쪽 경로와 SHA에 연결된 행을 사용한다. pHash 후보 밖의 관계도 행을 추가해 기록할 수 있다.

| 필드 | 값 |
| --- | --- |
| `identity_relation` | `unreviewed`, `confirmed_same`, `confirmed_distinct`, `possible_same` |
| `product_relation` | `same`, `different`, `unknown` |
| `source_relation` | `same`, `different`, `unknown` |
| `image_relation` | `unreviewed`, `repeated`, `different_view`, `not_duplicate` |

제품과 실물은 별개다. 같은 제품의 확인된 다른 실물은 Hard Negative다. `possible_same`만 불확실 쌍으로 제외하고, 제품/누출 그룹 전체를 mask로 사용하지 않는다. `A?B`, `B?C`는 `A?C`를 뜻하지 않는다. `confirmed_same` alias에 대해서만 관계를 전파하며 상이 실물 판정과 충돌하면 실패한다. pHash 후보의 제품 관계만 입력해서 사진 중복 검수를 완료 처리할 수 없다. 채택된 다른 target 사이의 직접 비교는 실물 관계도 판정해야 하며, 미판정이면 readiness를 차단한다.

`repeated`는 동일하거나 사실상 반복된 사진에만 사용한다. 의미 있는 시점·가림·표현 차이는 `different_view`로 유지한다. 대표화 후 한 장만 남은 라벨은 positive pair나 등록/Query를 복제해 만들지 않는다.

### 평가 선택과 예약

불확실 경쟁 라벨은 기본적으로 주 평가에서 보류한다. 대표를 유지하려면 `evaluation_reviews.csv`에 실제 `target_id`(예: `proxy:` 접두사를 포함한 출력 ID), `retain`과 검수 근거를 기록한다. 남은 후보/known/unknown에 불확실 쌍이 있으면 실패한다. 보류는 Positive 병합을 뜻하지 않는다. 모델 결과를 보기 전에 입력을 확정하고 해시를 보존한다.

`prepare`는 aux01~aux05의 미승인 자리 표시자를 만든다. 현재 사용자 확인에 따라 aux01=C09(7장), aux02=C10(3장), aux03~aux05=아직 사진 없는 별도 실물로 예약했다. 다섯 실물과 확인된 연결 그룹은 Proxy Train/Validation/Test에서 제외한다.

- 기존 자료가 있으면 `source_state=existing`으로 하고 실제 `source_labels`를 세미콜론으로 연결한다. 알고 있는 영상·제품·출처 매핑만 기록한다. 존재하지 않는 C-ID는 거부한다.
- 사진이 없으면 `source_state=awaiting_photos`, 빈 `source_labels`, `capture_status=pending`을 사용한다. 가상의 원본 폴더나 이미지를 만들지 않는다.
- 두 경우 모두 실제 검수자·날짜·예약 근거와 `reservation_status=reserved`가 필요하다. 세 미촬영 실물의 예약 ID는 후속 촬영 때 유지하고, 기존 자료가 생기면 매핑을 검수해 새 프로토콜 버전으로 컴파일한다.

다섯 예약을 완료하면 추가 촬영 대기가 Proxy readiness를 막지 않는다. `capture_status=complete` 체크만으로 독립 촬영 검증을 통과시키지는 않는다. 과거 `source_state` 열 없는 CSV는 `existing`으로 읽고 원본을 고치지 않는다. 과거 3개 예약만으로는 현재의 5개 예약 조건을 충족하지 못한다.

### 현재 검수 초안 이어가기

전체 174개 시트를 육안 검토한 기존 초안은 `phase2-five-results-2026-11-02/visual_drafts/index.md`에 보존했다. 현재 우선 후보121 ID·633장은 새 입력의 `review_batches/index.md`에서 18/17/17/17/17/17/18개씩 확인한다. 각 정적 HTML은 기존 Contact Sheet를 재사용한다. 제안 상태·출처 유형은 채택 판정이 아니다. 과거 초안의 AI 미확정 표현은 현재 사용자 실사·AI 미사용 확인으로 해소됐다.

다중 대상9장 제외와 C15 세션 동일성, C170/C171의 같은 모델·서로 다른 실물 관계를 유지했다. C15 동일성 확인도 출처 검증/실물 라벨 승인으로 승격하지 않았다. 과거의 초안만 작성하라는 답변과 새 실사·AI 미사용 확인을 모두 보존한다. 사용자가 각 묶음의 라벨 혼합 여부를 확인한 뒤에만 저신뢰 Proxy로 승인한다. 첫 묶음은 시트를 표시한 뒤 사용자 “모두 혼합없음, Proxy 승인”을 받아 반영했다. 남은5~7묶음도 사용자 일괄 승인으로 반영해 후보121 ID의 라벨 검수는 완료했다. C40/C46 추가 반복 후보2쌍은 기존 pair_reviews.csv에 미판정으로 등록했다. C37과 함께 사진 관계 판정 전 readiness를 차단한다.

사람이 다음 항목을 확인한 뒤 위 CSV 필드를 수정한다.

1. 후보 ID 내부의 일관성·다른 주대상 혼합·라벨 오류. 확인한 묶음만 `provisional_listing`으로 바꾸고 나머지는 `review_required`로 유지한다. 현재850장 AI 미사용은 이미 확인됐으므로 다시 묻지 않는다. 실제 출처 유형을 모르면 허용된 저신뢰 Proxy 경로에서 `source_type=unknown`으로 기록한다.
2. C20/C57/C68/C130의 소형 가방·비캐리어 제외 제안, C96/C101/C104의 대상 범위. 아직 추가 제외하지 않았다.
3. pHash 12쌍 초안: 다른 시점 8, 반복 후보 3(C28/C31/C94), 비중복 1. 반복 후보도 확인 전 대표화하지 않는다. C31은 대표화하면 1장만 남는 위험이 있다.
4. MPO 22개의 프레임 비교와 frame 0 사용 여부. 시각적으로 같은 구도의 RGB/회색 보조 프레임이지만 모두 `pending`이며, 보조 프레임을 별도 사진으로 늘리지 않는다.
5. 다른 Proxy 사이 동일 실물 가능성, 실제 게시물/제품/누출 그룹, 평가 대표/보류 선택. 같은 색·플랫폼만으로 그룹을 만들지 않는다.

## 산출물과 진입 조건

- `review_inventory.csv`: 원본 850개 전체 판정과 해시.
- `proxy_manifest.csv` / `physical_manifest.csv`: 채택된 각 경로. 아직 분할·유효성 조건 통과를 뜻하지 않는다.
- `excluded.csv` / `review_required.csv`: 제외와 보류를 구분한 내역.
- `split_manifest.csv`: 채택 데이터의 Train/Validation/Test, Gallery/Query/미등록, 평가 보류·예약·반복 뷰 미사용 사유.
- `protocol.json`, `protocol_summary.json`, `graph_groups.json`: 입력 해시·고정 seed·후보 수·그룹·분할별 출처/신뢰도·차단 사유.
- `train_id_order.json`, `train_relations.npz`, `training_contract.json`: [후속 학습 계약](phase2_training_contract.md).
- `index.html`, `report.md`, `summary.json`: 기존 Contact Sheet와 현재 판정, 실제 진행 가능 여부.

`proxy_ready`는 채택 검수·예약·유효 사진/쌍·누출 없는 분할·평가 후보 조건을 모두 검사한다. 기존 60/20/20과 seed42/43/44를 유지하며 Validation/Test 각각 known≥5, unknown≥5를 낮추지 않는다. 검증된 실물 평가 그룹은 Proxy 분할에서 예약되어 학습에 섞이지 않는다.

`physical_reid_ready`는 엄격한 물리적 평가 조건이다. `physical_aux_ready`는 독립 신규 촬영 검증 자료가 없으면 false이며, 새 촬영 검증은 별도 후속 입력이 필요하다. 이 상태는 예약 완료 후 Proxy 준비의 선행조건이 아니다. 기존 Phase 1 `next_stage_ready`는 그대로 보존한다.

원본·전체 경로 manifest·시각화·배열은 Git 밖에서 보관한다. 현재 클라우드의 ZIP 존재/CRC 확인은 외부 장기 백업 완료와 다르다. 외부 복사본의 SHA-256을 확인한 뒤에만 백업 완료로 기록한다.

C40/C46/C81/C99의3직접비교/C156의 추가 반복 후보7쌍을 기존 pair_reviews.csv에 미판정으로 등록했다. technical_review/proposal.md의 사진기술 권고안을 확인하고 실제 사용자 응답만 적용한다. 라벨 승인은 프레임/반복/개별 사진 제외/교차 ID 실물 관계를 자동 승인하지 않는다.

## 확정 상태 재사용

r08의 사진관계19쌍·MPO22프레임·C142 #7 제외·C98/C103 상이실물 관계는 사용자 확인이 끝났다. technical_review/proposal.json/md는 판정 전 원본 권고안으로 보존했고, 현재 적용 결과는 technical_review/status.json과 CSV·summary.json을 따른다. 이미 승인한 라벨/AI미사용/프레임을 다시 승인 대상으로 만들지 않는다. 새 데이터/판정은 입력을 새 버전으로 복사해 수정하고 새 결과에 컴파일한다. 기존121ID범위 밖52개 보류 ID·5개예약과 엄격한실물경로는 유지한다.
