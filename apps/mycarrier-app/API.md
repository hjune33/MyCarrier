# MyCarrier 로컬 개발 API — Phase 11

FastAPI·SQLite·고정 Last2(seed42, epoch3)·128차원 prototype을 사용하는 정지 사진 서비스입니다.
기본 주소는 `http://127.0.0.1:8000`이며 모바일 형태의 HTML 화면은 `GET /`에서 제공합니다.
이 버전은 인증/사용자별 권한 격리 없는 로컬 prototype입니다. 원본 모델·v2 Lock을 변경하거나 추가 학습하지 않습니다.

## 공통 판정·이미지 규칙

- 등록 사진은 정확히2장이고 `different_angles_confirmed=true`가 필요합니다. 이 확인은 사용자 입력이며 자동 각도 검증은 아닙니다.
- 각 사진의128차원 임베딩을 L2 정규화 → 평균 → 다시 L2 정규화해 ID당 prototype 하나를 저장합니다.
- Score-only 수락은 `top1 cosine >= threshold`입니다. 코사인 유사도는 정답 확률이 아닙니다.
- `MYCARRIER_DEV_OPERATING_POINT=fpir5`가 기본입니다. 고정 threshold는 `fpir5=0.7254211227258719`, `fpir10=0.7070059653125683`입니다.
- 목표5%/10%는 원래 Validation calibration의 이름이며, 현재 Gallery의 FPIR 보장값이 아닙니다. 서버가 Test 또는 요청 결과로 threshold를 재조정하지 않습니다.
- JPEG·PNG·WebP·HEIF/HEIC·AVIF 단일 프레임만 지원합니다. 사진당12MiB·25MP·한 변 최대8192/최소32 pixel 제한입니다.
- 같은 raw SHA 또는 대표 RGB pixel SHA의 등록 사진 두 장은 반려합니다. 손상·애니메이션·영상·MPO·알려진 보호 평가 사진도 반려합니다.
- `/register`와 `/search`의 전체 multipart body 상한은 `2×12MiB+256KiB`입니다. 입력 파일 이름을 서버 저장 경로로 사용하지 않습니다.

응답 예시는 형식 설명용이며 측정 결과가 아닙니다. 버전·ID·점수·시간은 실제 실행값에 따라 달라집니다.

## POST /register — 사진2장 등록

`multipart/form-data`:

| 필드 | 형식 | 설명 |
| --- | --- | --- |
| `files` | file ×2 | 같은 필드명으로 사진2장 전송 |
| `different_angles_confirmed` | bool | true 필수 |
| `display_name` | string | 선택, 최대80자 |
| `flight_no` | string | 선택, 최대32자 |

```sh
curl -X POST http://127.0.0.1:8000/register \
  -F 'files=@/실제/허용된/정면.jpg' \
  -F 'files=@/실제/허용된/옆면.jpg' \
  -F 'different_angles_confirmed=true' \
  -F 'display_name=파란 캐리어'
```

성공200:

```json
{
  "success": true,
  "carrier_id": 1,
  "user_id": 1,
  "image_count": 2,
  "dimension": 128,
  "model_version": "last2-seed42-epoch3-97ad652a78d76bfa",
  "gallery_version": 1,
  "development_only": true,
  "angle_validation": {
    "different_angles_confirmed": true,
    "camera_angle_automatically_verified": false,
    "distinct_raw_and_pixel_hashes": true
  }
}
```

실제 응답에는 metadata·썸네일·`used_frames=2`·`rejected_frames=0`·시간 정보 등이 추가됩니다.
원본 사진 파일은 저장하지 않습니다. 허용된 대표 RGB에서 EXIF 없는 작은 JPEG 썸네일을 만들고, 이미지 해시와 prototype을 저장합니다.

## GET /carriers — 목록과 호환 Gallery 정보

기존 클라이언트 호환을 위해 배열을 반환하며 `embedding`도 포함합니다.

```json
[
  {
    "carrier_id": 1,
    "user_id": 1,
    "display_name": "파란 캐리어",
    "flight_no": null,
    "image_count": 2,
    "dimension": 128,
    "embedding": [0.1, 0.2],
    "model_version": "last2-seed42-epoch3-97ad652a78d76bfa",
    "gallery_version": 1,
    "registered_gallery_version": 1,
    "compatible_model": true,
    "status": "ready"
  }
]
```

위 `embedding`은 예시에서 줄인 값입니다. 실제 호환 벡터는128개 float이며 unit norm을 검증합니다.
썸네일·생성 시각·전처리 SHA·prototype SHA·이미지 metadata 등도 반환합니다.

기존512차원/버전 미상 데이터는 그대로 보존하고 `compatible_model=false`, `status=legacy_model_unknown`으로 표시합니다.
목록에 있다는 사실이 현재 검색 Gallery에 포함됐음을 뜻하지 않습니다.

## GET /carriers/{carrier_id} — 상세

캐리어 metadata 한 객체를 반환합니다. 목록과 같은 버전/호환성 정보가 있으나 `embedding`은 제외합니다.
없는 ID는404입니다.

## DELETE /carriers/{carrier_id} — 개별 삭제

```json
{"success":true,"remaining":0,"gallery_version":2}
```

삭제마다 Gallery version이 증가하며 이전 검색 판단은 알림에 사용할 수 없게 됩니다. 없는 ID는404입니다.
`DELETE /carriers` 전체 삭제는405로 비활성화했습니다.

## POST /search — 사진 검색과 개발 판정

`multipart/form-data`:

| 필드 | 형식 | 설명 |
| --- | --- | --- |
| `file` | file ×1 | 검색할 정지 사진 |
| `target_carrier_id` | int | 선택, 알림 확인할 등록 ID |

```sh
curl -X POST http://127.0.0.1:8000/search \
  -F 'file=@/실제/허용된/검색사진.jpg' \
  -F 'target_carrier_id=1'
```

성공200의 주요 필드:

```json
{
  "success": true,
  "top1_id": 1,
  "similarity": 0.84,
  "accepted": true,
  "threshold": 0.7254211227258719,
  "operating_point": "fpir5",
  "development_only": true,
  "gallery_size": 1,
  "notification_recommended": true,
  "notification_reason": "accepted_target_match",
  "push_sent": false,
  "reason": "accepted_at_development_threshold",
  "search_id": "server-generated-id",
  "model_version": "last2-seed42-epoch3-97ad652a78d76bfa",
  "gallery_version": 1
}
```

- 가장 높은 cosine 후보가 Top-1입니다. 정확한 동점은 작은 carrier ID 순서입니다.
- `accepted`는 threshold 수락 여부입니다. 같은 실물이 확정됐다는 뜻이 아닙니다.
- `notification_recommended`는 **수락 + 지정 target과 Top-1 일치**일 때만 true입니다.
- target 미지정·불일치·후보 거절이면 알림을 보류합니다. 없는 target은404, 이전 모델 target은422입니다.
- 호환 Gallery가 비면 `top1_id=null`, `similarity=null`, `accepted=false`, `notification_recommended=false`, `reason=gallery_empty`입니다.
- `excluded_legacy_or_incompatible_count`는 검색에서 제외한 기존 등록 수입니다.
- 검색 중 Gallery가 바뀌어 결과를 저장할 수 없으면409 `gallery_changed`입니다. 일관된 snapshot의 결과만 저장합니다.
- `threshold_policy`에 개발 정책·Validation 원래 ID 수·확률 아님·현재 FPIR 보장 없음이 기록됩니다.
- `timings_ms`에 decode·queue wait·preprocessing·단일 이미지 inference·전체 request 구간을 구분합니다.

## POST /notify — 서버에 저장된 검색의 알림 판단 조회

`multipart/form-data` 또는 URL-encoded Form으로 `search_id`를 보냅니다.
클라이언트 제공 `similarity`·`confidence=high`를 신뢰하던 이전 인터페이스는 사용하지 않습니다.

```sh
curl -X POST http://127.0.0.1:8000/notify -F 'search_id=server-generated-id'
```

```json
{
  "success": true,
  "search_id": "server-generated-id",
  "notification_recommended": true,
  "is_stale": false,
  "notified": false,
  "push_sent": false,
  "reason": "accepted_at_development_threshold",
  "message": "알림 판단만 제공합니다. 실제 푸시는 전송하지 않습니다."
}
```

검색 후 등록/삭제 등으로 Gallery version이 바뀌거나 후보가 없어지면 `is_stale=true`, `notification_recommended=false`, `reason=gallery_changed`입니다.
현재 모델의 버전·가중치·전처리 등 식별정보가 달라져도 `is_stale=true`, `reason=model_changed`로 권장을 차단합니다.
없는 검색 ID는404입니다. 실제 알림 전송 기능은 없으며 `notified=false`, `push_sent=false`입니다.

## GET /health — 개발 준비 상태

모델 metadata, 현재 Gallery version/등록 수, 서버 instance ID, 시작 구간 시간,
고정 threshold policy와 알려진 평가 사진 보호 목록 수를 반환합니다.
`development_only=true`, `push_integration_enabled=false`입니다.
`GET /health?verify_model=true`는 모델 상태와 고정 artifact SHA 전체를 추가 검증합니다.
모델·base·코드 SHA/런타임 또는 DB 무결성 확인에 실패하면 시작/요청을 성공으로 가장하지 않습니다.

## 기존 항공편 경로

- `GET /flight?flight_no=KE123`: 기존 항공편 상세·수취대 조회
- `GET /arrivals`: 기존 도착편 목록

이 두 경로는 기존 `secret.py`의 인증키·외부 API 응답에 의존합니다. 사진 등록·검색과 별도 기능입니다.
연동 실패는503으로 처리하며 이번 문서가 실외부 API 성공을 보장하지 않습니다.

## 오류 응답

대부분 오류는 `detail` 문구를 반환하며, 서비스 검증 오류는 `reason` 코드도 제공합니다.
FastAPI 입력 검증422의 `detail`은 배열일 수 있습니다.

| 상태 | 예 |
| --- | --- |
| 400 | 잘못된 Content-Length |
| 404 | 없는 캐리어·target·검색 판단 |
| 405 | 전체 삭제 비활성화 |
| 409 | 검색 도중 Gallery 변경 |
| 413 | 파일/전체 요청 용량 초과 |
| 422 | 사진 수·각도 확인·중복/손상/미지원·보호 사진·잘못된 입력 |
| 501 | `/register_video` 비활성화 |
| 503 | MPS 대기/메모리 한도·저장소/무결성·외부 항공편 API 문제 |

원본/v2 Lock/모델을 바꾸거나 보호 Test로 재학습·추론·튜닝하지 않습니다.
알려진 raw/pixel 보호는 변형 사진이나 source ID가 미매핑된 실물3개까지 자동 제외함을 입증하지 않습니다.


## 2026-11-23 추가: ROI·실시간 웹 데모 API

기존 모델·정지사진 API는 유지한다. `MYCARRIER_LIVE_ENABLED=1`로 실제 영상 기능을 열 때에는 12자 이상의 `MYCARRIER_DEMO_PASSWORD`가 필요하다. `scripts/run_live_demo.py`가 별도 로컬 암호 파일과 DB를 준비한다. 공개 페이지와 정적 자원, 로그인·접속 상태 외에는 공용 데모 로그인이 필요하다. 변경 요청은 `X-CSRF-Token`, 브라우저 요청과 WebSocket은 같은 Origin을 요구한다. 암호 변경·로그아웃·8시간 만료 시 기존 접속은 무효다.

- `GET /demo/session`: authenticated/auth_required/csrf_token.
- `POST /demo/login`: JSON password. Secure/HttpOnly 쿠키 발급, 로그인 시도·입력 크기 제한.
- `POST /demo/logout`: 로그인 회수 및 쿠키 삭제.
- `POST /roi/proposals`: multipart file. 방향 보정 preview, 원본 width/height/source_sha256, 후보 `{box,confidence}` 배열. 후보는 실제 동일성·품질 증거가 아니다. 후보0개 또는 탐지 사용불가 시 수동 선택한다.
- `POST /register`: 기존 필드 외 선택적 `rois` JSON 문자열. 정확히2개 `{source_sha256,box:[x1,y1,x2,y2]}`. 좌표는 방향 보정된 원본 RGB pixel 기준. 원본 및 Crop 중복을 추론 전에 거절한다.
- `POST /search`: 선택적 `roi` JSON 문자열. 지정 시 동일 ROI 정책 Gallery만, 생략 시 ROI 없는 기존 등록만 비교한다. 구형 ROI 정책은 두 경로에서 제외한다.
- `GET /carriers`: `live_compatible` 추가. 로그인 보호 모드의 등록·목록 응답에는 embedding 원문을 제공하지 않는다. 내부 Prototype 및 모델 identity는 보존한다.
- `GET/POST /live/sessions`: 세션 목록/생성. 카메라1개, 촬영자 브라우저에 연결하며 세션 ID만으로 제어할 수 없다.
- `POST /live/sessions/{id}/resume`: 새 segment·ticket, sequence=-1. 기존 Track 누적은 비우고 알림 dedupe는 유지한다.
- `DELETE /live/sessions/{id}`: 명시적 감시 종료. 새 감시 생성 시 다시 알림 받을 수 있다.
- `POST /live/sessions/{id}/frames`: multipart JPEG file·segment_id·증가하는 sequence·ticket. JPEG1MiB/긴변1280, 요청 전체1MiB+64KiB, 진행 요청1개·최대2fps. 서버 발급 ticket은2초 내 처리까지 유효해야 한다. 성공 응답의 새 ticket으로 다음 프레임을 보낸다. rate limit은 ticket을 소비하지 않으며, 만료/단절은 resume한다.
- `WS /live/sessions/{id}/events?after_event_id=0&carrier_id=선택`: cookie와 Origin 검증. `{type:event,event:{event_id,carrier_id,similarity,created_at,is_stale,replayed,...}}` 및 heartbeat. 브라우저는 event_id로 중복 제거하고 replay/stale을 새 발견과 구분한다.

관측 집계는 같은 Track·모델·Gallery·ROI 정책 안에서만 수행한다. 교차/모호한 IoU 연결·과다 탐지·작거나 경계에서 잘린 ROI는 보류한다. 이벤트의 유사도는 세 확인 점수의 최솟값이며 확률이 아니다. 과거 validation threshold를 유지한 개발 기능으로 영상 FPIR 목표를 보장하지 않는다. `push_sent=false`다.

세션/이벤트는 Gallery DB 옆 `.live.sqlite3`에 보존한다. 30초간 촬영자 활동이 없으면 다른 인증된 브라우저의 명시적 새 세션 생성으로 만료 세션을 대체할 수 있다. 서버 재시작은 관측을 복원하지 않으며 명시적 resume가 필요하다. 보호된 Test 원본은 Crop 전에 검사하며 모델·Test inference와 구분한다.
