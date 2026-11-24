# MyCarrier (내캐리어)

> 2026-11-24 현재 웹 기능: 사진 등록과 안내 자동 촬영 모두 정면·측면·후면·상단·하단 5장을 사용합니다. 확인 탭은 사진 검색을 제공합니다. 기존 2장 API는 호환용으로 유지합니다. 아래 예전 설명은 개발 이력이며, 현재 실행 방법과 검증 한계는 [웹 데모 인계 문서](../../docs/web_demo_handoff_2026-11-24.md)를 먼저 확인하세요.


캐리어 사진 **2장 등록 → 사진 검색 → 개발용 수락·거절/알림 판단**을 제공하는 로컬 서비스입니다.
기존 FastAPI·SQLite 서버와 모바일 형태의 HTML 화면을 확장했습니다. 네이티브 모바일 앱은 아닙니다.

Phase 11의 범위는 정지 사진입니다. 영상 탐지·추적과 실제 푸시 알림은 포함하지 않습니다.
기존 항공편·수취대 조회 화면은 유지합니다.

## 모델과 등록 방식

- 기존 **Last2 seed42·epoch3** 가중치를 고정해 사용합니다. 추가 학습이나 가중치 다운로드는 하지 않습니다.
- Checkpoint SHA-256: `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`.
- 사진별 임베딩은 128차원 L2 단위 벡터입니다. 두 벡터를 각각 정규화한 후 평균하고 다시 정규화해 ID당 prototype 하나를 저장합니다.
- 같은 원본 SHA 또는 대표 RGB pixel SHA의 사진 두 장은 반려합니다. 다른 각도라는 확인은 사용자 입력이며 자동 시점 검증은 아닙니다.
- 검색은 등록 prototype과의 코사인 유사도 Top-1을 반환합니다. **코사인 유사도는 정답 확률이 아닙니다.**
- 서버가 고정한 Score-only 개발 threshold를 사용하며, 클라이언트가 점수나 `confidence`를 보내 알림 판단을 만들 수 없습니다.

## 실행 전 준비

Mac Studio의 로컬 MPS와 검증된 **별도 연구 checkout**이 필요합니다.
앱 코드만 clone했다고 모델·원본·연구 증빙이 자동으로 복원되는 것은 아닙니다.

`MYCARRIER_RESEARCH_ROOT`가 가리키는 연구 폴더에는 다음 자료가 있어야 합니다.

- `services/carrier_service/`: 고정 모델·이미지 검증·보호 목록·개발 판단 모듈
- 기존 `dinov2-carrier-baseline/`와 모델 복원 코드
- `carrier-runs/phase7-local-2026-11-18/last2-v1/epoch-003.pt`, `config.json`, `completed.json`
- `datasets/phase7-model-base/model.safetensors`와 `config.json`
- 고정 v2 Lock과 연결된 검증 metadata, Phase 9 개발 정책 Lock

모델·설정·기존 추론 코드 SHA와 핵심 런타임 버전이 다르면 시작을 중단합니다.
가중치와 연구 데이터는 Git에 넣지 않습니다. 기존 v2 Lock·Phase 5/10 Test·모델·결과를 변경하지 않습니다.

### 로컬 시작

앱 저장소에서 실행합니다. 예시의 연구 경로는 실제 검증된 경로로 지정하세요.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export MYCARRIER_RESEARCH_ROOT=/Users/junu/MyCarrier
export MYCARRIER_DB_PATH="$PWD/carriers.db"
export MYCARRIER_DEV_OPERATING_POINT=fpir5

uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

화면은 <http://127.0.0.1:8000/>, API 문서는 <http://127.0.0.1:8000/docs>입니다.
연구 checkout 아래 `apps/mycarrier-app`에 있으면 연구 경로를 기본으로 찾지만, 별도 checkout에서는 환경변수를 명시하세요.

모델은 서버 시작 때 한 번 복원합니다. CPU fallback이나 MPS watermark 해제는 사용하지 않습니다.
여러 HTTP 요청의 모델 추론은 lock으로 직렬화하며, 대기·메모리 한도를 넘으면 오류를 반환합니다.
`--workers 1`로 실행하고 `--reload`는 사용하지 않습니다. 인증·사용자별 권한 격리는 없는 로컬 개발 prototype입니다.

기존 항공편 키는 Git에서 제외된 `secret.py`의 설정을 그대로 사용합니다. 새 키를 코드나 README에 넣지 마세요.
키가 없어도 등록·검색 서버를 구성할 수 있지만 항공편 외부 연동 성공을 뜻하지 않습니다.

## 개발 판정 기준

| 환경변수 값 | Validation FPIR 목표 | 2장 평균의 고정 threshold |
| --- | ---: | ---: |
| `fpir5` (기본) | 5% | 0.7254211227258719 |
| `fpir10` | 10% | 0.7070059653125683 |

수락 규칙은 `top1 cosine >= threshold`입니다. 이 값은 Phase 10에서 사용한 **Validation 개발값**입니다.
원래 calibration의 Gallery는64 ID였으며, 현재 등록 ID 수·사진·촬영 분포에서 같은 FPIR을 보장하지 않습니다.
서버는 이 값을 Test 결과나 새 요청 점수에 맞춰 조정하지 않습니다. 서비스 운영 기준의 별도 검증은 남아 있습니다.

알림은 다음 조건을 모두 만족할 때만 **권장 판단**을 반환합니다.

1. 개발 threshold에서 수락됨
2. 사용자가 지정한 `target_carrier_id`가 Top-1과 일치함
3. 저장된 검색의 모델/Gallery 상태가 현재에도 유효함

대상 미지정·불일치·거절·등록 목록 변경 시 알림을 보류합니다. `push_sent`와 `notified`는 false이며 실제 푸시를 보내지 않습니다.

## 화면에서 사용

1. 같은 캐리어의 정면과 옆면/뒷면 사진을 각각 선택하고 다른 각도임을 확인합니다. 이름·편명은 선택입니다.
2. 등록된 캐리어 목록에서 상세 정보와 모델/Gallery 버전을 확인하거나 개별 삭제합니다.
3. 검색 사진1장을 올립니다. 알림 확인 대상을 선택하면 해당 캐리어의 후보인지도 판단합니다.
4. 소수점 코사인 유사도와 개발용 후보/판단 보류 메시지를 확인합니다. 결과가 수락됐어도 같은 실물인지 직접 확인해야 합니다.

지원 사진은 JPEG·PNG·WebP·HEIF/HEIC·AVIF의 단일 프레임입니다.
사진당12MiB, 25MP, 한 변 최대8192/최소32 pixel 제한이 있습니다. 영상·애니메이션·MPO는 등록하지 않습니다.
서버는 원본 사진 파일을 저장하지 않고, EXIF를 제거한 작은 썸네일·해시/이미지 metadata·prototype을 저장합니다.

## 저장·복원과 보호

`MYCARRIER_DB_PATH`의 SQLite에 캐리어·이미지 metadata·모델 식별정보·Gallery revision·서버 검색 판단을 저장합니다.
서버 재시작은 같은 DB와 고정 모델을 다시 읽습니다. 모델 식별정보·벡터 차원/정규화·checksum이 맞지 않으면 실패를 숨기지 않습니다.

기존512차원 placeholder 등록은 삭제하지 않습니다. `compatible_model=false`로 표시하고128차원 Gallery 검색에서 제외합니다.
사용하려면 새2장 등록이 필요합니다. 개별 등록/삭제마다 Gallery version이 증가하고 이전 검색 알림은 stale 처리합니다.
전체 삭제 API는 비활성화했습니다.

Phase 5 Test, 사용 완료된 v2 Test와 연결된 알려진 자료, 식별된 실물 예약 사진은 raw/pixel 보호 목록으로 반려합니다.
이는 알려진 해시의 보호이며 변형된 사진이나 미매핑 실물3개까지 자동으로 제외함을 입증하지 않습니다.
보호된 Test·실물 평가 자료로 개발 흐름을 검증하거나 모델/threshold를 튜닝하지 않습니다.

## 검증 상태와 다음 단계

자동 테스트는 개발 의존성이 설치된 환경에서 `python -m pytest tests -q`로 실행합니다.
합성 테스트, 실제 Mac MPS 처리속도, 브라우저 사용 흐름, 재시작 복원은 서로 다른 검증입니다.
실제 실행 수치와 미실행 항목은 [Phase 11 결과 보고서](https://github.com/wnsdn822/MyCarrier/blob/codex/head-only-finetuning-20261105/docs/phase11_carrier_service_2026-11-18.md)와 검증 영수증을 따릅니다.
이 README의 기능 설명은 공항·실물 독립 평가나 실제 푸시 검증 완료를 뜻하지 않습니다.

다음 영상 통합은 별도 단계입니다. 영상 탐지·추적 → 추적 ID별 사진 선택 → 현재 검색 API → 시간상 중복/오탐 제어를 설계하고,
독립 자료로 검증한 뒤 실제 알림 전송을 연결해야 합니다. 이번 코드에서 `/register_video`는501을 반환합니다.

자세한 요청·응답은 [API.md](API.md)를 참고하세요.


## 2026-11-23 추가: ROI·아이폰 카메라 웹 데모

기존 Last2(seed42, epoch3)와 2장 normalized mean을 재사용한다. 등록 사진은 자동 ROI 제안 후 직접 영역을 수정·확인하고 등록한다. 이미지 검색은 영역 등록과 기존 전체사진 등록을 구분한다. 기존 등록은 보존되며, 영상 감시에 쓰려면 원사진 2장을 다시 올려 영역을 지정해야 한다. 기존 썸네일로 자동 재등록하지 않는다.

아이폰은 전면 Safari 화면에서 후면 카메라를 사용한다. 분석용 JPEG는 최대2fps·긴변1280·1MiB이고, 같은 Track의 시간 분리된 3관측이 기존 threshold를 통과해야 웹 알림을 만든다. 교차·관측 공백·재연결에는 증거를 초기화하고, 같은 감시 세션의 캐리어 중복 알림은 영구 이벤트 키로 막는다. 실제 푸시는 전송하지 않는다.

### 실행

별도 `.venv-live`에 이 폴더의 `requirements-live.txt`를 설치한다. 연구 checkout과 기존 SHA가 검증된 Last2·DINOv2·YOLO 가중치가 필요하다. 런타임은 모델을 다운로드하거나 학습하지 않는다.

```sh
/Users/junu/MyCarrier/.venv-live/bin/python /Users/junu/MyCarrier/scripts/run_live_demo.py --port 8033
```

로컬 주소는 `http://127.0.0.1:8033`이며 새 DB는 `/Users/junu/MyCarrier/service-data/live-demo-2026-11-23/carriers.db`다. 접속 암호는 같은 폴더의 `demo-password.txt`에만 저장한다. 암호·로그인 쿠키·서명 키를 Git이나 보고서에 넣지 않는다. 공개 접속에는 HTTPS가 필요하고 로그인 쿠키는 Secure/HttpOnly/SameSite=Strict다.

외부 시연용 `--tunnel` 옵션은 Cloudflare Quick Tunnel을 사용한다. 최초 자동 승인 검토 거절 후 Cloudflare를 통한 새 등록 사진·촬영 JPEG·로그인 요청·썸네일·판정 결과의 중계 범위를 사용자가 명시 승인해 공개·HTTPS/WSS 연결을 확인했다. 현재 주소와 승인/검증 범위는 연구 checkout의 상세 보고서를 따른다. 인증된 웹 API도 임베딩 원문을 반환하지 않는다. 공개 주소가 바뀌면 다시 로그인하고 촬영 연결을 다시 시작한다. Quick Tunnel은 운영용 고정 주소나 가용성 보장이 아니다.

### 시연 순서

1. 웹앱에 로그인하고 다른 각도 사진2장의 ROI를 확인해 등록한다.
2. 아이폰 Safari의 승인된 HTTPS 주소에서 촬영을 시작하고 화면을 켜 둔다.
3. 별도 기기의 같은 웹앱에서 촬영 세션과 알림 대상 캐리어를 고르고 연결한다.
4. 발견 후보의 유사도와 시각을 확인한다. 유사도는 정답 확률이 아니다.
5. 화면을 벗어나거나 연결이 끊기면 상태 안내에 따라 재개한다. 새 알림을 원하면 기존 감시를 종료하고 새로 시작한다.

카메라는1대, 팀 공용 Gallery를 사용한다. 로그인은 개인별 소유권 시스템이 아니다. 원본 프레임·영상은 기본 저장하지 않으며, DB에는 ROI metadata·Prototype·세션·알림만 보존한다.

### 검증 범위

자동 테스트와 실제 Mac MPS/로컬 HTTP 검증은 `/Users/junu/MyCarrier/docs/live_camera_demo_2026-11-23.md`에 구분해 기록한다. 기존 Train 사진과 반복 등록사진의 기능 점검은 독립 정확도나 실제 아이폰 영상 검증이 아니다. 기존 threshold는 ROI·영상 환경의 FPIR을 보장하지 않으며 실제 iPhone·다양한 Unknown 평가는 준비된 프로토콜로 별도 실행해야 한다. Phase5/10 Test·예약 실물 자료를 사용하지 않는다.

실행기는 모델이나 터널을 열기 전에 로컬 포트를 독점 예약한다. 이미 다른 서비스가 쓰는 포트라면 공개 없이 중단한다. 현재 실행 중이면 같은 명령을 중복 실행하지 않는다.
