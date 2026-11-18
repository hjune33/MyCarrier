# Phase 11 — 캐리어 2장 등록·검색 로컬 서비스

2026-11-18. 고정 Last2(seed42, epoch3)를 기존 FastAPI·SQLite·모바일 형태 HTML 앱에 연결했다. 실제 Mac Studio MPS에서 사진 등록→검색→알림 판단→프로세스 재시작→복원→삭제 흐름을 HTTP로 확인했다. 브라우저는 화면 표시와 등록 목록 연결까지 확인했으며, 파일 선택 도구의 장시간 응답 실패로 화면에서 등록·검색 제출까지 완주하지 못했다.

이번 검증은 **Train 사진을 재사용한 기능·처리속도 확인**이다. 새로운 독립 정확도·공항 성능·현재 Gallery의 FPIR을 측정하거나 보장하지 않는다. 모델 학습·threshold 튜닝·Phase 5/10 Test 재추론·실물 평가·유료 GPU 사용은 모두 0이다.

## 1. 기존 구조와 변경 범위

- 연구 저장소: `wnsdn822/MyCarrier`, 기존 `codex/head-only-finetuning-20261105` 브랜치. Phase 7~10 코드·모델·Lock·결과는 보존한다.
- 앱 저장소: 사용자 지정 비공개 `hjune33/MyCarrier`, 시작 main `71b5cf1fe04af1a483339e57b42ef35b416b7ed2`, 새 `codex/phase11-carrier-service` 브랜치. 원격 게시 여부는 `publication-verified.json`과 projects.md의 후속 기록을 따른다.
- 기존 앱은 네이티브 모바일 앱이 아니라 FastAPI와 단일 HTML 화면이다. 기존 ResNet18 512차원 placeholder를 고정 Last2 128차원 어댑터로 교체하고, 기존 항공편 기능은 유지했다. 외부 항공편 API의 실제 성공은 이번에 검증하지 않았다.
- 연구 저장소 `services/carrier_service/`가 이미지 검증·고정 모델·개발 판단·평가 자료 보호를 담당한다. 앱 `carrier_ops.py`, `db.py`, `main.py`, `index.html`이 HTTP·저장·화면을 연결한다. 두 저장소는 별도 checkout이며 `apps/mycarrier-app`은 연구 Git에 포함하지 않는다.
- 기존 학습 실행기나 Phase 10의 봉인된 실행 코드는 수정하지 않았다. 모델·사진·DB·prototype 원문은 Git에 넣지 않는다.

## 2. 구현 기능과 판정

등록은 같은 캐리어의 사진 **정확히 2장**과 다른 각도라는 사용자 확인을 받는다. raw/RGB pixel이 같은 두 사진은 거절한다. 각 사진에서 128차원 임베딩을 추출하고 각각 L2 정규화 → 평균 → L2 정규화해 하나의 prototype을 저장한다. 각도 자체를 자동으로 인식하거나 동일 실물임을 증명하는 기능은 없다.

검색은 사진 1장과 현재 호환 Gallery의 cosine을 float64로 비교해 Top-1 ID·소수점 유사도를 반환한다. 정확한 동점은 작은 등록 ID 순서다. 빈 Gallery는 후보 없음으로 처리하고 모델 추론도 생략한다. 화면과 응답 모두 cosine을 정답 확률로 표시하지 않는다.

Phase 9에서 고정하고 Phase 10에서 그대로 사용한 **Validation Score-only 개발 threshold**를 재사용한다. Margin은 사용하지 않는다.

| 설정 | 고정 threshold | 용도 |
| --- | ---: | --- |
| `fpir5` (기본) | 0.7254211227258719 | 개발용 수락·거절 |
| `fpir10` | 0.7070059653125683 | 명시적으로 설정하는 개발 운영점 |

수락 조건은 `cosine >= threshold`다. 기본 5% 설정은 보수적인 개발 기본값이며 Test 결과로 두 운영점 중 유리한 것을 고른 것이 아니다. 원래 calibration은 Gallery64/Known94/Unknown60이다. 이번 기능 확인 Gallery2개나 향후 서비스 Gallery에서 같은 FPIR이 보장되지 않는다.

알림 권장은 수락되고, 사용자가 지정한 `target_carrier_id`와 Top-1이 일치할 때만 true다. 대상 미지정·다른 대상·거절은 보류한다. `/notify`는 클라이언트 confidence 대신 서버가 저장한 `search_id`만 사용한다. 모델 또는 Gallery가 변경된 과거 판단은 stale 처리한다. **실제 푸시 전송은 없으며 `push_sent=false`, `notified=false`다.**

등록·조회·개별 삭제, 모델/전처리/가중치 SHA, 이미지 metadata, prototype checksum, 단조 증가 Gallery revision을 저장한다. 검색 중 Gallery가 바뀌면 409로 재요청을 안내한다. 기존 512차원 등록은 보존하되 현재 검색에서 제외한다. 전체 삭제는 405, 영상 등록은 501이다.

## 3. 고정 모델과 데이터 보호

| 항목 | SHA-256 |
| --- | --- |
| Last2 epoch-003.pt | `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973` |
| 공식 base weights | `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` |
| 복원 모델 state | `e36719f95d8ea80207e377f568510fe2ddf44a66bcbd824aa8c55897976430d0` |
| v2 Lock | `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3` |
| 개발 등록 정책 Lock | `397a909a41d71bdf4c347f033d27a9b1796090a6a218c590d84480eed96499ba` |

서버 시작 시 가중치·설정·기존 모델 구현·전처리·런타임 버전을 확인하고 한 번 복원한다. 전체 모델은 frozen/eval, inference mode, batch1·float32·MPS다. CPU fallback·모델 다운로드·MPS watermark 해제는 하지 않는다. 여러 요청의 모델 구간은 lock으로 직렬화한다. 기본 대기5초, MPS driver10GiB, 시작 대비 swap 증가1GiB 한도를 넘으면 성공으로 숨기지 않는다.

보호 목록은 pinned metadata만 읽어 만들었다. Phase 5 Test 전체 ID/출처 성분, 사용 완료된 v2 Test의 연결 성분, 식별된 예약 실물 자료의 알려진 raw/pixel 각572개를 업로드 단계에서 반려한다. 목록 생성은 Test 사진/특징 추론과 구분한다. 변형 사진·인터넷 원출처 전체·source ID가 미매핑인 실물3개까지 자동 제외를 증명하지 않는다. 평가용 총5개 예약은 유지한다.

사진은 JPEG/PNG/WebP/HEIF/HEIC/AVIF 단일 프레임, 12MiB/25MP/최대8192·최소32pixel 제한이다. EXIF 방향을 적용한 RGB에서 원래 전처리를 사용하고 metadata를 제거한다. 손상·애니메이션·MPO는 거절한다. 업로드 원본은 저장하지 않고 작은 EXIF 없는 썸네일·해시/크기 metadata·prototype만 SQLite에 저장한다. 파일명은 저장 경로로 사용하지 않는다.

## 4. 실제 Mac Studio 실행 결과

M1 Max·통합 메모리32GiB, Python3.12.14, torch2.8.0, transformers4.57.1, MPS. 기존 `.venv-phase7`은 변경하지 않고 별도 `.venv-service`에서 기존 검증 모델 의존성과 새 HTTP 의존성을 사용했다. 정확한 버전은 `environment.json`에 있다.

모델 점수를 보기 전 Train에서 C01·C03·C04와 뷰를 골랐다. C01의 유사한 면 두 장은 시각 검토 후 측면/정면 조합으로 바꾸고 남은 사진을 Query로 사용했다. 변경 계획도 첫 서비스 이미지 추론 전에 별도로 저장했다. C01/C03 각2장 등록, 각1장 Query, C04 1장을 현재 Gallery 상대 미등록 Query로 사용했다. C04도 과거 Train 사진이므로 독립 Unknown이 아니다.

| 기능 확인 | 실제 결과 |
| --- | --- |
| C01 별도 뷰 검색 | ID1, cosine 0.8437459532693625, 개발 threshold 수락 |
| C03 별도 뷰 검색 | ID2, cosine 0.9378382661360121, 개발 threshold 수락 |
| 현재 Gallery 미등록 C04 | cosine 0.6639249554504527, 거절 |
| 사진1장·동일사진2장·각도 미확인·손상사진·confidence 조작 | 모두 HTTP422 |
| 동시4요청, 총8건 | 8건 모두 유효 응답, 후보/판단 일치 |
| 서버 종료·새 프로세스 복원 | 모델 metadata·prototype SHA·Gallery version 동일, 두 Query 점수 차이0 |
| 삭제·재등록 | 삭제 상세404, Gallery revision 증가, 과거 알림 stale/권장false, 새ID로 재등록 |

속도는 로컬 loopback·등록2 ID·약2MiB/2252×4000 JPEG·warm20회에서 측정했다. HTTP 시간은 파일 전송·디코딩·전처리·대기·검색·결과 저장을 포함하며 원격 네트워크 지연은 포함하지 않는다.

| 구간 | 중앙값 | p95 |
| --- | ---: | ---: |
| 단일 이미지 모델 forward | 30.79ms | 32.08ms |
| 이미지 전처리 | 42.06ms | 43.09ms |
| 사진1장 검색 전체 HTTP | 171.05ms | 175.24ms |
| 동시4요청/총8건 전체 HTTP | 354.11ms | 474.03ms |

동시 구간 최대506.58ms, 전체8건 wall855.55ms이며 GPU 동시 추론 성능을 뜻하지 않는다. 모델 시작은 최초 측정2,980.21ms이며 이후 재시작3,786.81ms도 기록했다. 상시 큰 Gallery·장시간 부하·모바일 통신·영상 처리속도는 아직 측정하지 않았다.

## 5. 자동 검증과 실제 화면 확인의 구분

최종 자동 테스트 **208개 통과, 실패/skip 0** (`final-tests.xml`). 모델 복원 pin/동결/직렬화/자원 한도, 이미지 보호/중복/손상, prototype/cosine/threshold, SQLite migration/rollback/checksum/동시 등록/검색 revision/재시작, HTTP 오류, 화면 JavaScript 동작을 검사했다. 같은 Gallery revision에서 모델이 바뀐 재시작도 과거 알림을 차단한다. 테스트의 가짜 벡터·가짜 모델 결과는 위 실제 MPS 영수증과 구분한다. 테스트 도구의 httpx 사용 중단 예고 경고1건은 남아 있으며 기능 실패는 없다.

브라우저에서 앱 화면·기존 등록2개 표시·UI와 `/carriers` 연결을 확인했다. 이후 파일 선택 연결과 재접속 도구가 장시간 응답하지 않아 실제 화면 제출은 미검증이다. 화면 로직 자동 테스트와 실제 사진 HTTP 흐름이 통과했더라도 브라우저 전체 흐름이나 실제 휴대폰 QA 완료로 확대하지 않는다. 실제 항공편 외부 연동·인증/사용자 격리·운영 배포·푸시는 검증 범위에 없다.

실제 HTTP/프로세스 복원 영수증은 `runtime-initial.json`, `runtime-restart.json`이다. metadata 보호 보완 뒤 health는 `runtime-final-health.json`, 마지막 알림 모델 변경 차단까지 반영한 최종 프로세스의 검색·알림·모델 상태는 `runtime-final-verification.json`에 기록했다. 최종 코드에서도 두 Query cosine 오차0, Gallery4/등록2개, 모델 불변이다. 화면 검증의 한계는 `ui-verification.json`에 따로 기록했다. 영수증에서 사진·썸네일·임베딩 원문을 제외했다. 기존 파일 보존은 `preservation-verified.json`, 최종 코드/작은 결과 digest는 `artifact-manifest.json`으로 확인한다.

## 6. 실행·재현

이 Mac의 검증 환경과 로컬 demo DB를 사용하는 명령:

```sh
cd /Users/junu/MyCarrier/apps/mycarrier-app
MYCARRIER_RESEARCH_ROOT=/Users/junu/MyCarrier \
MYCARRIER_DB_PATH=/Users/junu/MyCarrier/service-data/phase11-demo/carriers.db \
MYCARRIER_DEV_OPERATING_POINT=fpir5 \
/Users/junu/MyCarrier/.venv-service/bin/python -m uvicorn main:app \
  --host 127.0.0.1 --port 8011 --workers 1
```

화면 `http://127.0.0.1:8011/`, API 문서 `/docs`, 전체 모델 pin 확인 `/health?verify_model=true`. 다중 worker나 reload로 모델 인스턴스를 늘리지 않는다. 새 환경은 앱 README의 의존성을 설치하고 검증된 별도 모델·연구 checkout을 지정해야 한다. Git clone만으로 Git 밖의 모델/데이터가 복원되는 것은 아니다.

```sh
cd /Users/junu/MyCarrier
.venv-service/bin/python -m pytest services/tests apps/mycarrier-app/tests -q
```

`scripts/verify_phase11_service.py initial`은 빈 **별도** demo DB가 필요하며 기존 등록을 삭제해 맞추지 않는다. `restart`는 해당 initial 영수증과 프로세스 재시작 뒤 실행한다. 이번 영수증을 덮어쓰지 않고 새 `--output`을 사용한다. 이미 삭제/재등록한 현재 demo DB에 initial/restart를 무작정 다시 실행하지 않는다. 기존 측정 결과 분석에는 저장 JSON만 읽으면 된다.

## 7. 남은 일과 다음 영상 통합

먼저 실제 휴대폰/브라우저에서 허용된 새 사진으로 등록·검색·삭제 UI를 확인하고, 필요하면 인증·사용자별 Gallery 격리·원본/썸네일 보관 기간을 설계한다. 실물3개 매핑과 새로운 독립 촬영·다양한 Unknown 검증은 별도 데이터 작업이며 기존 Test를 재사용하지 않는다. 각도/전체 대상/흔들림/가림 품질 검사는 사용자 확인 이상의 별도 검증이 필요하다.

다음 영상 단계는 탐지·추적 → 추적별 대표 프레임/캐리어 crop → 현재 고정 embedding/search 경로 → 연속 프레임 확인·중복 알림 보류 순으로 연결하는 것이 적절하다. 프레임 간 점수 상관·지연시간·Unknown 오탐을 새 자료로 검증한 뒤 시간 기준을 고정한다. 기존 정지사진 threshold를 영상에 그대로 운영 기준으로 확정하지 않는다. 실제 푸시·영상 탐지·추적 코드는 이번에 추가하지 않았다.
