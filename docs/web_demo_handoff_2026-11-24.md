# 내캐리어 웹 데모 인계 — 2026-11-24

기존 Flutter UI의 5개 탭을 유지하고 사진 등록을 정면·측면·후면·상단·하단 **정확히 5장**으로 변경했다. 영상 등록은 동영상 저장 대신 조건이 안정되면 방향별 사진을 자동 촬영한다. 확인 탭은 사진 검색을 제공하며 CCTV용 카메라/웹 알림 경로는 별도로 유지한다.

## 포함한 소스와 고정 조건

- `apps/mycarrier-flutter`: 기존 Flutter 화면·5방향 사진 선택/교체·ROI 편집·안내 촬영·알림. 원본 출처는 `experiments/web-source-publication-2026-11-24/source-provenance.json`에 기록했다.
- `apps/mycarrier-app`: FastAPI·SQLite, 품질/중복 검사, 5장 원자 저장과 복원, 웹 인증·실시간 알림. 기존 2장 API/저장 기록은 유지한다.
- `services/carrier_service`: 고정 모델/ROI/탐지/추적 공용 구현. `video_reid`의 기존 공용 함수를 재사용한다.
- `scripts/run_live_demo.py`: 인증된 단일 worker·로컬 바인딩·포트 예약, 선택적 완성 Flutter 빌드/HTTPS 터널 연결.

Last2 seed42 epoch3 SHA-256은 `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`, DINOv2 Base는 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`다. 각 사진의 unit128 임베딩을 평균 후 다시 L2 정규화한다. ROI 정책 SHA `3a914f79729f4e3cd5da715105df92fb1a777de808cc9de481bc3211b880a62d`와 기본 개발 threshold `0.7254211227258719`를 유지한다. 유사도는 확률이 아니며 5장/영상에서 목표 FPIR을 보장하지 않는다.

## 실행 준비

실제 서비스는 Apple Silicon Mac의 MPS와 **별도로 검증해 보존한 모델/설정/보호 metadata**가 필요하다. Git에는 체크포인트·DINOv2/YOLO 가중치·사진·영상·DB·암호·SDK·완성 웹 빌드를 포함하지 않는다. 앱/서버 폴더는 일반 소스로 포함하며 `.git`이나 원본 다운로드의 참고용 구 서버는 포함하지 않는다. 기존 연구 모델·v2 Lock·Test guard를 덮어쓰거나 모델 다운로드/학습으로 대체하지 않는다.

연구 루트의 원래 모델·보호 metadata 경로를 복원한 뒤 Python 3.12의 별도 환경을 구성한다. 상세 필수 경로와 pinned 런타임은 `apps/mycarrier-app/README.md`, `services/carrier_service/model.py`, `services/carrier_service/detector.py`를 따른다. 재학습과 Test 실행은 필요하지 않다.

```sh
python3.12 -m venv .venv-live
.venv-live/bin/python -m pip install -r apps/mycarrier-app/requirements-live.txt
```

검증한 웹 환경은 Flutter 3.50.1 / Dart 3.14.0이다. 아래 `flutter`는 해당 SDK가 PATH에 있는 것으로 가정한다.

```sh
cd apps/mycarrier-flutter
flutter pub get
flutter test
flutter build web --release --base-href /static/app/ --pwa-strategy=none --no-web-resources-cdn
cd ../..
```

완성 빌드만 공개용 폴더에 복사한다. 다음 예시는 source map/빌드 marker를 제외하며 연구 폴더 전체를 정적 파일로 공개하지 않는다.

```sh
mkdir -p carrier-runs/web-demo-release
rsync -a --exclude='*.map' --exclude='.last_build_id' apps/mycarrier-flutter/build/web/ carrier-runs/web-demo-release/
.venv-live/bin/python scripts/run_live_demo.py --port 8033 --frontend "$PWD/carrier-runs/web-demo-release"
```

접속 암호는 실행기가 만든 `service-data/live-demo-2026-11-23/demo-password.txt`에서만 확인한다. 외부 아이폰 카메라는 HTTPS가 필요하다. 이미 승인된 Cloudflare 중계 범위에서 로컬 `cloudflared`가 준비된 경우 `--tunnel`을 추가할 수 있다. 임시 주소는 Mac/프로세스 종료 시 닫히고 재실행 시 바뀔 수 있다. 실제 사진/로그인 요청이 해당 중계 서비스를 통과한다. 고정 주소·자동 실행·개인별 소유권·실제 푸시 알림은 구현 범위가 아니다.

## 검증 상태

- 최신 기능 수정 당시 Python **359개**와 Flutter **18개**, 총 **377개 통과**. 웹 release 빌드 성공. 분석 error/warning 0, info 6이다. 최신 영수증은 `experiments/photo-five-2026-11-24`에 있다. 이전 521/538/370은 당시 테스트 범위이므로 최신 수와 합산하지 않는다.
- Desktop Chrome에서 합성 PNG 5장 선택 → 각 방향 ROI 확인 → 최종 확인 → 캐리어/사진5장 저장을 실제 관찰했다. 실제 iPhone 파일 선택·자동 촬영·각도/실물 동일성·독립 정확도는 미검증이다.
- 고정 모델/MPS와 생성 JPEG5장의 이전 loopback 기능 검증은 등록 501.36ms, 검색 56.83ms, 재시작 Prototype/사진 SHA 복원 성공이었다. 이는 실물 정확도·아이폰/외부망 전체 지연이 아니다. 영수증은 `experiments/guided-registration-2026-11-24/real-mps-synthetic-smoke.json`이다.
- 기존 MPS 15분 부하 검증은 1,730프레임, 오류0, 중복 알림0이었다. `experiments/live-demo-2026-11-23/runtime-soak-15min.json`을 따른다. 이번 소스 업로드로 해당 실제 모델 검증을 다시 실행하지 않는다.
- HTTPS 로그인/CSRF/Origin·인증 WSS·공개 compiled JS SHA는 확인했다. 품질 gate는 흐림/밝기/박스/안정성을 검사하고 **각도나 같은 실물을 자동 판별하지 않는다**. 수동 ROI fallback과 사용자 확인이 필요하다.
- 여러 캐리어를 등록할 수 있으며 현재 공용 Gallery다. 개수 정책은 변경하지 않았다. Query당 Top-1을 반환한다.

합성 자동 테스트 실행:

```sh
.venv-live/bin/python -m pytest apps/mycarrier-app/tests services/tests scripts/tests/test_live_launcher.py -q
```

독립 데이터 평가·Phase5/v2 Test 재실행·학습·threshold 보정은 이 명령에 포함하지 않는다. 모델·사용자/연구 사진·개인별 상세 영상 분석·DB·인증정보는 이 소스 업로드에서 제외한다. 기존 상세 보고서의 일부 로컬 증빙 링크는 공유 범위 밖이며 파일 부재를 복원 성공으로 취급하지 않는다. 원래 연구/실험 기록은 원격 기준 이력을 보존한다.

## 다음 확인

사용자 아이폰 Chrome/Safari에서 5장 선택/교체/ROI → 안내 자동 촬영/재촬영 → 저장/조회/삭제, 권한 거절·화면 잠금·네트워크 중단/재연결을 확인한다. 미등록 다양성과 5장 Gallery의 별도 검증 후 운영 가능성을 판단한다. iOS/Android 소스 scaffold는 보존했지만 설치 빌드/네이티브 카메라 지원을 확인한 것으로 표시하지 않는다.
