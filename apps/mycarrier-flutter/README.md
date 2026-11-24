# 내캐리어 — 기존 Flutter UI + 로컬 Last2 실시간 데모

> 2026-11-24 현재 웹 기능: 사진 등록과 안내 자동 촬영 모두 정면·측면·후면·상단·하단 5장을 사용합니다. 확인 탭은 사진 검색을 제공합니다. 기존 2장 API는 호환용으로 유지합니다. 아래 예전 설명은 개발 이력이며, 현재 실행 방법과 검증 한계는 [웹 데모 인계 문서](../../docs/web_demo_handoff_2026-11-24.md)를 먼저 확인하세요.


2026-11-23. `hjune33/MyCarrier`의 `jeongju/mobile-app` 원본 화면을 기반으로 확장했다. 홈·등록·항공편·알림·확인의 5개 탭과 기존 디자인을 유지한다.

- 등록: 다른 각도 사진 정확히 2장 → 서버 자동 후보 → 사용자 영역 수정·확인 → 기존 Last2 128차원 normalized mean.
- 확인: ROI 사진 검색과 Safari 실시간 카메라. 등록/검색/영상은 동일 ROI 전처리를 사용한다.
- 알림: 기존 서버의 WebSocket·재연결·중복 방지를 재사용한다. 다른 기기에서 촬영 카메라/대상을 선택할 수 있다. 앱 안의 새 발견 배너는 2초 간격으로 확인한다.
- 웹앱/API는 동일 HTTPS origin이다. 사진·모델은 기존 Mac Studio의 검증된 서비스에서 처리한다. 쿠키·CSRF를 유지하며 임베딩 원문을 웹앱에 내보내지 않는다.
- 모델·가중치·개발 threshold는 변경하지 않았다. 실제 아이폰 촬영 정확도와 공항 성능을 검증한 것은 아니다.

## 로컬 실행

검증한 빌드 환경은 **Flutter 3.50.1 / Dart 3.14.0**이다. 기존 시스템 SDK를 업그레이드하지 않고 연구 프로젝트 전용 SDK를 사용했다.

```sh
cd /Users/junu/MyCarrier/apps/mycarrier-flutter
/Users/junu/MyCarrier/carrier-runs/flutter-live-2026-11-23/sdk/flutter/bin/flutter pub get
/Users/junu/MyCarrier/carrier-runs/flutter-live-2026-11-23/sdk/flutter/bin/flutter test
/Users/junu/MyCarrier/carrier-runs/flutter-live-2026-11-23/sdk/flutter/bin/flutter build web --release --base-href /static/app/ --pwa-strategy=none --no-web-resources-cdn
```

공개용 디렉터리에는 빌드 결과만 복사하며 `.last_build_id`와 `*.map`은 제외한다. 실행기에 원본 소스·연구 폴더를 넣지 않는다. 실제 모델 서버는 `/Users/junu/MyCarrier/apps/mycarrier-app`의 기존 Phase 11/실시간 서비스다. 이 Flutter 사본의 `MyCarrier/` 폴더는 내려받은 당시의 서버 참고본으로 보존했으며 이번 데모에서 실행하지 않는다. 모델·캐시·사진·인증키는 여기에 포함하지 않는다.

```sh
cd /Users/junu/MyCarrier
.venv-live/bin/python scripts/run_live_demo.py --port 8033 --frontend /Users/junu/MyCarrier/carrier-runs/flutter-live-2026-11-23/web-v2 --flight-api-base http://16.178.148.78:8000
```

`--tunnel`을 추가하면 이미 승인된 Cloudflare 임시 HTTPS로 연결된다. 실제 푸시는 지원하지 않는다. Mac과 실행 프로세스가 켜져 있어야 한다. 기존 EC2 서버의 배포 내용과 등록 DB는 수정하지 않았다. 항공편 목록·상세만 기존 서버에서 읽으며 사진·임베딩·Gallery는 전달하지 않는다.

## 사용

1. 접속 암호로 로그인하고 등록 탭에서 같은 캐리어의 다른 각도 사진 2장을 선택한다.
2. 자동 후보가 맞으면 선택하고, 손잡이와 바퀴까지 포함하도록 영역을 수정해 각각 확인한다.
3. 다른 각도 확인을 체크한 뒤 등록한다. 코사인 유사도는 정답 확률이 아니다.
4. 아이폰 Safari에서 확인 → 실시간 카메라 → 촬영 시작. 화면을 벗어나면 촬영이 멈추므로 돌아온 뒤 재개한다.
5. 같은 기기에는 후보 배너가 표시된다. 다른 기기는 알림 탭에서 카메라와 캐리어를 선택하고 알림 연결을 누른다.

정확도·실물 동일성·등록 각도는 자동 검증 완료로 표시하지 않는다. 실제 iPhone 권한·잠금·방향 전환·발열·외부망 전환·새 Unknown 거절 검증은 후속이다. Android/iOS 네이티브 빌드는 이번에 실행하지 않았다. 새 카메라 패널은 Safari/Chrome 웹앱 대상이고 네이티브에서는 사용 안내를 표시한다.

원본 프로젝트 설명은 아래에 보존한다.

---

# naecarrier

A new Flutter project.

## Getting Started

This project is a starting point for a Flutter application.

A few resources to get you started if this is your first Flutter project:

- [Learn Flutter](https://docs.flutter.dev/get-started/learn-flutter)
- [Write your first Flutter app](https://docs.flutter.dev/get-started/codelab)
- [Flutter learning resources](https://docs.flutter.dev/reference/learning-resources)

For help getting started with Flutter development, view the
[online documentation](https://docs.flutter.dev/), which offers tutorials,
samples, guidance on mobile development, and a full API reference.
