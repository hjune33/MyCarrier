# 기존 Flutter UI를 유지한 실시간 데모

2026-11-23. 기존 앱 소스를 실제로 확보하고 원래 화면 위에 ROI 등록·사진 검색·실시간 촬영·웹 알림을 연결했다. 이전 HTML 데모와 원본 다운로드는 보존했다. 아래 테스트와 실제 실행 범위를 구분한다.

## 원본과 구현

사용자가 지정한 비공개 `hjune33/MyCarrier`는 연결 도구/로그아웃 Chrome에서 열리지 않았지만 로그인된 Safari에서 정상 접근했다. UI의 Code → Download ZIP으로 다음 브랜치를 내려받았다. 로그인·토큰·쿠키를 추출하거나 저장소 권한을 바꾸지 않았다.

- main: 관찰 commit `da029cbeedfd8688f34f84efafdccb5577a309d9`.
- jeongju/mobile-app: 관찰 commit `7d297b6cc85d317b4b36c1af973dad0d89777f77`; main과 같은 화면에 모바일 빌드 지원이 추가되어 구현 기준으로 삼았다.
- jeongju/video-track-search: 관찰 commit `ddfb3019e7d3850d1b9138103cbf51bbac39d606`. 기존 영상 클라이언트의 역할과 검증 한계를 읽었다. 이번 Safari 데모는 이미 구현한 서버/실시간 클라이언트를 재사용한다.

원본 다운로드 위치와 파일별 SHA는 [source-acquisition.json](../experiments/flutter-live-2026-11-23/source-acquisition.json)에 있다. 이 기록은 인증 Safari에서 관찰한 commit과 받은 파일의 로컬 SHA이며, Git 원격 blob SHA와의 독립 동등성 검증으로 확대하지 않는다.

Flutter 작업 사본은 `/Users/junu/MyCarrier/apps/mycarrier-flutter`다. 홈의 남색 헤더·배경·카드·5개 탭(홈/등록/항공편/알림/확인)과 항공편 화면을 재사용했다. 기존 `/Users/junu/MyCarrier/apps/mycarrier-app` 서비스에 연결하며 UI를 HTML로 모사하지 않았다. 새 카메라/알림 패널만 같은 origin의 웹 표면으로 삽입해 기존 Safari 캡처·ticket·재접속·WebSocket 코드를 사용한다. `MyCarrier/` 안의 내려받은 구 서버는 작업 사본의 참고용 원본이며 이번 실행 경로가 아니다.

- `lib/main.dart`: 원래 앱/홈/항공편/목록, 새 알림 배너와 동일한 크기의 앱 내부 표시.
- `lib/carrier_screens.dart`: 공용 데모 로그인, 2장 등록, 사진/카메라 확인, 기존 알림 탭 연결.
- `lib/roi_editor.dart`: 서버의 방향 보정 preview, 탐지 후보 선택, 직접 그리기·이동·크기/수치 조정·명시 확인. 후보를 자동 정답으로 확정하지 않는다.
- `lib/api_service.dart`: 동일 origin, HTTP 상태 검사, CSRF, 시간 초과, URI 인코딩. `/search`의 서버 판단을 사용하며 유사도를 정답 확률이나 % 신뢰도로 표시하지 않는다.
- `lib/browser_panel*.dart`: 같은 origin 카메라/알림 표면, 탭 이동/폐기 시 중단. 네이티브 앱에는 카메라 사용 안내만 표시한다.
- 기존 서버 `flutter_frontend.py`: 완성된 빌드만 public static으로 제공하고 소스/모델/DB/키/symlink가 포함된 폴더는 반려한다. `/notifications`는 저장 이벤트의 현재 모델/Gallery stale 상태와 metadata만 제공한다.
- 기존 `static/live-camera.js`: 영상 처리·투표·중복 방지 코드를 재사용했다. 화면상의 확인 관측 수, 동일 이벤트 카드 중복, 만료된 카메라 목록 표시를 보완했다. 추론/threshold/투표 정책은 바꾸지 않았다.
- `static/flutter-camera.{html,css,js}`: 기존 디자인과 어울리는 카메라/알림 패널. history refresh는 WebSocket cursor를 변경하지 않는다.
- `scripts/run_live_demo.py`: 검증한 `--frontend` 빌드 경로와 선택적 `--flight-api-base`를 받는다. 기존 포트 선점 방어·암호·localhost 바인딩·1 worker를 유지한다.

별도 항공편 인증키가 로컬에 없어 **기존 EC2의 `/arrivals`와 `/flight`만 읽는** 제한된 relay를 선택적으로 연결했다. 편명 외 등록 사진·Gallery·임베딩·카메라 프레임은 EC2에 보내지 않는다. 기존 `http://16.178.148.78:8000`의 배포/DB를 수정하지 않았다.

## 고정 조건과 검증

Last2 seed42 epoch3 SHA `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`, DINOv2 base, ROI 정책, v2 Lock과 두 Test의 결과/guard를 유지한다. 개발 threshold `.7254211227258719`를 유지한다. 학습·Test 실행·threshold 튜닝·유료 GPU·실제 push는 없다. 새 ROI/영상에서 FPIR 목표를 보장하지 않는다.

검증한 Flutter는 전용 SDK **3.50.1 / Dart 3.14.0**이다. 기존 설치 3.29.0은 원본의 최소 Dart 3.13.5를 만족하지 않아 공식 stable SDK를 별도 프로젝트 폴더에 설치했고 기존 SDK는 업그레이드하지 않았다. Flutter 분석에는 error/warning이 없고 원래 Material import의 사용중단 안내 4개가 남는다. 기존 화면을 유지하기 위해 이번 범위에서 UI 패키지 전면 이관은 하지 않았다.

- Python 서비스/앱/영상/실행기 전체 **531개 통과**. 마지막 카메라 표시에 대한 관련 UI **23개 재통과**(중복 집계하지 않음).
- Flutter 화면/API **7개 통과**: 원래 5개 탭/로그인/세션 만료/2장 미완성 반려/ROI 명시 확인·원본 좌표/HTTP 실패/앱 폭 내부 알림·메뉴 비가림·같은 이벤트 재표시 방지.
- 웹 release 빌드 성공. 소스 map과 빌드 marker를 제외한 public 빌드를 별도 불변 디렉터리에 복사한다. 테스트/빌드 초기 실패 기록은 삭제하지 않았다.
- Desktop Chrome에서 합성 사진 native 선택→자동 후보→수치로 영역 높이 수정→각각 확인→다른각도 체크→등록→별도 Query 영역 확인→검색을 실제 수행했다. cosine 1.0000은 **가짜 모델 결과**다. 카메라 권한을 허용하지 않고 거절 안내를 확인했다.
- 같은 합성 서버에 6개 반복 JPEG를 전송해 이벤트1/중복0을 만들고, 실제 Flutter 알림 탭에서 팀 카메라/대상 선택→WebSocket 연결→후보 카드1개와 발견 배너 수신을 관찰했다. 이는 전달 기능 검증이다. 최종 배너의 앱 내부 배치/메뉴 비가림은 Flutter widget test로 검증했다.
- 실제 Last2/MPS는 이전에 허용한 **Train C01/C03의 6장과 사전에 고정된 수동 ROI**만 새 격리 DB에서 사용했다. 모든 연구 사진 요청은 loopback이며 공개 터널로 보내지 않았다. ID1/2, cosine `.8939042164`/`.9149124793`로 기존과 일치했다. 독립 정확도 평가가 아니다.
- 실제 로컬 사진 검색 HTTP 10건 중앙 **173.07ms**, p95 **177.30ms**. 동시4건 중앙 **331.11ms**, p95 **402.17ms**. iPhone 인코딩·외부 네트워크·화면 표시 시간은 포함하지 않는다. 반복 Query 전체 장면 6프레임에서는 모호한 탐지 때문에 알림0이었다. 이 실패를 성공으로 바꾸거나 threshold를 낮추지 않았다.
- 항공편 목록 30개와 한 편명의 상세 `success=true`를 실제 확인했다. 기존 외부 서버가 중단되면 항공편 조회는 실패할 수 있다.

[Python 전체](../experiments/flutter-live-2026-11-23/all-backend-tests-final.xml) · [Flutter 최종 테스트](../experiments/flutter-live-2026-11-23/flutter-tests-release.txt) · [빌드](../experiments/flutter-live-2026-11-23/flutter-build-release.txt) · [Chrome 합성 사용 흐름](../experiments/flutter-live-2026-11-23/desktop-ui-verification.json) · [합성 실시간 알림](../experiments/flutter-live-2026-11-23/synthetic-live-event.json) · [실제 MPS](../experiments/flutter-live-2026-11-23/runtime-mps-initial.json) · [실제 재시작 복원](../experiments/flutter-live-2026-11-23/runtime-mps-restart.json) · [항공편](../experiments/flutter-live-2026-11-23/flight-api-verification.json).

## 공개와 미검증 범위

외부 공개는 사용자가 이미 승인한 Cloudflare 임시 HTTPS 범위와 공용 암호를 유지한다. 신규 등록 사진·JPEG·로그인·썸네일·판정만 중계하며 모델/연구/Test 파일/embedding 원문을 제공하지 않는다. 현재 주소는 [최종 Flutter HTTPS 데모](https://everything-producer-three-tumor.trycloudflare.com)다. HTTPS로 내려받은 compiled JS의 SHA가 로컬 release와 일치했고 로그인·Secure/HttpOnly/SameSite 쿠키·미인증 API 차단·잘못된 Origin 거절·로그아웃 회수·실제 WSS heartbeat를 확인했다. 이 확인에서는 사진 0장/프레임 0개이며 기존 카메라 세션도 변경하지 않았다. 이전 임시 주소는 종료했다. [HTTPS 검증](../experiments/flutter-live-2026-11-23/https-release-verification.json)과 [공개 영수증](../experiments/flutter-live-2026-11-23/publication-verified.json)을 따른다.

실제 iPhone 0대, 새로운 공항 영상/독립 실물 평가0이다. Desktop Safari 26.5에서는 새 앱과 변경하지 않은 기존 EC2 앱이 모두 빈 화면으로 관찰됐다. 소프트웨어 CanvasKit 대조도 같았고 CUA 좌표 조작에서 noWindowsAvailable이 발생해 앱/Safari/자동화 표면 중 원인을 확정하지 못했다. Safari 표시 성공으로 보고하지 않는다. 임시 진단 파일은 제거했으며 렌더러 fallback을 제품에 적용하지 않았다. [관찰 한계](../experiments/flutter-live-2026-11-23/safari-display-limitation.json)를 따른다. Safari의 실제 후면카메라·잠금·방향 전환·발열·외부망·Unknown 거절·여러 물체 교차는 후속 검증이다. Chrome 접근성 overlay를 켠 드래그 조정은 확인하지 못했고 수치 slider 수정·저장은 확인했다. Android/iOS 네이티브 빌드·설치·background·실제 push는 실행하지 않았다. 공용 데모는 개인별 소유권 시스템이 아니다.

## 재개

```sh
cd /Users/junu/MyCarrier
.venv-live/bin/python scripts/run_live_demo.py --port 8033 --frontend /Users/junu/MyCarrier/carrier-runs/flutter-live-2026-11-23/web-v2 --flight-api-base http://16.178.148.78:8000 --tunnel
```

기존 `service-data/live-demo-2026-11-23`의 DB/암호/모델 registry/이벤트를 유지한다. 새 테스트는 새 DB/출력 경로를 쓰고 기존 기록을 초기화하지 않는다. Mac/프로세스가 종료되면 임시 URL이 닫힌다. 소스·작은 영수증은 보존하되 이번 요청으로 commit/push/GitHub 소스 업로드를 수행하지 않는다. 로컬 ZIP과 외부 백업은 구분한다.


## 소스 인계 보존

[로컬 소스 ZIP](../carrier-runs/flutter-live-2026-11-23/mycarrier-flutter-live-source-20261123.zip)은176개 소스 파일/474,394bytes이며 SHA-256 `a8d28b244b7af60b1b3c1a03243202a6ff13660a63c238575be4d551dce2fff6`다. ZIP CRC와 모든 member SHA를 검증했다. 모델·사진·DB·암호·SDK·웹 빌드 바이너리는 제외하며, 독립 실행 모델 패키지나 외부 백업으로 표시하지 않는다. [ZIP 검증](../experiments/flutter-live-2026-11-23/source-snapshot-verified.json)을 따른다.


## 2026-11-24 — 아이폰 Chrome 카메라 시작 및 복귀 수정

사용자가 보고한 환경은 **아이폰 Chrome 웹**이다. 실제 기기의 오류 문구/권한 상태는 아직 수집하지 못했다. 코드에서는 `getUserMedia`와 `video.play()`를 시간 제한 없이 기다려 시작 버튼이 계속 비활성화될 수 있음을 확인했다. iframe이 이 기기의 직접 원인이었다고 확정하지 않는다.

- 기존 5개 탭/색상/등록·사진 검색·알림을 유지한다. 아이폰/iPad의 확인 → 실시간 카메라에는 **카메라 연결** 버튼을 표시한다. 같은 HTTPS origin의 최상위 촬영 화면을 열며, 그 화면에서 사용자가 **촬영 시작**을 직접 눌러 권한을 요청한다. 다른 브라우저의 기존 패널에도 **카메라를 직접 열기**를 제공한다. 촬영·YOLO·Last2·vote·중복 방지 코드는 재사용한다.
- 권한 응답 20초/미리보기 8초 제한, 실패 후 재시도, 늦게 도착한 카메라 stream 정리, 소리 입력 금지와 inline muted preview를 적용했다. 권한 대기 중 잠깐 숨겨지는 상황과 실제 화면 이탈을 구분하고, 숨겨진 화면에서 늦게 허용된 stream은 닫는다. 활성 촬영의 화면 이탈/잠금 중단은 유지한다.
- 세션 확인 10초/API 요청 15초 제한과 최초 접속 오류 후 재확인을 추가했다. iPhone Chrome 권한 거절/다른 앱 사용/장치 없음에 따른 안내를 구분한다. 기기의 권한을 사이트가 대신 변경하지 않는다. iPhone Chrome의 기기 권한이 꺼져 있으면 권한 창 자체가 나오지 않을 수 있다는 [Google 공식 안내](https://support.google.com/chrome/answer/2693767?co=GENIE.Platform%3DiOS&hl=ko)를 참고한다.
- 촬영 화면의 **확인으로**는 `/#/confirm`으로 돌아간다. 첫 web-v3 화면 검증에서 Flutter가 비동기 로그인 확인 전에 URL을 정리해 홈으로 복귀하는 문제를 발견했다. 원래 주소의 탭을 `runApp` 전에 보존하도록 수정해 web-v4에서 실제 확인 탭 복귀를 검증했다. 중간 v3 빌드는 별도 경로에 보존한다.

최종 release는 `/Users/junu/MyCarrier/carrier-runs/camera-fix-2026-11-24/web-v4`, 38개 public 파일/42,388,603 bytes다. `main.dart.js` SHA-256은 `1b8218d924e136556536016946ad8667fafb19cfd4e9d18c57dc7ba28aec8c1c`다. source map/숨김 build marker/소스·모델·DB는 public build에 포함하지 않는다. 기존 web-v2를 덮어쓰지 않았다.

검증 범위:

- 앱 Python 회귀 **161개 통과**, Flutter 화면/API **9개 통과**. 앞선 부분 테스트 30개와 중간 160개/7개 실행은 중복 합산하지 않는다. 권한 시간 초과와 늦은 stream 해제, 재시도, 미리보기 실패, 오래된 시작의 새 stream 비간섭, 초기 세션 네트워크 오류 복구, 확인 탭 복귀를 포함한다.
- Flutter release **빌드 성공**. 분석 error/warning 0, 기존 Material import 사용중단 info 4개는 남아 있다. 초기 개발 도구 캐시 접근 제한으로 분석/테스트가 실패한 실행은 성공으로 세지 않았고 필요한 접근으로 다시 실행했다.
- Desktop Chrome에서 원래 UI → 확인 → 실시간 카메라 → 직접 열기 → 확인으로 복귀를 실제 관찰했다. 별도 loopback 합성 서버이며 실제 모델·사진을 쓰지 않았다. 승인된 이전 HTTPS 화면에서는 카메라 권한 거절 안내와 다시 누를 수 있는 시작 버튼을 확인했다. **실제 iPhone 촬영/실물 매칭 성공은 미검증**이다.
- 최종 HTTPS에서 compiled JS와 카메라 static 4개 SHA, Secure/HttpOnly/SameSite 쿠키, CSRF/Origin 거절, 실제 WSS heartbeat, 고정 MPS 모델/threshold/상태 무결성을 검증한다. 이 검증은 사진0/프레임0이다. 실제 결과는 아래 영수증을 기준으로 삼는다.
- 기존 모델/데이터/결과 등 **5,452개 파일, 6,089,124,166 bytes**의 SHA가 이전 보존 목록과 일치했다. v2 Lock SHA `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`, 연구 Git과 앱 Git의 HEAD/기존 staged diff를 보존했다. Test는 바이트 해시만 읽었으며 추론/학습/threshold 조정은 없다.

현재 주소는 [수정한 HTTPS 데모](https://hopes-costs-fare-nice.trycloudflare.com)다. 기존 암호/등록 DB를 유지하며, 이전 임시 주소는 종료했다. 실행은 기존처럼 서버가 종료되면 터널도 함께 종료되는 방식이다. Mac이나 실행 프로세스가 종료되면 접속할 수 없으며 재시작하면 임시 주소가 달라질 수 있다.

```sh
/Users/junu/MyCarrier/.venv-live/bin/python /Users/junu/MyCarrier/scripts/run_live_demo.py --port 8033 --frontend /Users/junu/MyCarrier/carrier-runs/camera-fix-2026-11-24/web-v4 --flight-api-base http://16.178.148.78:8000 --tunnel
```

이번 빌드/수정 범위는 보고된 **웹 카메라**다. iOS/Android 네이티브 설치 파일은 생성하지 않았고, 현재 native BrowserPanel 안내와 native 인증 쿠키 미연결은 별도 작업이다. 웹 빌드 성공을 native 앱의 카메라 지원/설치 검증으로 확대하지 않는다. Apple 서명 설정과 Android 최신 SDK/JDK도 준비가 필요하다. 실제 iPhone Chrome의 권한 허용·후면 미리보기·촬영/중단·다시 시작·화면 잠금·통신 끊김 확인이 다음 단계다. 기존 threshold의 영상 정확도 보장이나 독립 성능 검증도 주장하지 않는다.

[최종 Python 테스트](../experiments/camera-fix-2026-11-24/app-regression-tests-final.xml) · [Flutter 테스트](../experiments/camera-fix-2026-11-24/flutter-tests-v4.txt) · [빌드](../experiments/camera-fix-2026-11-24/flutter-web-build-v4.txt) · [화면 검증](../experiments/camera-fix-2026-11-24/desktop-ui-verification.json) · [최종 HTTPS](../experiments/camera-fix-2026-11-24/https-verification-final.json) · [카메라 파일 SHA](../experiments/camera-fix-2026-11-24/camera-static-https-verification.json) · [불변성 검증](../experiments/camera-fix-2026-11-24/preservation-verified.json).


## 2026-11-24 — 등록 탭의 5방향 자동 촬영

사용자는 기존 웹의 카메라 연결을 제외하고, 사진 등록을 보존한 채 영상 등록에서 휴대폰 카메라로 정면 → 측면 → 후면 → 상단 → 하단 사진 5장을 저장하도록 요청했다. 추가 확인으로 **동영상 저장 없이 5장만 저장**, **조건 충족 시 자동 촬영**으로 확정했다.

### 사용자 흐름과 구현

확인 탭의 카메라 선택·연결을 제거하고 기존 사진 검색을 유지한다. 독립된 수취대 카메라 페이지/서버/기존 알림 기능은 보존한다. 등록 탭의 기존 사진 2장 선택·ROI 확인·등록은 그대로이며, **영상 등록 · 5방향 자동 촬영**을 추가했다.

새 등록 카메라는 별도 웹페이지나 iframe으로 이동하지 않고 **기존 Flutter 웹의 촬영 화면**에서 열린다. 최상위 페이지의 실제 탭 동작에서 후면 카메라만 요청하며 마이크/동영상 녹화는 요청하지 않는다. `HtmlElementView`의 video를 사용한다. 미리보기의 JPEG 품질 확인을 서버로 보내되 이 중간 프레임은 저장하지 않는다. 조건을 충족한 5장만 최종 확인 후 등록 DB에 저장한다.

- 방향별 제목·가이드·진행률·썸네일, 자동 촬영, 해당 방향 다시 촬영, 이름과 최종 동일 캐리어/방향 확인, 5장 등록을 구현했다. 등록 완료 화면과 홈의 캐리어 목록에서 저장된 사진 5장을 다시 볼 수 있다.
- 유효한 캐리어 1개, 충분한 크기, 화면 가장자리 여유, 기존 흐림/밝기 gate를 검사한다. 품질 ROI 긴 변을256으로 제한하고 기존 Laplacian40/평균밝기40~220을 재사용했다. 이미지 최소 변240/최대1280, 캐리어 box 최소 변100px/면적12%, 가장자리1.5% 여유를 개발용 기준으로 사용한다. **실제 iPhone에서 보정·검증한 기준은 아니다.**
- 연속3개 유효 관측이900ms 이상 이어지고, box 이동/영상 signature가 안정적이면 자동 촬영한다. 중간 관측 간격이2초를 넘거나 품질 실패/연결 지연이 있으면 안정성 판단을 초기화한다. 요청은 단일 진행/650ms 대기이며 응답이2초 이상 오래되면 촬영에 사용하지 않는다. API 대기6초 후 취소, 연속3회 오류 시 중단·재연결을 제공한다.
- 다음 방향까지2초 이상 기다리고 이전 촬영과 장면 변화가 관찰되어야 한다. 비슷한 외형 때문에 장면 변화 판단이 어려우면 사용자가 **안내한 방향으로 바꿨어요**를 누를 수 있다. 이 확인은 품질/안정성 gate를 우회하지 않는다. 동일 raw/pixel/crop/input 사진의 반복은 서버에서 거절한다.
- 현 모델은 정면/후면/위/아래를 분류하지 않는다. **방향과 동일 실물은 사용자 확인이며 `camera_angle_automatically_verified=false`**다. YOLO가 상단·하단을 놓치면 기존 ROI 편집기를 재사용해 사용자가 영역을 지정한 뒤 그 영역에서 품질/안정성을 확인한다. 수동 영역을 자동 탐지 성공으로 기록하지 않는다. box 여유는 잘림 가능성 점검이며 캐리어 전체/가림이 완전히 검증되었다는 의미가 아니다.
- 카메라 권한20초/미리보기8초, 늦은 stream 해제, 화면 이탈/잠금 중단, 방향/화면 크기 변경 시 ROI·안정성 초기화를 처리했다. 화면 폐기 시 sample timer와 진행 중 품질 HTTP도 취소한다. 탭에서 권한 요청을 시작한 후 촬영 화면이 만들어지기 전에 즉시 실패하는 경우도 화면이 오류를 받아 표시한다.

### 저장과 모델

새 등록 정책은 `guided-five-v1`, 품질 정책은 `guided-quality-v1`, 품질 SHA는 `43c50316a50a1561b9729fe8914c7d8998e25bb0ba215408d690bbb0ea60da7e`다. 모델·기존 ROI 전처리는 바꾸지 않았다. 각 사진의 고정 Last2 128D 임베딩을 L2 정규화한 후 **5장 평균을 다시 L2 정규화**한다. 기존 사진2장의 평균 경로는 유지한다. 2장/5장 등록을 구분해 메타데이터·Gallery 호환성을 검증한다. 기존 Score-only threshold `.7254211227258719`는 그대로이며 5장 정책에서 FPIR/정확도를 보장하지 않는다.

`db.py`는 schema2→3의 추가 테이블 `carrier_photos`로 원본 촬영 JPEG5장·view·SHA를 저장한다. 기존 캐리어 행/가중치/전처리를 재작성하지 않는다. 다섯 장 모두 서버 품질·중복 검사를 통과한 뒤 사용자·캐리어·모델 registry·Gallery revision·JPEG BLOB을 한 SQLite transaction으로 저장한다. 실패 시 일부만 등록하지 않는다. 사진 조회는 기존 로그인 보호를 받으며 반환 전 SHA를 검증한다. 캐리어 삭제 시 사진 행도 cascade로 삭제한다. 파일시스템의 물리적 보안 삭제를 주장하지 않는다.

갱신 전 production SQLite의 online backup과 integrity check를 수행했다. 당시 등록은0건/schema2였고 갱신 후0건/schema3, 기존 암호와 SQLite 무결성을 확인했다. 백업은 `service-data/guided-registration-2026-11-24/gallery-before-migration.sqlite3`의 **로컬 보존**이며 외부 백업은 아니다. 모델/원본/DB/비밀은 Git/public build에 넣지 않는다.

### 실제 검증과 제한

- Python 앱/공용 서비스 **353개**, Flutter **17개**, 총 **370개 통과**. 부분16개/중간 실행은 중복 합산하지 않는다. 최종 분석은 error/warning0, Material import의 info4다. 웹 release 성공. 초기 실패 로그도 보존했으며 테스트 응답의 UTF-8 설정/스크롤 선택을 고쳤고, 실제 timer 정리와 권한 오류 전달 문제도 수정했다.
- 자동5단계·품질 반려·장면 변경/안정성·최종 확인 전 저장 금지·단일5장 제출은 **합성 카메라/응답을 주입한 Flutter 테스트**다. 실제 iPhone 촬영으로 표시하지 않는다.
- 실제 고정 Last2/MPS에서는 **생성한 합성 JPEG5장과 명시한 수동 ROI**로, 격리된 loopback DB에서 등록·검색·5장 SHA·프로세스 재시작 후 Prototype/5장 복원을 확인했다. 서버 등록501.36ms/검색56.83ms, 프로세스 RSS663.25MiB(재시작684.14MiB)다. 등록은5장 임베딩을 포함하며 전체 사람 촬영 시간/외부망 지연이 아니다. RSS는 전체 MPS 메모리와 구분한다. 같은 합성 사진 검색의 cosine을 실제 실물 정확도나 확률로 해석하지 않는다. 연구/Test 이미지·추가 학습은0이다.
- Desktop Chrome의390×844 화면에서 원래 메뉴·사진 선택 보존·새 촬영 버튼·정면 안내·진행률·권한 응답 시간 초과 후 재연결·복귀·확인 탭 카메라 제거를 관찰했다. 실제 카메라 권한은 허용하지 않았으며 실제 프레임 전송0이다. 확인한 v1 이후 v2는 시작 오류 전달/문구와 스타일을 보완한 최종 빌드다.
- 최종 HTTPS에서 compiled JS SHA, 로그인/CSRF/Origin, WSS heartbeat, 새 등록/사진 조회 인증, 고정 MPS 모델·상태·threshold를 확인했다. 외부 검증은 사진0/프레임0이며 실제 iPhone 자동 촬영 성공은 아직 미확인이다.
- 이전 보호 목록의 모델·데이터·기존 결과 **5,452개/6,089,124,166bytes SHA 일치**. 기존 v2 Lock/Phase5·10 Test/가중치·ROI 전처리와 이전 기록을 보존했다. Test는 바이트 해시만 읽고 추론/튜닝하지 않았다. Git commit/push·유료 GPU·실제 push 알림도 없다.

주요 변경 파일은 `lib/carrier_screens.dart`, `lib/guided_registration_screen.dart`, `lib/capture_device*.dart`, `lib/guided_capture_gate.dart`, `lib/api_service.dart`, `lib/main.dart`, 서버 `guided_registration.py`, `registration_policy.py`, `main.py`, `db.py`, 기존 Gallery를 연결하는 `carrier_ops.py`/`live_routes.py`다. http는 이미 설치된1.6.0의 취소 가능한 multipart API를 사용하므로 최소 의존성도1.6.0으로 명시했다. 모델/서비스의 고정 코어는 수정하지 않았다.

최종 public 빌드는 `/Users/junu/MyCarrier/carrier-runs/guided-registration-2026-11-24/web-v2`, 38개 파일/42,416,943bytes, compiled JS SHA `81f2f4b3cda0ec3eabb1d3016d7ccdf43ea389cfdc5136bf0b232b70c1a6f43e`다. 현재 [5방향 등록 웹](https://guardian-are-utility-bind.trycloudflare.com)은 기존 암호를 사용한다. 이전 임시 주소는 종료했으며 Mac/프로세스가 종료되면 닫힌다. 이번 구현은 웹 기능이며 native 설치/카메라 지원·실제 푸시는 범위에 포함하지 않는다.

```sh
/Users/junu/MyCarrier/.venv-live/bin/python /Users/junu/MyCarrier/scripts/run_live_demo.py --port 8033 --frontend /Users/junu/MyCarrier/carrier-runs/guided-registration-2026-11-24/web-v2 --flight-api-base http://16.178.148.78:8000 --tunnel
```

다음은 실제 iPhone Chrome에서 권한 허용→5방향 자동 촬영→개별 재촬영→저장/조회→잠금/통신 복구를 확인하고, 별도 촬영 자료에서 품질 gate의 오반려와 5장 Gallery 운영점을 검증하는 것이다. 이미 사용한 Test와 예약 실물 평가 자료는 재사용하지 않는다.

[Python 최종](../experiments/guided-registration-2026-11-24/backend-tests-release.xml) · [Flutter 최종](../experiments/guided-registration-2026-11-24/flutter-tests-v2.txt) · [웹 빌드](../experiments/guided-registration-2026-11-24/flutter-web-build-v2.txt) · [실제 MPS/합성 기능 검증](../experiments/guided-registration-2026-11-24/real-mps-synthetic-smoke.json) · [화면](../experiments/guided-registration-2026-11-24/desktop-ui-verification.json) · [HTTPS](../experiments/guided-registration-2026-11-24/https-verification.json) · [저장 구조 갱신](../experiments/guided-registration-2026-11-24/production-migration-verification.json) · [보존](../experiments/guided-registration-2026-11-24/preservation-verified.json).


## 2026-11-24 — 사진 선택 등록도 5방향으로 변경

사용자 요청으로 웹의 사진 선택 등록을 **정확히5장**, 정면→측면→후면→상단→하단으로 바꿨다. 각 방향의 선택/교체 칸과 0/5 준비 상태, ‘사진5장 선택’ 일괄 선택을 제공한다. 일괄 선택 사진은 이 순서로 방향을 배정하며, 방향별 ROI 확인 화면 제목과 썸네일을 확인·교체한 후 같은 캐리어의 다섯 방향임을 확인해야 등록한다. 각도 자동 판별은 계속 false다. 기존 영상 안내 촬영5장은 유지한다.

서버는 `photo-five-v1`이라는 별도 등록 경로를 기존 `/register`에 추가했다. 업로드 사진5장의 source-bound ROI와 raw/pixel/crop 중복을 검사하고, 기존 고정 Last2의 unit128 임베딩5개를 평균/정규화해 저장한다. 과거2장 API/등록 기록은 호환을 위해 유지한다. 사진수 변경을 캐리어 수 제한 변경으로 확대하지 않았다. JPEG 외 기존 지원 사진 형식도 보존하며 PNG 원본은 byte-identical하게 저장/조회하고 웹 미리보기만 JPEG로 제공하는 것을 검증했다. 사진1장12MiB 상한을 유지하고5장 요청의 전체 body 한도만 확장했으며, custom body limit과 chunked/Content-Length 검증도 유지했다. 모델·ROI 정책·threshold를 바꾸거나 Test를 실행하지 않았다.

검증은 Python359개+Flutter18개=**377개 통과**, Flutter release 빌드 성공이다. 분석 error/warning0·info6(Material4/새 코드 스타일2)다. 초기에5장 body 한도가 사용자 지정 body limit을 덮는 문제를 기존 테스트가 잡아 수정했고 검증 기준은 유지했다. Desktop Chrome390×844의 별도 loopback 합성 서버에서 파일 선택기로 PNG5장 선택→정면/측면/후면/상단/하단 ROI를 각각 확인→5/5 썸네일→최종 확인→캐리어1/사진5장 등록 완료를 실제 관찰했다. 이는 합성 모델/이미지의 기능 검증이며 실제 iPhone 파일 선택이나 실물 정확도 검증은 아니다. 이번 수정으로 실제 모델 사진 추론을 추가 실행하지 않았으며 기존 모델 복원/무결성과 최종 HTTPS MPS 상태를 확인했다.

캐리어 개수 질문은 **조회만 수행**했다. 현재 코드에는1개 제한이 없고 등록마다 새 row를 추가한다. 공용 데모 목록이며 개인 계정별 분리는 없고, 검색은 Query당 Top-1을 반환한다. 변경 전 실제 조회는0개였다. `register_carrier_record/get_carriers/count_carriers/save_user/save_carrier` 함수의 소스가 작업 전과 동일함을 AST source segment 비교로 확인했다. 이 질문을 근거로 등록 개수 정책을 수정하지 않았다.

현재 [사진5장 등록 웹](https://excellent-late-flu-herbs.trycloudflare.com)은 기존 암호를 유지한다. 빌드는 `/Users/junu/MyCarrier/carrier-runs/photo-five-2026-11-24/web-v1`, compiled JS SHA `0fed2fdba1c1fb6e1a2e13543e86bd4e5871238b633474c2593c7d151b3d83ca`다. 최종 HTTPS compiled SHA·로그인·CSRF/Origin·WSS heartbeat·고정 MPS 모델/threshold를 확인했고 외부 검증 사진/프레임은0이다. 기존 production DB는 local online backup 후 사용했고 등록 수/데이터를 지우지 않았다. 보호파일5,452개 SHA 일치다. 임시 주소는 실행 중인 Mac/프로세스에 의존한다.

[서버 테스트](../experiments/photo-five-2026-11-24/backend-tests-final.xml) · [Flutter](../experiments/photo-five-2026-11-24/flutter-tests.txt) · [실제 UI/합성](../experiments/photo-five-2026-11-24/desktop-ui-verification.json) · [등록 개수 읽기 검증](../experiments/photo-five-2026-11-24/carrier-count-status.json) · [HTTPS](../experiments/photo-five-2026-11-24/https-verification.json) · [보존](../experiments/photo-five-2026-11-24/preservation-verified.json).
