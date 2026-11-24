# 아이폰 카메라 실시간 캐리어 Re-ID 데모

2026-11-23 (Asia/Seoul). **코드 구현·합성 자동 테스트·실제 로컬 MPS/HTTP·데스크톱 합성 UI를 구분해 검증했다. 실제 아이폰 촬영 정확도는 미검증이며, 외부 HTTPS·WSS는 명시 승인 후 실제 연결을 확인했다.**

사용자가 선택한 현재 로컬 앱·외부 임시 HTTPS·팀 공용 Gallery·아이폰 촬영/별도 웹앱 알림 구성을 구현했다. 외부 공개는 최초 승인 검토 거절 후 목적지·전송 범위에 대한 사용자 명시 승인을 받아 실행했다. 실제 푸시·추가 학습·Test 재평가는 없다.

## 구현한 기능

- 기존2장 등록·unit128→평균→L2 Prototype·고정 Last2 seed42 epoch3를 재사용했다. 3장 연구 정책이나 Max/품질 가중 매칭으로 교체하지 않았다.
- 등록 사진의 YOLO 후보·수동 그리기·이동·크기 조절·키보드 조작·명시적 확인을 추가했다. 후보0개·여러개를 임의 정답으로 확정하지 않는다.
- 방향 보정 RGB에서 ROI좌표+5%여백→긴변224→흰256중앙패딩→고정 processor를 등록/사진검색/영상에 공통 사용한다. 모델 preprocessing SHA는 유지하고 별도 ROI정책 SHA를 기록한다.
- 원본 raw/pixel 보호 검사 후 Crop한다. 다른 원본의 오래된 ROI, Crop/최종입력 중복을 거절한다. 원본은 재인코딩해 덮어쓰지 않는다.
- 기존 전체사진 등록과 구형 모델은 보존한다. 사진검색 모드와 Gallery를 분리하고, 영상에는 현재 ROI정책으로 등록된 자료만 사용한다. 구형 ROI정책도 전체사진 Gallery에 섞지 않는다. 기존 등록에는 원사진 재업로드가 필요하다.
- 후면카메라·무음·playsinline, 최대2fps JPEG/긴변1280/1MiB, 진행 요청1개·최신 대기1개·서버2초 ticket·증가 순번·재연결 segment를 구현했다.
- YOLO11n COCO suitcase28과 기존 IoU/Hungarian을 사용한다. 작은/경계 ROI·과다물체·모호한 연결은 보류한다. Track ID는 임시 표시용이다.
- 같은 Track에서2초 안에250ms 이상 떨어진3관측이 같은 Top1과기존threshold를 통과해야 확인한다. Query벡터 단순평균은 사용하지 않는다. 공백1초·교차·모델/Gallery/ROI/segment 변경은 누적을 비운다.
- 단일 작업자에서 모델을 공유하고 사진 요청 우선·유한 대기열로 처리한다. CPU fallback과 모델 자동 다운로드는 없다.
- WebSocket 대상 구독·이벤트ID·재전달·stale표시·SQLite 복원, 세션당캐리어1회 고유키를 추가했다. 재접속/Track변경/Gallery변경이 중복 알림을 만들지 않는다. 재알림은 새감시를 명시적으로 시작한다.
- 공용 암호 로그인·Secure/HttpOnly/SameSite쿠키·CSRF/Origin·로그아웃/암호교체 회수·시도/용량 제한을 추가했다. 인증된 웹 응답에도 임베딩 원문은 포함하지 않는다.

## 고정 입력·정책

| 항목 | 값 |
| --- | --- |
| Last2 checkpoint SHA | `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973` |
| DINOv2 base SHA | `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` |
| YOLO11n SHA | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| v2 Lock SHA | `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3` |
| ROI policy SHA | `3a914f79729f4e3cd5da715105df92fb1a777de808cc9de481bc3211b880a62d` |
| 기본 Score-only | `0.7254211227258719` |
| 기존 선택 설정 | `0.7070059653125683` |

ROI입력은 새분포다. 원래 Validation 임계값을 유지한 개발 데모이며 영상 FPIR5/10%나 공항 성능을 보장하지 않는다. ROI개선·다중프레임오탐개선도 이번 기능 점검으로 입증하지 않았다.

## 자동·실제 실행 검증

기존 테스트208개를 수정 전 통과했다. 최종 서비스·앱·기존영상 회귀 **521개 통과/실패·오류·skip0**다. 기존 Starlette/httpx TestClient의 사용중단 예고 경고1건은 남는다. 기존 서비스/앱/영상 회귀517개와 실행기 로컬 포트 예약4개로 구성된다. 새 테스트에는 ROI경계/방향/원본연결/중복, 동결·장치·작업큐, 권한·CSRF·쿠키회수, oldROI Gallery혼용, 프레임역순/만료/경합/재접속, 교차/Unknown, Gallery/model변경, 이벤트복원/중복과UI지연응답이 포함된다.

실제 MPS 기능 점검은 **기존 Phase11에서 사용한 Train C01/C03 사진**으로 새 격리 DB에서 수행했다. 정답은 Proxy 라벨 범위이며 새물리적 ID·촬영세션 독립성은 없다. 원본SHA/대표RGB와보호metadata를 확인했다. 모든사진 전송은127.0.0.1뿐이며 외부터널로보내지않았다.

첫자동ROI시도는 C01 등록사진0에서 후보가 없어 등록/새Last2점수 전에 중단했다. 여섯 사진의 탐지 결과와 미리보기를 보존하고, assistant가 캐리어 영역을 눈으로 확인해 수동ROI를 **새Last2매칭점수 전에** 고정했다. 원래 실패를 숨기거나 threshold를 바꾸지 않았다. C03 Query에서는 캐리어 대신 위쪽 배경이 후보로 나와 자동 후보 존재를 탐지 성공으로 집계하지 않는다.

수동ROI 사진 검색에서 C01은 ID1/cosine0.893904, C03은 ID2/cosine0.914912로 개발 기준 수락했다. Train 기능 확인이며 정확도2/2로 해석하지 않는다.

| 실제 로컬 측정 | 표본 | 중앙값 | p95 |
| --- | ---: | ---: | ---: |
| ROI 사진검색 전체HTTP | 10 | 174.41ms | 181.59ms |
| 동시4건 사진검색 전체HTTP | 4 | 338.63ms | 413.43ms |
| 반복 등록사진의 프레임 API(YOLO+Last2+판정) | 6 | 123.40ms | 197.97ms |

별도 정지 Query의 전체장면을6회 반복 전송했을 때는 겹치는3박스로 모두 ambiguous_tracking 보류였고 알림0건이었다. 이 결과도 그대로 보존했다. 알림 전달 자체는 **등록 사진을 의도적으로 재사용한** 별도6프레임으로 확인했다. 세 번째 관측까지 약1.503초에 알림1건 생성, 중복0, 실제 WebSocket 수신을 확인했다. 같은 입력 반복이므로 영상 정확도·등록/Query독립성·오탐 감소의 근거가 아니다. 위시간은 루프백이며 아이폰 인코딩/외부망/화면표시지연을 포함하지 않는다.

서버 종료·새 프로세스 재시작 후 Prototype SHA·Gallery revision·로그인·세션과 알림 이벤트의 replay가 복원됐다. 모델 상태와 checkpoint는 그대로다.

**15분 로컬 MPS 연속 부하도 완료했다.** 900.07초/1,730프레임, 실제 1.922fps, 처리 오류0·복구0·해당 감시 세션 알림1건·중복0이었다. 프레임 HTTP 중앙 116.50ms/p95 122.29ms/최대 1277.75ms였다. 프로세스 RSS 최대 497.06MiB, 첫/마지막 표본 차이는 -211.22MiB였다. RSS는 MPS GPU 메모리 총량이 아니며 GPU 최대값을 별도로 측정했다고 하지 않는다. 매호출 기존 MPS/swap 한도 검사를 통과했다. 등록사진 반복 부하이므로 장시간 실제 영상 정확도나 외부망 안정성 증거는 아니다.

[15분 부하 영수증](../experiments/live-demo-2026-11-23/runtime-soak-15min.json). 세션당 캐리어 고유키를 Gallery변경에도 유지하도록 강화한 최종 코드의 Gallery변경·이관·rollback은 자동 테스트로 검증하며, 최종 프로세스에서도 [모델·Prototype·로그인·이벤트 재복원](../experiments/live-demo-2026-11-23/runtime-final-restart.json)과 [실제 재확인6프레임의 새알림0/중복0](../experiments/live-demo-2026-11-23/runtime-final-dedupe.json)을 확인했다.

- [자동 테스트](../experiments/live-demo-2026-11-23/test-summary.json)
- [실제 ROI·HTTP 측정](../experiments/live-demo-2026-11-23/runtime-initial.json)
- [실제 웹 이벤트 기능](../experiments/live-demo-2026-11-23/runtime-live-event.json)
- [재시작 복원](../experiments/live-demo-2026-11-23/runtime-restart.json)
- [수동ROI 사전 고정](../experiments/live-demo-2026-11-23/manual-smoke-roi-plan.json)
- [자동탐지 실패·복수후보](../experiments/live-demo-2026-11-23/proposal-diagnostic-v1.json)

## 실제 화면과 미검증 범위

Desktop Chrome에서 **합성 모델·합성 이미지**로 실제 파일선택→ROI키보드수정/확인→등록→사진검색을 수행했다. 서버DB에 수정좌표가 전달됐고, legacy모드의 기존전체사진검색도 별도 확인했다. [화면 검증 기록](../experiments/live-demo-2026-11-23/desktop-ui-verification.json)을 따른다. 이 흐름의 cosine1.0은 가짜 벡터 결과이며 실제 Last2 정확도가 아니다.

실제 아이폰0대/새카메라영상0개/독립실물평가0건이다. 권한 거부·화면 잠금·발열·외부망전환·휴대폰표시지연은 실제 iPhone에서 확인해야 한다. 준비한 [평가 프로토콜](../experiments/live-demo-2026-11-23/iphone-acceptance-protocol.json)과CSV는 실행완료표시가 아니다. Known10회중8회·Unknown20회오탐0·3초p95 목표는 아직 평가 전이다. 예약실물5개·미매핑3개 상태를 유지한다.

## 외부 HTTPS 상태

최초 Cloudflare Quick Tunnel 실행은 자동 승인 검토에서 구체적 목적지와 외부 payload 명시 승인 부족으로 거절됐다. 우회하지 않고 로컬 검증을 완료한 뒤 범위를 제시했다. 이후 사용자가 **“Cloudflare 임시 HTTPS 공개 허용”**으로 명시 승인해 실행했다.

현재 주소: [https://operated-routing-dark-clone.trycloudflare.com](https://operated-routing-dark-clone.trycloudflare.com). 공용암호 없이는 API·문서·등록목록에접근할수없고,Origin공격403·HTTPS로그인·쿠키·로그아웃회수·WSS인증heartbeat를실제확인했다. 생성한빈JPEG1개만전송해gallery_empty/탐지0/새알림0을확인했고외부HTTP는약845.54ms였다. 이것은단일합성요청이며아이폰/외부망성능분포가아니다.

공개된범위는암호보호웹앱과새로올리는등록사진·아이폰JPEG·로그인요청·등록썸네일/목록·매칭/웹알림결과가Cloudflare의임시trycloudflare.com주소를경유하는것이다. 모델가중치·기존연구/Test데이터·임베딩원문은제공하지않는다. 연구사진기능점검은끝까지루프백에서만했다.

공식cloudflared2026.11.1의assetSHA와바이너리/실행버전을확인했다. 임시주소는Mac/프로세스가종료되면닫히며다음실행때달라질수있다. 다른서비스가해당로컬포트를쓰고있으면**공개전포트예약단계에서중단**하며,그서비스를실수로공개하지않는다. 사용중포트의터널미생성·상태파일미생성및예약소켓의실제HTTP서빙을4개테스트로확인했다.

[명시승인](../experiments/live-demo-2026-11-23/external-approval.json) · [HTTPS/WSS실제검증](../experiments/live-demo-2026-11-23/external-https-verification.json) · [공개영수증](../experiments/live-demo-2026-11-23/publication-verified.json). 실제아이폰카메라/실물정확도는여전히미검증이다.

## 실행·보존·다음 작업

```sh
/Users/junu/MyCarrier/.venv-live/bin/python /Users/junu/MyCarrier/scripts/run_live_demo.py --port 8033
```

앱은127.0.0.1에만바인딩한다. 새실행DB/암호/로그인은`service-data/live-demo-2026-11-23`에있다. 암호파일내용은보고서/로그/Git에기록하지않는다. 모델은1worker·로컬MPS이며기존 `.venv-phase7`/`.venv-service`를수정하지않았다. 기존root staged작업과앱HEAD를보존하고commit/push는하지않는다.

기존모델·데이터·실험은변경하지않는다. 허용된앱소스·문서·ignore추가외에는구현전SHA로확인하며,projects.md는원본문prefix를보존해결과를추가한다. 전체보존영수증과신규artifactmanifest는최종마감단계에기록한다.

다음은현재HTTPS주소에서실제아이폰과허용된새데모자료로평가하는것이다. 현재같은장면/등록사진반복결과를독립정확도로보고하지않는다. 특히YOLO의누락·배경후보·한캐리어복수박스와보수적교차보류가미탐을늘릴수있다. 새평가결과를보고기존Test나고정threshold를재조정하지않고,후속정책은별도버전으로논의한다. 다카메라·WebRTC/30fps·native background·개별계정·실제push는이번MVP에서제외했다.

[기존 파일 보존](../experiments/live-demo-2026-11-23/preservation-verified.json): 기존5,877파일 중허용한앱/문서/ignore8개와projects추가외5,868파일의SHA가같고,원래projects본문·root Gitindex/stageddiff·두HEAD를유지했다.
