# 실시간 카메라: 캐리어 탐지·추적 → 서버 판정 → 알림 (`video/`)

수취대 카메라 영상에서 캐리어를 찾아, 등록된 **내 캐리어**가 나오면 알림을 보냅니다.

임베딩과 threshold 판정은 모두 **서버(`MyCarrier/main.py`)의 고정 Last2 DINOv2 모델**이 합니다.
영상 쪽은 YOLO로 캐리어를 찾아 **캐리어 부분만 잘라서(크롭)** 서버에 보냅니다.
모델 가중치가 없는 PC에서도 서버 주소만 알면 실행할 수 있습니다.

```
안드로이드 폰(IP 카메라) ─와이파이─▶ PC: YOLO11 + ByteTrack ─▶ 트랙별 크롭 ─▶ POST /match ─▶ 트랙 단위 투표 ─▶ POST /notify
                                     (carrier_tracker.yaml)   (간격·conf·가장자리)  (서버 모델)   (decision.py)    (앱 알림 탭)
```

## 파일

| 파일 | 역할 |
| --- | --- |
| `track_search.py` | 실행 스크립트: 탐지·추적, 크롭 선택, 서버 판정, 알림, 결과 저장 |
| `decision.py` | 트랙 판정 순수 로직 (MATCH / reject, 쿨다운) |
| `search_client.py` | 서버 `/health` `/carriers` `/match` `/notify` 클라이언트 |
| `local_matcher.py` | 맥 판정 모드: 로컬 모델로 판정, 등록 목록·알림은 서버 |
| `browser_source.py` | 브라우저 카메라 입력: 폰에서 링크를 열면 카메라가 됨 (https 터널) |
| `carrier_tracker.yaml` | 수취대 영상에 맞춘 ByteTrack 설정 (`track_buffer: 90` 등) |
| `tests/test_video_decision.py` | YOLO·모델·서버 없이 도는 단위 테스트 |

## 설치

```sh
pip install -r video/requirements-video.txt
```

처음 실행할 때 YOLO 가중치(`yolo11m.pt`, 약 40MB)를 자동으로 받습니다. 가벼운 모델은 `--yolo yolo11n.pt`.

## 아무 폰이나 링크로 카메라 쓰기 (`--source browser`, 추천)

앱 설치·케이블·같은 와이파이 없이, **링크만 열면** 아이폰·갤럭시 모두 카메라가 됩니다.

```sh
brew install cloudflared        # 최초 1회 (https 무료 터널)

python -m video.track_search --source browser --server http://16.178.148.78:8000 \
    --target latest --local-model --show --mac-notify
```

- `--target latest`: **가장 최근 등록한 캐리어**를 자동으로 대상으로 삼습니다. 앱에서 새로 등록하면
  5초 안에 대상이 바뀌므로 프로그램·링크를 다시 띄울 필요가 없습니다. (특정 번호 고정: `--target 27`)
- 링크는 **프로그램이 켜져 있는 동안 계속 유효**합니다. 폰 창을 닫거나 [실험 종료]를 눌러도
  같은 링크로 다시 열면 새 세션으로 이어집니다. 세션이 끝날 때마다 `summary.json`이 중간 저장됩니다.
- 프로그램을 껐다 켜면 링크가 바뀝니다 (무료 터널 주소가 매번 새로 생성됨).

1. 실행하면 터미널에 `https://xxxx.trycloudflare.com/?k=...` 링크가 나옵니다 (약 10~40초).
2. 카메라로 쓸 폰에서 링크를 열고 **[카메라 시작]** → 카메라 권한 허용.
3. 폰을 세워 고정하고 **화면을 켜 둔 채** 둡니다 (브라우저를 내리면 전송이 멈춤).
4. 내 캐리어로 판정되면 PC 알림 + 서버 알림(앱) + **카메라 폰 화면에도** 초록 배너가 뜹니다.

- 폰 브라우저는 **https 에서만** 카메라를 허용해서 터널을 씁니다. 링크는 실행할 때마다 바뀝니다.
- 링크의 `k=` 키가 없거나 다르면 사진을 받지 않습니다 (403).
- 폰이 30초 동안 사진을 안 보내면 그 세션을 끝내고 결과를 저장합니다 (프로그램과 링크는 유지).
- 완전히 끝낼 때는 PC 터미널에서 `Ctrl+C` → 전체 결과 저장.
- 전송: 가로 960px JPEG(약 25KB), 와이파이에서 초당 10~20장.

## 안드로이드 폰을 카메라로 쓰기 (IP Webcam 앱)

1. 폰에 **IP Webcam** 앱(플레이스토어)을 설치하고 맨 아래 **서버 시작**을 누릅니다.
2. 화면에 나오는 주소(예: `http://192.168.0.5:8080`)를 확인합니다. **PC와 같은 와이파이**여야 합니다.
3. PC 브라우저에서 그 주소가 열리는지 먼저 확인합니다.
4. 폰을 수취대 벨트가 잘 보이게 위쪽에 고정하고 충전기를 연결합니다.
   - 해상도는 앱 설정에서 **1280×720** 정도면 충분합니다 (높을수록 느려짐).

## 실행

먼저 앱에서 내 캐리어를 등록하고 `carrier_id`를 확인합니다 (`GET /carriers`로도 확인 가능).

```sh
# 안드로이드 폰 실시간 (화면 표시)
python -m video.track_search --source http://192.168.0.5:8080/video \
    --server http://<서버주소>:8000 --target 3 --show

# 녹화 영상으로 테스트 (결과 영상 저장)
python -m video.track_search --source 수취대.mp4 --server http://<서버주소>:8000 --target 3 --save

# 맥 웹캠
python -m video.track_search --source 0 --target 3 --show --mac-notify

# target 없이: 알림 없이 트랙별 후보만 집계 (모니터 모드)
python -m video.track_search --source 수취대.mp4
```

`--show` 창에서 `q`를 누르면 종료합니다.
결과는 `video_results/`에 저장됩니다: `summary.json`(트랙별 hit/검색 수, 유사도, 알림), `alerts/*.jpg`, `--save` 시 `track_search.mp4`.

실시간 소스(카메라·스트림)는 **항상 가장 최근 프레임만** 처리합니다.
처리가 카메라보다 느려도 화면이 점점 과거로 밀리지 않습니다 (중간 프레임은 버림).

## 판정 모드 두 가지

| | 서버 판정 (기본) | 맥 판정 (`--local-model`) |
| --- | --- | --- |
| 판정하는 곳 | 서버 `/match` (AWS CPU, 1회 약 1.5초) | 이 PC의 MPS/GPU (1회 수십 ms) |
| 필요한 것 | 서버 주소만 | 모델 가중치 (`MyCarrier/carrier_model/weights/`) |
| 등록 목록 | 서버 | 서버 `/carriers` 를 받아와서 사용 (10초마다 새로고침) |
| 알림 | 서버 `/notify` | 서버 `/notify` |

탐지가 2~3초마다 끊기는 실시간 영상에서는, 판정이 빠른 **맥 판정 모드**가 한 트랙 안에서 표를 더 많이 모을 수 있습니다.
판정은 서버와 **같은 모델 패키지, 같은 등록 벡터, 같은 디코딩 경로, 같은 threshold(0.7254)**를 씁니다.
가짜 임베더로 같은 크롭 6개를 비교했을 때 서버 결과와 6/6 일치했습니다.

```sh
python -m video.track_search --source http://192.168.0.5:8080/video \
    --server http://<서버주소>:8000 --target 3 --show --local-model
```

- 서버 threshold를 바꿨다면 `--threshold` 로 같은 값을 넣으세요.
- 가중치 파일은 Git에 없습니다. 준우님 패키지 ZIP이나 서버의 `carrier_model/weights/` 를 복사하세요.
- 모델 패키지는 `torch==2.8.0` 등 고정 버전이 아니면 실행을 거부합니다 (`requirements-video.txt` 참고).

판정 요청은 어느 모드든 **백그라운드**에서 처리합니다. 판정을 기다리는 동안에도 화면·탐지·추적은 계속 돕니다.
(`--max-inflight`: 동시에 진행할 판정 수, 가득 차면 그 프레임 크롭은 건너뜀. 화면의 `*` = 판정 진행 중)

## 판정 규칙

- 크롭 1장에 대해 서버 `/match`가 **threshold 이상**이고 **Top-1이 `--target`**이면 **hit**입니다.
  이때 `save_notification=false`로 보내서 크롭마다 알림이 쌓이지 않습니다.
- 같은 트랙은 `--judge-interval`(기본 **0.2초**)마다 1번 판정합니다 (프레임 수가 아니라 시간 기준).
  트랙이 금방 끊기는 실시간 영상에서 끊기기 전에 2번 이상 판정받도록 0.5초 → 0.2초로 줄였습니다 (live5: 판정 1번만 받고 끊긴 트랙이 27%).
- **최근** `--window`(기본 6)번 판정 중 hit가 `--min-votes`(기본 2)회 이상이고 비율이 `--min-hit-ratio`(기본 0.5) 이상이면 **MATCH**입니다.
  최근 판정만 보므로, 화면에 들어오는 중이나 가려진 순간의 실패가 뒤의 판정을 깎아먹지 않습니다.
- MATCH가 되면 `/notify`로 서버에 알림 **1건**을 저장합니다 → 주인 앱 **알림 탭**에 표시됩니다.
- `--reject-after`(기본 6)회 이상 판정했고 첫 판정부터 `--reject-min-sec`(기본 **5초**)가 지나도 MATCH가 아니면 reject,
  그 트랙은 더 이상 판정하지 않습니다. (맥 판정은 빨라서 횟수만 보면 2~3초 만에 포기하던 문제 수정)
- 실행 중 `--target` 캐리어가 서버에서 지워지면 화면·폰·콘솔에 경고합니다 (재등록하면 번호가 바뀌므로 새 번호로 다시 실행).
- 알림 후 `--cooldown`(기본 30초) 동안은 다른 트랙이 MATCH돼도 알림을 생략합니다 (같은 캐리어인데 트랙 ID만 바뀐 경우).
- 실제 푸시(FCM)는 아직 없습니다. 앱 알림 탭, 콘솔, macOS 알림(`--mac-notify`), webhook(`--webhook`)을 지원합니다.

서버 threshold는 `MyCarrier/main.py`의 `MATCH_THRESHOLD`(기본 0.7254, 환경변수로 변경 가능)입니다.

## 결과 파일 (`--out` 폴더)

| 파일 | 내용 |
| --- | --- |
| `summary.json` | 전체 요약: 트랙별 상태·판정 수·최고 유사도, 알림 목록 |
| `judgments.csv` | **판정 1건마다 한 줄**: 시각, 트랙, 첫 판정 후 경과 초, 유사도, Top-1, hit 여부 |
| `crops/` | 판정한 크롭 사진. 이름에 결과가 붙음: `t3_02_1.2s_0.810_hit.jpg` (`--no-crops`로 끔) |
| `alerts/` | 알림 보낸 트랙의 대표 사진, 알림 순간 화면(`screen_*.jpg`, `--show`/`--save` 시) |
| `camera_link.txt` | `--source browser`에서 만든 폰 링크 |

`Ctrl+C`나 폰 페이지의 **[실험 종료]** 버튼으로 끝내도 결과가 저장됩니다.

## 검증 상태와 한계

- 단위 테스트 24개 통과 (`python -m pytest video/tests`).
- 연결 테스트: 실제 `main.py` 서버 + **가짜 임베더(색 히스토그램)** + YOLO11n으로,
  탐지 → 추적 → `/match` → MATCH → `/notify` → 서버 알림 1건 저장까지 오류 없이 동작하는 것을 확인했습니다.
- 실제 Last2 모델 + 맥 판정 + 폰 링크 카메라로 실내 실험을 했습니다 (수취대 벨트 아님).
  판정 1회 평균 63ms, 대상 캐리어 3개에서 알림 7건, 대부분 처음 보인 뒤 0.4~4초 안에 알림.
  **실제 수취대 환경에서는 아직 검증하지 않았습니다.** 등록 사진과 카메라 시점이 다르면 유사도가 임계값에 못 미칠 수 있습니다.
- 등록은 정면/옆면 사진이고 수취대 카메라는 위에서 내려다보는 시점이라, 시점 차이로 유사도가 낮게 나올 수 있습니다.
- COCO `suitcase`(28)·`handbag`(26)·`backpack`(24) 클래스로 탐지합니다. 캐리어가 탐지되지 않으면 `--conf`를 낮춰 보세요.
