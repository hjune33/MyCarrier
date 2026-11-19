# 영상 탐지·추적 → 사진 검색 연동 (`video/`)

Phase 11 README의 "다음 영상 통합" 단계를 구현했습니다:
**영상 탐지·추적 → 추적 ID별 사진 선택 → 현재 `/search` API → 시간상 중복·오탐 제어**.

임베딩·threshold·알림 판단은 모두 **서버의 고정 Last2 DINOv2 모델**이 합니다.
영상 쪽은 YOLO로 크롭만 만들어 보내기 때문에 모델·threshold를 따로 갖지 않습니다.
그래서 모델 가중치가 없는 PC에서도 서버 주소만 알면 실행할 수 있습니다.

```
카메라/영상 ─▶ YOLO11 + ByteTrack ─▶ 트랙별 크롭 선택 ─▶ POST /search ─▶ 트랙 단위 투표 ─▶ POST /notify 재확인 ─▶ 알림
                (video/carrier_tracker.yaml)  (stride·conf·가장자리)   (서버 모델)      (video/decision.py)    (stale 확인)    (쿨다운)
```

## 파일

| 파일 | 역할 |
| --- | --- |
| `track_search.py` | 실행 스크립트: 탐지·추적, 크롭 선택, 검색, 알림, 결과 저장 |
| `decision.py` | 트랙 판정 순수 로직 (MATCH / reject, 쿨다운) |
| `search_client.py` | `/health` `/search` `/notify` HTTP 클라이언트 (409 재시도, 크롭 크기 제한) |
| `carrier_tracker.yaml` | 수취대 영상에 맞춘 ByteTrack 설정 (`track_buffer: 90` 등) |
| `../tests/test_video_decision.py` | YOLO·모델·서버 없이 도는 단위 테스트 |

## 실행

1. 서버 실행 (상위 README의 "로컬 시작"을 따름. 연구 checkout과 가중치가 필요함)
2. 앱 화면에서 내 캐리어를 사진 2장으로 등록하고 `carrier_id`를 확인
3. 영상 클라이언트 실행 (앱 저장소 루트에서)

```sh
pip install -r video/requirements-video.txt

python -m video.track_search --source 수취대.mp4 --target 3 --save
python -m video.track_search --source 0 --target 3 --show --mac-notify     # 웹캠
python -m video.track_search --source 수취대.mp4                              # 모니터 모드 (알림 없음)
python -m video.track_search --source 수취대.mp4 --target 3 --server http://<서버IP>:8000
```

결과는 `video_results/`에 저장됩니다: `summary.json`(트랙별 hit/검색 수, 유사도, 알림), `alerts/*.jpg`, 그리고 `--save`를 주면 `track_search.mp4`.

## 판정 규칙

- 한 크롭에 대한 서버 응답에서 `notification_recommended=true`(개발 threshold 수락 + Top-1 = target)이면 **hit**로 셉니다.
- 트랙의 hit가 `--min-votes`(기본 2)회 이상이고 hit 비율이 `--min-hit-ratio`(기본 0.5) 이상이면 **MATCH**입니다.
- MATCH가 되면 마지막 hit의 `search_id`로 `/notify`를 다시 호출해서, 그 사이 등록 목록이 바뀌었는지(stale) 확인한 다음 알림을 보냅니다.
- `--reject-after`(기본 6)회 검색해도 MATCH가 안 되면 reject 처리하고, 그 트랙은 더 이상 검색하지 않습니다(서버 부하 절약).
- 알림 후 `--cooldown`(기본 30초) 동안은 다른 트랙이 MATCH돼도 알림을 생략합니다(같은 캐리어인데 트랙 ID만 바뀐 경우로 봄).
- 실제 푸시는 보내지 않습니다. 콘솔, macOS 알림(`--mac-notify`), webhook(`--webhook`)만 지원합니다.

## 검증 상태와 한계

- `tests/test_video_decision.py`: 판정·쿨다운·크롭 크기·409 재시도 단위 테스트 8개 통과.
- 연결 smoke test: `수취대0.3m:s.mp4`(480프레임)에서 YOLO 추적, `/search`, `/notify`, 알림 흐름이 오류 없이 동작하는 것을 확인했습니다.
  이때 서버는 **색 히스토그램을 쓰는 가짜 서버**였습니다. 실제 Last2 모델로는 아직 실행하지 않았으므로,
  **인식 정확도·threshold의 적절성은 검증되지 않았습니다.**
- 크롭을 프레임마다 동기 HTTP로 보내기 때문에, 실제 모델의 처리 시간에 따라 실시간 카메라에서는 프레임이 밀릴 수 있습니다.
  `--stride`로 검색 빈도를 조절하세요.
- 등록은 정면/옆면 사진이고 수취대 카메라는 위에서 내려다보는 시점이라, 시점 차이로 유사도가 낮게 나올 수 있습니다.
  실제 수취대 영상으로 검증이 필요합니다.
