"""MyCarrier 서버(main 브랜치 MyCarrier/main.py) HTTP 클라이언트.

  GET  /health   서버 상태·threshold·등록 수 (없는 예전 서버면 /carriers 로 대체)
  POST /match    크롭 1장 → 등록 캐리어 중 가장 비슷한 것 + 판정
  POST /notify   트랙 단위로 확정됐을 때 알림 1건 저장 (앱 알림 탭에 표시)

임베딩·threshold 판단은 전부 서버(고정 Last2 DINOv2 모델)가 한다.
영상 쪽은 크롭을 보내고 응답만 해석한다 → 모델 가중치가 없는 PC에서도 영상 파트를 돌릴 수 있다.

/match 응답을 video/decision.py 가 쓰는 공통 형태로 바꿔서 돌려준다:
  {"top1_id", "similarity", "accepted", "notification_recommended", "threshold", "raw"}
"""
import time

import cv2
import requests

MIN_SIDE = 32          # 모델 입력 제한: 한 변 최소 32px
MAX_SIDE = 8192        # 모델 입력 제한: 한 변 최대 8192px


class SearchError(Exception):
    def __init__(self, status, reason, detail=""):
        super().__init__(f"{status} {reason} {detail}".strip())
        self.status, self.reason, self.detail = status, reason, detail


def encode_crop(crop_bgr, quality=92):
    """BGR 크롭 → JPEG bytes. 서버 크기 제한에 안 맞으면 None."""
    h, w = crop_bgr.shape[:2]
    if min(h, w) < MIN_SIDE:
        return None
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        crop_bgr = cv2.resize(crop_bgr, (int(w * s), int(h * s)))
    ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


def to_result(body, target_carrier_id=None):
    """/match 응답 → decision.apply_result 가 쓰는 형태.

    accepted                 : 서버 threshold 이상 (body["match"])
    notification_recommended : accepted 이면서 Top-1 이 내 캐리어(target)
    """
    top1 = body.get("carrier_id")
    accepted = bool(body.get("match"))
    return {
        "top1_id": top1,
        "similarity": body.get("similarity"),
        "accepted": accepted,
        "notification_recommended": (target_carrier_id is not None and accepted
                                     and top1 == target_carrier_id),
        "threshold": body.get("threshold"),
        "raw": body,
    }


class SearchClient:
    def __init__(self, base_url="http://127.0.0.1:8000", timeout=10.0, session=None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.http = session or requests.Session()

    def _json(self, res):
        try:
            body = res.json()
        except ValueError:
            body = {}
        if res.status_code != 200:
            raise SearchError(res.status_code, "http_error", str(body.get("detail", "")))
        return body

    def health(self):
        """{"threshold", "carriers"(개수), "carrier_ids"} — 등록 목록은 target 확인용."""
        carriers = self._json(self.http.get(f"{self.base_url}/carriers", timeout=self.timeout))
        ids = [c["carrier_id"] for c in carriers]
        threshold = None
        res = self.http.get(f"{self.base_url}/health", timeout=self.timeout)
        if res.status_code == 200:              # 예전 서버엔 /health 가 없음 → threshold 모름
            threshold = self._json(res).get("threshold")
        return {"threshold": threshold, "carriers": len(ids), "carrier_ids": ids}

    def search(self, jpeg_bytes, target_carrier_id=None):
        """크롭 1장 판정. 서버에 알림은 남기지 않는다(save_notification=false)."""
        t0 = time.perf_counter()
        res = self.http.post(f"{self.base_url}/match", data={"save_notification": "false"},
                             timeout=self.timeout,
                             files={"file": ("crop.jpg", jpeg_bytes, "image/jpeg")})
        body = self._json(res)
        if not body.get("success"):
            # "이미지를 읽지 못했습니다" / "등록된 캐리어가 없습니다" 등
            raise SearchError(200, "no_result", body.get("message", ""))
        out = to_result(body, target_carrier_id)
        out["_client_ms"] = (time.perf_counter() - t0) * 1000
        return out

    def notify(self, carrier_id, similarity):
        """트랙이 MATCH 로 확정됐을 때 알림 1건 저장 → 주인 앱 알림 탭에 표시."""
        return self._json(self.http.post(
            f"{self.base_url}/notify", timeout=self.timeout,
            data={"carrier_id": str(carrier_id), "similarity": str(similarity),
                  "confidence": "high"}))
