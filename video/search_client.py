"""MyCarrier 서버(/search, /notify, /health) HTTP 클라이언트.

임베딩·threshold·알림 판단은 전부 서버(고정 Last2 DINOv2 모델)가 한다.
영상 쪽은 크롭을 보내고 응답만 해석한다 → 모델 가중치가 없는 PC에서도 영상 파트를 돌릴 수 있다.
"""
import time

import cv2
import requests

MIN_SIDE = 32          # 서버 이미지 제한: 한 변 최소 32px
MAX_SIDE = 8192        # 서버 이미지 제한: 한 변 최대 8192px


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
            raise SearchError(res.status_code, body.get("reason", "http_error"), body.get("detail", ""))
        return body

    def health(self):
        return self._json(self.http.get(f"{self.base_url}/health", timeout=self.timeout))

    def search(self, jpeg_bytes, target_carrier_id=None, retries=1):
        """크롭 1장 검색. 409 gallery_changed(검색 중 등록 목록 변경)는 한 번 재시도."""
        data = {} if target_carrier_id is None else {"target_carrier_id": str(target_carrier_id)}
        for attempt in range(retries + 1):
            t0 = time.perf_counter()
            res = self.http.post(f"{self.base_url}/search", data=data, timeout=self.timeout,
                                 files={"file": ("crop.jpg", jpeg_bytes, "image/jpeg")})
            try:
                body = self._json(res)
            except SearchError as e:
                if e.status == 409 and attempt < retries:
                    continue
                raise
            body["_client_ms"] = (time.perf_counter() - t0) * 1000
            return body

    def notify(self, search_id):
        """서버에 저장된 검색 판단 재확인 (등록 목록이 바뀌었으면 is_stale=true)."""
        return self._json(self.http.post(f"{self.base_url}/notify", data={"search_id": search_id},
                                         timeout=self.timeout))
