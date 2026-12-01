"""맥 판정 모드 (--local-model): 크롭 판정을 서버 대신 이 PC에서 한다.

서버(AWS CPU) 판정은 1회 약 1.5초라서, 탐지가 2~3초마다 끊기는 실시간 영상에서는
한 트랙이 판정을 1~2번밖에 못 받는다. 같은 모델을 맥 GPU(MPS)에서 돌리면 1회 수십 ms.

서버와 '똑같이' 판정하도록 맞춘 것
  · 모델      : 서버와 같은 고정 Last2 패키지(MyCarrier/carrier_model, 가중치 SHA 검증)
  · 등록 벡터 : 서버 GET /carriers 의 embedding 을 그대로 사용 (주기적으로 새로고침)
  · 전처리    : 크롭 JPEG → cv2.imdecode(IMREAD_REDUCED_COLOR_2, 1/2 축소) → RGB → PIL → embed
                (서버 main.py _decode_image 와 같은 경로)
  · 판정      : top1 코사인 >= threshold  (기본값 = 서버 main.py 의 MATCH_THRESHOLD)

서버에는 MATCH 확정 시 POST /notify 알림 1건만 보낸다 → 예전 서버여도 알림이 쌓이지 않음.
SearchClient 와 같은 인터페이스(health / search / notify)라서 track_search 는 그대로 쓴다.
"""
import os
import sys
import threading
import time

import cv2
import numpy as np

from video.search_client import SearchClient, SearchError, to_result

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.path.join(REPO, "MyCarrier", "carrier_model")
DEFAULT_THRESHOLD = 0.7254211227258719      # MyCarrier/main.py MATCH_THRESHOLD 기본값과 같게 유지
EMBED_DIM = 128


def load_embedder(model_dir=DEFAULT_MODEL_DIR, device="auto"):
    """서버와 같은 CarrierEmbedder 를 연다. 가중치가 없거나 SHA 가 다르면 여기서 에러."""
    parent = os.path.dirname(os.path.abspath(model_dir))
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from carrier_model.embedder import CarrierEmbedder
    return CarrierEmbedder(model_dir=model_dir, device=device)


def decode_like_server(jpeg_bytes):
    """서버 main.py _decode_image 와 같은 디코딩: bytes → cv2 BGR(가로세로 1/2) → RGB PIL.
    서버가 메모리 절약용으로 IMREAD_REDUCED_COLOR_2 를 쓰므로 똑같이 맞춘다. 서버가 바뀌면 같이 바꿀 것."""
    from PIL import Image
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        return None
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


class LocalMatcher:
    """SearchClient 대체: 판정은 로컬 모델, 등록 목록·알림은 서버."""

    def __init__(self, server, embed_fn, threshold=DEFAULT_THRESHOLD, gallery_refresh=10.0,
                 timeout=10.0, session=None):
        self.server = SearchClient(server, timeout=timeout, session=session)
        self.embed_fn = embed_fn                 # PIL → 128차원 단위 벡터
        self.threshold = float(threshold)
        self.gallery_refresh = gallery_refresh
        self._lock = threading.Lock()
        self._ids, self._vecs, self._loaded_at = [], np.zeros((0, EMBED_DIM), np.float32), -1e9
        self.skipped_dims = 0

    def _refresh_gallery(self, force=False):
        """서버 등록 벡터를 받아온다. 앱에서 새로 등록하면 gallery_refresh 초 안에 반영."""
        if not force and time.perf_counter() - self._loaded_at < self.gallery_refresh:
            return
        res = self.server.http.get(f"{self.server.base_url}/carriers", timeout=self.server.timeout)
        carriers = self.server._json(res)
        ids, vecs, skipped = [], [], 0
        for c in carriers:
            v = np.asarray(c["embedding"], dtype=np.float32)
            if v.shape != (EMBED_DIM,):          # 예전 모델(ResNet18 등)로 등록된 벡터는 비교 불가
                skipped += 1
                continue
            ids.append(c["carrier_id"])
            vecs.append(v)
        with self._lock:
            self._ids = ids
            self._vecs = np.stack(vecs) if vecs else np.zeros((0, EMBED_DIM), np.float32)
            self._loaded_at = time.perf_counter()
            self.skipped_dims = skipped

    def health(self):
        self._refresh_gallery(force=True)
        with self._lock:
            ids = list(self._ids)
        return {"threshold": self.threshold, "carriers": len(ids), "carrier_ids": ids,
                "skipped_other_model": self.skipped_dims}

    def search(self, jpeg_bytes, target_carrier_id=None):
        t0 = time.perf_counter()
        try:
            self._refresh_gallery()
        except Exception as e:                   # 서버가 잠깐 안 돼도 마지막 목록으로 계속 판정
            print(f"   등록 목록 새로고침 실패(이전 목록 사용): {e}")
        with self._lock:
            ids, vecs = list(self._ids), self._vecs
        if not ids:
            raise SearchError(200, "no_result", "등록된 캐리어가 없습니다. 먼저 등록하세요.")
        image = decode_like_server(jpeg_bytes)
        if image is None:
            raise SearchError(200, "no_result", "이미지를 읽지 못했습니다.")
        try:
            query = np.asarray(self.embed_fn(image), dtype=np.float32)
        finally:
            image.close()
        sims = vecs @ query                      # 둘 다 L2 정규화 → 내적 = 코사인 (서버와 같음)
        best = int(np.argmax(sims))
        sim = float(sims[best])
        body = {"success": True, "match": sim >= self.threshold, "similarity": sim,
                "threshold": self.threshold, "carrier_id": ids[best]}
        out = to_result(body, target_carrier_id)
        out["_client_ms"] = (time.perf_counter() - t0) * 1000
        return out

    def notify(self, carrier_id, similarity):
        return self.server.notify(carrier_id, similarity)
