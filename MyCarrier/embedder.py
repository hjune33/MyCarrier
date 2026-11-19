"""
embedder.py — 백엔드용 임베더 (준우 파인튜닝 모델 래퍼)

준우가 준 독립 패키지(CarrierEmbedder, DINOv2 Last2, 128차원)를 그대로 사용.
  · 기존 백엔드 인터페이스 유지: embed(img_bgr) → 128차원 L2정규화 float32 numpy
  · main.py / register.py 는 전혀 수정 안 해도 됨 ("from embedder import embed" 그대로)

전제:
  · 준우 패키지 폴더를 MyCarrier/carrier_model/ 로 넣어둔다
    (그 안에 embedder.py, config.json, weights/ 가 그대로 있어야 함)
  · carrier_model/ 안에 빈 __init__.py 가 있어야 패키지로 import 됨
  · 환경 버전이 패키지 요구 버전과 정확히 일치해야 함 (requirements.txt 참고)
"""
import os
import numpy as np

_embedder = None
# 장치: 서버/클라우드는 "cpu" 권장. 맥에서 빠르게 하려면 "auto"(→mps) 가능.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")


def _load():
    global _embedder
    if _embedder is not None:
        return
    from carrier_model.embedder import CarrierEmbedder
    _embedder = CarrierEmbedder(device=EMBED_DEVICE)


def embed(img_bgr):
    """cv2 BGR 이미지(numpy HxWx3) → 128차원 L2정규화 벡터(numpy float32)"""
    import cv2
    from PIL import Image
    _load()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)                 # 준우 임베더는 PIL 입력을 받음
    vec = _embedder.embed(pil)                 # 이미 L2 정규화된 128차원
    return np.asarray(vec, dtype=np.float32)
