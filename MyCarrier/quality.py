"""
quality.py — 등록 이미지 품질 게이트
- 흐림(초점): 라플라시안 분산이 낮으면 흐린 것
- 밝기: 너무 어둡거나 너무 밝으면 탈락
※ 임계값(THRESHOLD)은 실제 등록용 카메라로 '선명/흐림' 사진 찍어 숫자 비교해서 맞춰야 함.
  아래 값은 시작점일 뿐 — 반드시 네 데이터로 보정할 것.
"""
import cv2
import numpy as np

BLUR_THRESHOLD = 40.0      # 이 값 미만이면 흐림. ★실제 등록 카메라로 선명/흐림 찍어 보정할 것
BRIGHT_MIN = 40            # 평균 밝기 하한 (너무 어두움)
BRIGHT_MAX = 220           # 평균 밝기 상한 (과노출)


def sharpness(img_bgr):
    """선명도 점수 (클수록 선명). 라플라시안 분산."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(img_bgr):
    """평균 밝기 (0~255)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def check_quality(img_bgr):
    """품질 판정. 반환: (통과여부 bool, 사유 dict)"""
    s = sharpness(img_bgr)
    b = brightness(img_bgr)
    reasons = {"sharpness": round(s, 1), "brightness": round(b, 1)}

    if s < BLUR_THRESHOLD:
        reasons["fail"] = "흐림 (다시 또렷하게 촬영)"
        return False, reasons
    if b < BRIGHT_MIN:
        reasons["fail"] = "너무 어두움 (밝은 곳에서 촬영)"
        return False, reasons
    if b > BRIGHT_MAX:
        reasons["fail"] = "과노출 (조명 줄이기)"
        return False, reasons

    reasons["fail"] = None
    return True, reasons
