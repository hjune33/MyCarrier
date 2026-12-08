"""
register.py — 등록 파이프라인
  이미지/영상 → 프레임 추출 → 품질 선별 → 임베딩 → 평균 → DB 저장
  + 대표 프레임 썸네일(base64)도 저장 → 앱에서 색/모양 확인
  · 편명(flight_no)은 선택 (없어도 등록 가능)
"""
import base64
import numpy as np
import cv2

from quality import check_quality
import db

MIN_GOOD_FRAMES = 1


def extract_frames(video_path, every_n=10, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every_n == 0:
            frames.append(frame)
        i += 1
    cap.release()
    return frames


def make_thumbnail(img_bgr, width=200):
    """대표 프레임 → 작은 JPEG → base64 data URL (앱에서 바로 표시)"""
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (width, max(1, int(h * width / w))))
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _color_name(r, g, b):
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    H, S, V = h * 360, s, v
    # 무채색 먼저
    if V < 0.18:
        return "검정"
    if S < 0.12:
        return "흰색" if V > 0.75 else "회색"
    pastel = (S < 0.40 and V > 0.60)        # 저채도+밝음 = 파스텔(연~)
    # 갈색: 주황 계열인데 탁하고 어두움 (파스텔 아님)
    if (10 <= H < 45) and V < 0.6 and S > 0.4 and not pastel:
        return "갈색"
    if H < 16 or H >= 335:
        base = "빨강"
    elif H < 45:
        base = "주황"
    elif H < 70:
        base = "노랑"
    elif H < 160:
        base = "초록"
    elif H < 200:
        base = "청록"
    elif H < 250:
        base = "파랑"
    elif H < 300:
        base = "보라"
    else:
        base = "분홍"
    if pastel:
        if base == "보라":
            return "연보라"
        if base in ("파랑", "청록"):
            return "하늘"
        if base in ("빨강", "주황", "초록", "분홍"):
            return "연" + base
    return base


def dominant_color(img_bgr):
    """대표 색상(이름, hex) — 배경(무채색) 빼고 '채도 있는 픽셀'의 평균색.
    배경이 흰/회색이어도 캐리어 본연의 색을 잡도록 함."""
    h, w = img_bgr.shape[:2]
    crop = img_bgr[h // 4:3 * h // 4, w // 4:3 * w // 4]   # 중앙 절반
    crop = cv2.resize(crop, (64, 64)).reshape(-1, 3)        # (N,3) BGR
    hsv = cv2.cvtColor(crop.reshape(1, -1, 3),
                       cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    sat = hsv[:, 1] / 255.0
    colored = sat > 0.25                                     # 채도 있는 픽셀
    if colored.sum() > 0.08 * len(crop):
        b, g, r = [int(x) for x in crop[colored].mean(axis=0)]   # 유채색 평균
    else:
        # 무채색(흑/백/회): 중앙 타이트 영역 중앙값 (배경 영향 최소화)
        tight = img_bgr[2 * h // 5:3 * h // 5, 2 * w // 5:3 * w // 5]
        tight = cv2.resize(tight, (16, 16)).reshape(-1, 3)
        b, g, r = [int(x) for x in np.median(tight, axis=0)]
    return _color_name(r, g, b), "#%02x%02x%02x" % (r, g, b)


def _summarize(rejected):
    """반려 프레임들의 주된 문제 요약 (흔들림/어두움/과노출)"""
    blur = sum("흐림" in r.get("fail", "") for r in rejected)
    dark = sum("어두" in r.get("fail", "") for r in rejected)
    over = sum("과노출" in r.get("fail", "") for r in rejected)
    problems = []
    if blur:
        problems.append(f"{blur}장 흔들림(흐림)")
    if dark:
        problems.append(f"{dark}장 어두움")
    if over:
        problems.append(f"{over}장 과노출")
    advice = []
    if blur:
        advice.append("캐리어를 천천히 돌리며 또렷하게")
    if dark:
        advice.append("밝은 곳에서")
    if over:
        advice.append("직사광선·강한 조명을 피해")
    return problems, advice


def register_carrier(flight_no, images, embed_fn=None, account_id=None):
    if embed_fn is None:
        from embedder import embed as embed_fn

    good_vecs, good_imgs, rejected = [], [], []
    for idx, img in enumerate(images):
        ok, info = check_quality(img)
        if ok:
            good_vecs.append(embed_fn(img))
            good_imgs.append(img)
        else:
            rejected.append({"frame": idx, **info})

    if len(good_vecs) < MIN_GOOD_FRAMES:
        problems, advice = _summarize(rejected)
        tip = (" ".join(advice) + " 다시 촬영해주세요.") if advice else "또렷하게 다시 촬영해주세요."
        return {
            "success": False,
            "reason": "quality_low",
            "message": "품질이 낮아 등록하지 못했어요. " + tip,
            "problems": problems,        # 예: ["3장 흔들림(흐림)", "2장 어두움"]
            "rejected_frames": len(rejected),
        }

    mean_vec = np.mean(np.stack(good_vecs), axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm > 0:
        mean_vec = mean_vec / norm

    thumb = make_thumbnail(good_imgs[0])             # 대표 이미지
    color_name, color_hex = dominant_color(good_imgs[0])  # 대표 색상
    user_id = db.save_user(flight_no or None)        # 편명 없으면 None
    carrier_id = db.save_carrier(user_id, mean_vec, thumb, color_name, color_hex, account_id=account_id)

    # 일부 프레임이 흔들림 등으로 제외됐으면 알려주기 (등록은 성공)
    note = None
    if rejected:
        problems, _ = _summarize(rejected)
        if problems:
            note = "일부 프레임 제외됨: " + ", ".join(problems)

    return {
        "success": True,
        "carrier_id": carrier_id,
        "user_id": user_id,
        "used_frames": len(good_vecs),
        "rejected_frames": len(rejected),
        "thumbnail": thumb,                          # 앱에서 바로 표시
        "color_name": color_name,                    # 대표 색상 이름
        "color_hex": color_hex,                      # 대표 색상 hex
        "note": note,                                # 부분 제외 안내 (없으면 null)
    }
