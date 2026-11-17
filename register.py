"""
register.py — 등록 파이프라인
  이미지/영상 → 프레임 추출 → 품질 선별 → 임베딩 → 평균 → DB 저장

핵심 설계:
  - 여러 장(또는 영상 프레임) 중 '품질 통과'한 것만 임베딩
  - 통과 벡터들을 평균(mean) → 캐리어 대표 벡터 1개로 저장
  - 통과 프레임이 하나도 없으면 "다시 촬영" 응답
"""
import numpy as np
import cv2

from quality import check_quality
import db


MIN_GOOD_FRAMES = 1   # 최소 이 개수 이상 품질 통과해야 등록 성공


def extract_frames(video_path, every_n=10, max_frames=30):
    """영상 → 프레임 리스트 (every_n 프레임마다 1장)"""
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


def register_carrier(flight_no, images, embed_fn=None):
    """
    flight_no: 편명 (str)
    images:    BGR 이미지(numpy) 리스트
    embed_fn:  이미지→벡터 함수 (기본: embedder.embed). 테스트/교체용으로 주입 가능
    반환: dict (성공 시 carrier_id, 실패 시 사유)
    """
    if embed_fn is None:
        from embedder import embed as embed_fn

    good_vecs, rejected = [], []
    for idx, img in enumerate(images):
        ok, info = check_quality(img)
        if ok:
            good_vecs.append(embed_fn(img))
        else:
            rejected.append({"frame": idx, **info})

    if len(good_vecs) < MIN_GOOD_FRAMES:
        return {
            "success": False,
            "reason": "quality_low",
            "message": "품질 통과 프레임이 부족합니다. 또렷하게 다시 촬영해주세요.",
            "rejected": rejected,
        }

    # 품질 통과 벡터들 평균 → L2 정규화 → 대표 벡터
    mean_vec = np.mean(np.stack(good_vecs), axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm > 0:
        mean_vec = mean_vec / norm

    user_id = db.save_user(flight_no)
    carrier_id = db.save_carrier(user_id, mean_vec)

    return {
        "success": True,
        "carrier_id": carrier_id,
        "user_id": user_id,
        "used_frames": len(good_vecs),
        "rejected_frames": len(rejected),
    }
