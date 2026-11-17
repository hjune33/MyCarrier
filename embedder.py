"""
embedder.py — 이미지 → 특징 벡터

개발/테스트용으로 가벼운 ResNet18(ImageNet 사전학습, 512차원)을 씀.
  - MacBook Air처럼 GPU 없는 환경에서도 빠르게 돌게 (다운로드 ~45MB)
  - 벡터 차원은 512 (placeholder). 준우 모델로 교체되면 그 차원(예: 768)을 따름.
    DB는 길이에 상관없이 저장되므로 차원이 달라도 동작함.

★ 준우(모델 담당)의 파인튜닝 모델이 나오면 embed() 안쪽만 교체하면 됨.
   인터페이스는 그대로: BGR 이미지(numpy) → L2 정규화된 float 벡터.

준우한테 받을 것 (교체 시):
  - embed(이미지) → 벡터 함수 (전처리 포함이면 제일 편함)
  - 출력이 L2 정규화됐는지 / 벡터 차원
  - 모델 버전 고정 시점 (바뀌면 기존 등록 벡터 전부 재생성 필요)

※ 더 무겁지만 정확한 모델이 필요하면 ResNet50(2048) 또는 ViT-B/16(768)으로 교체 가능.
"""
import numpy as np

_model = None          # 지연 로딩 (첫 호출 때만 모델 올림)
_transform = None


def _load():
    global _model, _transform
    if _model is not None:
        return
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18, ResNet18_Weights
    from torchvision import transforms
    torch.set_num_threads(1)           # OpenMP 충돌로 멈추는 것 방지 (맥 아나콘다)
    _model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    _model.fc = nn.Identity()          # 분류 head 제거 → 512차원 특징
    _model.eval()
    _transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def embed(img_bgr):
    """BGR 이미지(numpy, HxWx3) → L2 정규화된 벡터(numpy float32)"""
    import torch
    import cv2
    _load()
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = _transform(img_rgb).unsqueeze(0)          # (1,3,224,224)
    with torch.no_grad():
        vec = _model(x).squeeze(0).cpu().numpy()  # (512,)
    vec = vec.astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec        # L2 정규화
