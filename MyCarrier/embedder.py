"""
embedder.py — 이미지 → 특징 벡터 (ResNet18, 백엔드용)
  · torchvision ResNet18, fc=Identity → 512차원
  · base(아나콘다) 환경에서 가볍고 빠르게 동작
  · DINOv2 검증은 embedder_dino.py / test_dino.py 로 따로 진행

백엔드(main.py)가 import 하는 건 이 파일이다.
"""
import numpy as np

_model = None
_tf = None


def _load():
    global _model, _tf
    if _model is not None:
        return
    import torch
    import torchvision
    from torchvision import transforms
    torch.set_num_threads(1)
    m = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.DEFAULT
    )
    m.fc = torch.nn.Identity()   # 분류층 제거 → 512차원 특징 벡터
    m.eval()
    _model = m
    _tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


def embed(img_bgr):
    """BGR 이미지(numpy, HxWx3) → L2 정규화된 벡터(numpy float32, 512차원)"""
    import torch
    import cv2
    _load()
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = _tf(img).unsqueeze(0)
    with torch.no_grad():
        vec = _model(x)[0]
    vec = vec.cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec
