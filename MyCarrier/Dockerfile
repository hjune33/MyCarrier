# 내캐리어 백엔드 + Flutter 웹앱 (Hugging Face Spaces · Docker)
FROM python:3.10-slim

# opencv-headless / pillow 가 필요로 하는 시스템 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 파이썬 의존성 먼저 (캐시 활용)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 앱 코드 전체 복사 (main.py, db.py, embedder.py(ResNet18), register.py,
#  quality.py, 그리고 flutter build web 결과물인 webapp/ 폴더까지)
COPY . .

# 모델 가중치를 빌드 시 미리 받아두면 첫 요청이 빨라짐 (선택)
RUN python -c "import torchvision; torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)" || true

# HF Spaces 는 7860 포트를 사용
EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
