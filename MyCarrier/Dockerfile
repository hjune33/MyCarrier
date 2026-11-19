# 내캐리어 백엔드 + Flutter 웹앱 (Hugging Face Spaces · Docker)
# 준우 파인튜닝 모델(CarrierEmbedder, DINOv2 Last2) 사용 → Python 3.12 고정
FROM python:3.12-slim

# opencv-headless / pillow 가 필요로 하는 시스템 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch 는 CPU 버전으로 (용량·클라우드 CPU 환경)
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# 나머지 의존성 (torch 는 위에서 이미 설치됨)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 앱 코드 전체 복사
#  - main.py, db.py, embedder.py(래퍼), register.py, quality.py
#  - carrier_model/ (준우 패키지: embedder.py, config.json, weights/, __init__.py)
#  - webapp/ (flutter build web 결과물)
COPY . .

# 클라우드는 CPU 사용
ENV EMBED_DEVICE=cpu

EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
