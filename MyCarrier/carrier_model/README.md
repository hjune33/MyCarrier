# MyCarrier Last2 — 팀원용 독립 임베딩 패키지

Last2(seed42, epoch3)의 기존 가중치·구조·전처리를 고정한 정지사진 임베딩 패키지입니다. 연구 저장소, 앱 서버, 데이터셋, 학습 코드가 없어도 실행할 수 있습니다. 추가 학습이나 threshold 선택 기능은 없습니다.

## 빠른 실행

ZIP을 **폴더 전체**로 풀고 Python 3.12 환경에서 실행합니다.

```sh
cd MyCarrier-Last2-seed42-epoch3-v1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_package.py --device cpu
```

Apple Silicon Mac은 `--device mps`로도 확인할 수 있습니다. 첫 의존성 설치에는 인터넷이 필요합니다. Python wheel은 ZIP에 포함하지 않으며, 설치가 끝난 뒤 모델 추론은 로컬 파일만 사용하고 모델을 다운로드하지 않습니다.

```python
from embedder import CarrierEmbedder
from PIL import Image

embedder = CarrierEmbedder(device="auto")  # 가능하면 CUDA → MPS → CPU
vector = embedder.embed("/path/to/carrier.jpg")
print(vector.shape, vector.dtype)  # (128,), float32

with Image.open("/path/to/carrier.jpg") as source:
    image = source.convert("RGB")
    try:
        same_vector = embedder.embed(image)
    finally:
        image.close()
```

한 번 생성한 객체를 여러 사진에 재사용하세요. `embed()`는 L2 norm 약1인 독립 `numpy.ndarray`를 반환합니다. 이미지 경로(`str`/`pathlib.Path`)와 PIL 이미지를 받으며 호출자 PIL 객체를 수정하거나 닫지 않습니다. 별도 위치에서 import했다면 `CarrierEmbedder(model_dir="/path/to/추출폴더", device="cpu")`로 지정할 수 있습니다.

## 입력과 출력

- JPEG·PNG·WebP·HEIF/HEIC·AVIF 단일 정지사진을 사용합니다. 영상·애니메이션·MPO는 지원하지 않습니다.
- EXIF 방향 적용 → RGB 변환(투명영역은 흰색 합성) → 짧은 변256, Python `round`, PIL bicubic resize → 중앙224 crop → float32/ImageNet 정규화를 자동 처리합니다.
- 기본 입력 한도는 Phase 11과 같은 사진12MiB·25MP·최소변32·최대변8192pixel입니다. PIL 입력은 파일 바이트 한도 대신 크기를 검사합니다.
- DINOv2 ViT-B/14의 원래 config(`image_size=518`)는 유지합니다. 서비스 입력 crop224와 별개이며 config를 임의로224로 바꾸지 않습니다.
- 최종 LayerNorm CLS → L2(768) → Linear768→128+bias → L2 → 기존 서비스의 추가 L2 순서를 그대로 사용합니다. 기존 마지막2블록·최종 LayerNorm·Head의40개 checkpoint tensor를 모두 복원합니다.
- 출력은 거리 비교용 벡터입니다. cosine 유사도는 정답 확률이 아니며 이 패키지는 수락 threshold나 알림 정책을 결정하지 않습니다.

## 포함 파일과 무결성

```text
embedder.py
config.json
requirements.txt
README.md
verify_package.py
MANIFEST.sha256
VERIFICATION.json
third_party/
weights/
  epoch-003.pt
  dinov2-base/config.json
  dinov2-base/model.safetensors
```

`epoch-003.pt`는 변경하지 않은 원본이며 마지막2블록·최종 LayerNorm·Head의 변경분입니다. **Base 가중치도 반드시 필요**합니다. 원본 checkpoint의 optimizer/RNG/학습 metadata도 바이트 보존을 위해 그대로 들어 있지만 추론 시 복원하지 않습니다. Test 이미지·Test 특징·Test 결과 파일·실물 평가 사진·학습 데이터·인증정보는 전달물에 포함하지 않습니다.

| 파일 | SHA-256 |
| --- | --- |
| epoch-003.pt | `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973` |
| model.safetensors | `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` |
| Base config.json | `f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70` |

`python verify_package.py --files-only`가 내부 파일 SHA를 검사합니다. ZIP 전체 SHA는 ZIP 옆 `.zip.sha256` 파일로 확인합니다. 모델 생성 시에도 고정 SHA와 복원된 전체 모델 상태를 검사하며, 파일이 없거나 변형되면 다른 모델로 대체하지 않습니다.

## 장치별 검증 범위

빌드 결과의 실제 수치·fresh 환경·Phase 11 비교는 `VERIFICATION.json`에 기록합니다. 기존 환경을 참조하지 않는 새 가상환경에서 Train7장+합성4개, 총11개 입력을 검사했습니다. CPU와 MPS 각각 같은 장치의 기존 Phase 11 결과와 **비트 단위 일치(최대 차이0)**이며, 경로/PIL 입력과 전처리 tensor도 동일했습니다. CPU와 MPS 서로 간 최대 성분 차이는 약 `1.64e-6`이었습니다. Python socket 연결도 차단한 상태에서 추론했습니다.

| 장치 | 지원 구현 | 실제 실행 검증 범위 |
| --- | --- | --- |
| CPU | `device="cpu"` | Mac Studio Apple Silicon, Python3.12·고정 requirements |
| MPS | `device="mps"` | 같은 Mac Studio의 PyTorch MPS |
| CUDA | `device="cuda"` / `"cuda:0"` | 이 Mac에는 CUDA 장치/빌드가 없어 실제 실행 미검증 |

명시한 장치가 없으면 오류를 반환하며 조용히 다른 장치로 fallback하지 않습니다. Linux/Windows·다른 CPU·다른 CUDA wheel·다른 dependency 버전까지 검증됐다고 해석하지 않습니다. CUDA 환경에서는 해당 GPU/운영체제의 PyTorch 2.8.0 설치가 먼저 필요하고, 팀원 장치에서 self-test와 수치 확인이 필요합니다. 장치가 달라지면 부동소수점의 작은 차이가 생길 수 있으며 같은 장치/버전의 Phase 11 비교와 구분합니다.

실제 검증에는 허용된 Train 사진과 합성 패턴만 사용했습니다. 사진은 ZIP에 넣지 않았습니다. 이는 추론 구현의 수치 일치·실행 검증이며 새로운 독립 인식 정확도 검증이 아닙니다. 기존 Phase 5/v2 Test와 예약 실물 평가 자료는 후속 개발·튜닝에 사용하지 마세요.

DINOv2 원본·가중치 출처와 Apache 2.0 고지는 `third_party/`를 참고하세요. 패키지 제작은 원래 프로젝트 전체에 새로운 배포 라이선스를 부여하지 않습니다.
