# DINOv2 캐리어 베이스라인 테스트

사용자가 등록한 캐리어 사진과 영상에서 **수동 crop한 캐리어 이미지**를 DINOv2 임베딩으로 비교하는 초기 Re-ID 실험입니다. 객체 탐지(YOLO)나 대규모 벡터 검색(FAISS)은 의도적으로 포함하지 않았습니다.

## 폴더 구조

```text
dinov2-carrier-baseline/
├── reference/
│   ├── bag01/                 # 같은 캐리어의 등록 사진 여러 장
│   │   ├── front.jpg
│   │   └── side.jpg
│   └── bag02/
├── crops/
│   ├── bag01/                 # 정답이 bag01인 테스트 crop 이미지
│   │   └── frame_00001.jpg
│   └── bag02/
├── frames/                    # extract_frames.py의 기본 산출물
├── outputs/                   # main.py 실행 시 생성
├── extract_frames.py
├── main.py
└── requirements.txt
```

`reference/{bag_id}/`에는 한 캐리어당 2~5장의 등록 사진(정면·측면·사선)을 권장합니다. 해당 사진들의 임베딩 평균이 그 `bag_id`의 기준 벡터가 됩니다.

`crops/{bag_id}/`에는 영상에서 잘라낸 캐리어 이미지를 넣습니다. 폴더명은 반드시 그 crop의 실제 정답 캐리어 ID여야 합니다. 예를 들어 영상 속 `bag01`을 잘랐다면 `crops/bag01/`에 넣습니다.

지원 형식은 JPG/JPEG, PNG, BMP, WEBP, TIF/TIFF이며 확장자는 대소문자를 구분하지 않습니다.

## 설치 (Apple Silicon Mac)

프로젝트 폴더에서 가상환경을 만들고 패키지를 설치합니다.

```bash
cd dinov2-carrier-baseline
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch가 Apple Silicon의 MPS를 사용할 수 있으면 자동 선택하고, 사용할 수 없으면 CPU로 동작합니다. 첫 실행에서는 `facebook/dinov2-base` 모델이 다운로드되므로 인터넷 연결이 필요합니다.

## 1. 영상에서 프레임 뽑기

기본값은 초당 3프레임입니다.

```bash
python extract_frames.py videos/test01.mp4
```

원하는 폴더 또는 속도를 지정할 수도 있습니다.

```bash
python extract_frames.py videos/test01.mp4 --output-dir frames/test01 --frames-per-second 3
```

## 2. 수동 crop

`frames/test01/`의 이미지를 미리보기·사진 앱·편집기 등으로 열어 **캐리어 본체가 충분히 보이도록** 자릅니다. 사람, 바닥, 다른 캐리어가 지나치게 많이 포함되지 않도록 하고, 원본 종횡비는 유지해도 됩니다. crop 파일을 실제 정답 ID의 `crops/{bag_id}/`에 저장합니다.

같은 캐리어라도 조명, 거리, 방향, 가림 정도가 다른 장면을 포함하면 실제 환경에서의 분포를 더 잘 확인할 수 있습니다.

## 3. 전체 실험 실행

```bash
python main.py
```

필요하면 배치 크기와 threshold 범위를 조정할 수 있습니다.

```bash
python main.py --batch-size 2 --threshold-start 0.30 --threshold-stop 0.95 --threshold-step 0.01
```

## 결과 확인

실행 뒤 `outputs/`에 다음 파일이 생성됩니다.

- `similarity_results.csv`: 각 crop과 **모든** 등록 캐리어의 cosine similarity. `is_same`은 실제 동일 캐리어 여부입니다.
- `ranking_results.csv`: 각 crop의 Top-1 예측, 점수, 실제 ID, 정답 여부입니다.
- `threshold_metrics.csv`: threshold별 precision, recall, F1, accuracy와 혼동행렬 수치입니다.
- `similarity_histogram.png`: 동일/다른 캐리어 similarity 분포 히스토그램입니다.

콘솔에는 Top-1 accuracy와 최고 F1을 주는 threshold가 출력됩니다. 이 threshold는 이후 “내 캐리어다”라는 판정의 출발점으로 쓰되, 더 많은 실제 환경 데이터로 반드시 다시 검증해야 합니다.

## `videos/`의 회전 영상으로 예비 실험하기

현재 보유한 회전 영상에서 고정된 중앙 영역을 자동으로 잘라 별도 데이터셋을 만들 수 있습니다. 원본 영상과 기존 `reference/`, `crops/`는 변경하지 않습니다.

```bash
python prepare_video_baseline.py --test6-1-identity exclude
python main.py \
  --reference-dir video_baseline_data/reference \
  --crops-dir video_baseline_data/crops \
  --output-dir outputs/video_baseline
```

`test6-1.mp4`가 `test6.mp4`와 같은 실제 캐리어인지 확인되면 `--test6-1-identity same`, 다른 캐리어라면 `--test6-1-identity different`를 사용합니다. 준비 스크립트는 기존 `video_baseline_data/`가 있으면 덮어쓰지 않고 종료하므로, 다른 `--output-root`를 지정해 새 실험을 만드세요.

이 자동 crop은 대략적인 중앙 영역을 사용합니다. 생성된 `video_baseline_data/manifest.csv`와 이미지를 보고 캐리어가 충분히 보이는지 확인해야 합니다. 대부분 같은 촬영본의 앞/뒤 구간을 등록·테스트로 나누기 때문에, 결과는 코드와 특징 비교가 작동하는지 확인하는 **예비 수치**이며 실제 수취대 성능을 나타내지는 않습니다.
