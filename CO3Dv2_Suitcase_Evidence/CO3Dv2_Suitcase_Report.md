# CO3Dv2 Suitcase 데이터셋 조사 보고서

조사일: 2026-10-14 (한국시간)  
단계: Phase 1 — 데이터셋 정밀 조사  
대상 배포본: 공식 `main`의 `co3d/links.json`이 지정하는 `co3dv2_231130`  
프로젝트: DINOv2 기반 공항 수하물 재식별 시스템

## 1. 핵심 결론

**CO3Dv2 Suitcase는 시점 변화에 대한 재식별 보조 평가에 조건부로 권장한다. 전체 데이터를 받을 필요는 없다.** 실제 공식 메타데이터와 ZIP 중앙 디렉터리를 직접 분석해 아래를 확인했다.

- 배포된 이미지 파일 및 고유 메타데이터 이미지 경로: **136,667개**.
- 그중 공식 `test_unseen` 이미지 **152개는 전부 검은색 자리표시자**다. 152개를 소규모로 추출해 픽셀 최솟값·최댓값을 검사했다. 이를 제외한 프레임 기록은 **136,515개**다. 이 수량을 전체 품질 검수가 끝난 유효 이미지 수로 해석하면 안 된다.
- 시퀀스: **742개**. 서로 다른 실물 캐리어 수는 **미확인**이다. 시퀀스 ID를 임시 재식별 ID로 쓸 수 있지만, 시퀀스 간 같은 실물의 중복 여부를 보장하는 ID는 없다.
- 시퀀스당 평균: 전체 파일 기준 **184.1873장**. 최소 **3장**, 최대 **204장**, 중앙값 **202장**. 실물 캐리어당 평균은 계산할 수 없다.
- 전체 Suitcase 압축 파일: **119,852,595,811 bytes = 119.853 GB = 111.621 GiB**.
- 압축 해제된 내부 파일의 논리적 크기 합계: **120,735,276,609 bytes = 120.735 GB = 112.443 GiB**. 전체 압축 해제를 실행한 값은 아니며, ZIP 엔트리의 `uncompressed size`를 직접 합산한 값이다.
- `suitcase_000.zip`은 이미지가 없는 **26,545,940 bytes의 메타데이터 묶음**이다. 이것만으로 정확한 프레임·시퀀스 집계가 가능했다.
- HTTP Range를 이용해 ZIP 목록과 원하는 JPEG·PNG만 추출하는 데 성공했다. 조사용으로 12개 시퀀스의 이미지 36장·마스크 12장을 확보했고, 모델 학습·추론은 하지 않았다.
- `singlesequence`는 Suitcase **3개 시퀀스·606개 파일**뿐이며, 그중 비공개 자리표시자 100개를 제외하면 506개 프레임 기록이다. 기능 점검에는 가능하지만 주요 재식별 평가에는 너무 작다.

**중요한 판단:** 새로운 캐리어 시퀀스를 확보하는 데는 유용하지만, 같은 시퀀스 안에서는 촬영 세션·배경이 공유된다. 따라서 기존 실험의 동일 영상 기반 평가 한계를 완전히 해결하지 않는다. CO3Dv2 성능만으로 공항 일반화 성능이나 파인튜닝 필요성을 확정하지 않는다.

## 2. 공식 데이터셋 개요

CO3D는 실제 물체를 여러 시점에서 촬영하고 카메라·전경 마스크·깊이·점군 정보를 제공하는 3D 재구성 및 새로운 시점 합성용 데이터셋이다. 재식별 전용 데이터셋은 아니다.

공식 저장소 `main`은 **CO3Dv2**, `v1` 브랜치는 원본 CO3D다. 공식 Meta 소개·다운로드 페이지의 18,619개 영상, 약 150만 프레임, 약 1.4TB 및 `CO3D_suitcase.zip` 설명은 원본 배포 안내이므로 본 보고서의 v2 Suitcase 통계로 사용하지 않았다. v2 다운로드 목록은 `co3dv2_231130/suitcase_000.zip`부터 `_006.zip`까지를 지정한다.

조사 중 README는 링크 파일을 `dataset/links.json`으로 안내하지만, 실제 경로는 **`co3d/links.json`**이었다. 최초 안내 경로 요청의 404를 확인한 후 공식 저장소 트리와 다운로드 코드로 올바른 경로를 확인했다. Meta 다운로드 페이지를 직접 열었을 때는 사이트 메뉴만 추출되었으나, 검색에 노출된 공식 페이지의 원본 설명과 공식 ZIP 안의 라이선스는 확인할 수 있었다.

출처: [공식 저장소](https://github.com/facebookresearch/co3d), [v1 브랜치](https://github.com/facebookresearch/co3d/tree/v1), [v2 다운로드 목록](https://github.com/facebookresearch/co3d/blob/main/co3d/links.json), [Meta 다운로드 페이지](https://ai.meta.com/datasets/co3d-downloads/).

## 3. 실제 이미지 수 및 개체 수

아래 수량은 논문이나 다른 연구의 실험 이미지 수를 가져온 값이 아니라 **이번 조사에서 직접 집계한 값**이다.

| 항목 | 실제 확인 결과 | 근거 |
| --- | --- | --- |
| 전체 이미지 수 | 136,667개 JPEG 엔트리·136,667개 고유 이미지 경로 | `frame_annotations.jgz` 및 `_001`~`_006` ZIP 중앙 디렉터리 교차 대조 |
| 비공개 자리표시자 제외 프레임 수 | 136,515개; 전체 품질 검수 전 | `meta.frame_type == test_unseen` 152개 제외, 152개 전부 검은색임을 픽셀 검사 |
| 전체 시퀀스 수 | 742개 | `sequence_annotations.jgz` 742건, 고유 `sequence_name` 742개; frame 쪽도 동일 |
| 실제 캐리어 개체 수 | **미확인** | 전역 물리적 개체 ID 및 시퀀스 간 중복 매핑 없음 |
| 시퀀스당 평균 이미지 수 | 전체 184.1873장; 비공개 제외 183.9825장 | 각각 136,667 ÷ 742, 136,515 ÷ 742 |
| 시퀀스당 최소·최대·중앙값 | 전체 3 / 204 / 202장; 비공개 제외 최소 1장·최대 204장 | `sequence_name`별 `Counter` 집계 |
| 다운로드 용량 | 119,852,595,811 bytes, 약 119.853 GB | 공식 전체 ZIP 7개의 HEAD `Content-Length` 합산 |
| 압축 해제 후 용량 | 내부 파일 크기 합계 120,735,276,609 bytes, 약 120.735 GB | 전체 ZIP 엔트리 `uncompressed size` 합산; 디스크 할당 공간은 별도 |
| 재식별 평가 가능 여부 | 시점 변화 보조 평가에 조건부 가능 | 시퀀스 기반 임시 ID, 다양한 시점·마스크 제공, 실제 샘플 확인; 중복·품질 검수 필요 |

ZIP의 이미지 경로 집합과 메타데이터의 이미지 경로 집합을 비교했으며, 양쪽 모두 136,667개의 고유 경로이고 누락·추가 경로는 **0개**였다. 이미지 파일을 모두 다운로드하거나 전부 디코딩한 것은 아니다. 따라서 전 파일의 무결성·촬영 품질을 보증하지는 않는다.

추가로 확인한 규모:

| 조건 | 시퀀스 수 | 해석 |
| --- | ---: | --- |
| 전체 시퀀스 | 742 | 물리적 개체 수와 다름 |
| 비공개 프레임 제외 후 2장 이상 | 741 | 최소한 등록·Query 두 파일을 나눌 수 있는 수량 조건 |
| 비공개 프레임 제외 후 20장 이상 | 692 | 시점별 선별 후보군; 품질 합격 수는 아님 |
| 비공개 프레임 제외 후 100장 이상 | 680 | 프레임이 충분한 후보군; 개체 중복 여부 미검수 |
| 전체 파일 기준 정확히 202장 | 489 | 일부 시퀀스는 프레임 수가 적음 |

짧은 시퀀스의 원인은 메타데이터만으로 확정할 수 없다. 742개를 모두 평가에 쓰거나 742개의 서로 다른 캐리어라고 보고해서는 안 된다.

메타데이터 ZIP SHA-256: `3e4d31bf46ff1458600a8a598855b959dbdc29dc91ccc5879996ced6973c330c`. 이는 로컬 재현용으로 직접 계산한 해시이며, 공식 게시 체크섬과의 비교 완료를 의미하지 않는다.

## 4. 데이터 구조 및 메타데이터

### 파일 구조

`suitcase/<sequence_name>/` 아래에는 `images/`, `masks/`, `depths/`, `depth_masks/`, `pointcloud.ply`가 있다. 카테고리 루트에는 두 `.jgz`, `set_lists/`, `eval_batches/`, `LICENSE`가 있다. `.jgz`는 gzip으로 압축된 JSON 목록이다.

### `frame_annotations.jgz`

실제 데이터의 주요 필드:

| 필드 | 의미 및 활용 |
| --- | --- |
| `sequence_name` | 시퀀스 주석과 연결하는 키, 임시 재식별 ID |
| `frame_number`, `frame_timestamp` | 프레임 번호·영상 시각; 인접 프레임 회피에 활용 |
| `image.path`, `image.size` | 파일 경로와 `[height, width]` |
| `mask.path`, `mask.mass` | 전경 마스크 경로·메타데이터 면적 값 |
| `viewpoint.R`, `T` | 카메라 자세; 시점 차이 계산 보조 |
| `focal_length`, `principal_point`, `intrinsics_format` | 카메라 내부 파라미터 및 좌표계 |
| `depth.path`, `depth.mask_path`, `scale_adjustment` | 깊이 관련 파일 |
| `meta.frame_type`, `frame_splits`, `eval_batch_maps` | 공식 태스크의 분할·비공개 대상 식별 |
| `camera_name` | 실제 배포본에 포함되지만 모두 null |

직접 받은 배포본에는 공식 `data_types.py`의 현재 `FrameAnnotation` 선언에 없는 `camera_name`도 들어 있었다. 공식 로더는 알 수 없는 키를 오류로 처리할 수 있으므로, 본 집계에는 표준 `gzip`·`json`을 사용했다. 다음 단계에서는 해당 배포본과 로더의 호환성을 먼저 확인해야 한다.

모든 프레임 기록에 mask와 viewpoint 필드가 존재했지만 이것이 모든 마스크·자세의 정확성을 의미하지 않는다. 특히 비공개 이미지의 mask는 샘플에서 빈 마스크였으며, 해당 metadata의 `mask.mass`는 1,000,000이었다. 면적 필드만 믿지 말고 실제 PNG를 검사해야 한다.

### `sequence_annotations.jgz`

실제 필드는 `sequence_name`, `category`, `video`, `point_cloud`, `viewpoint_quality_score`다. `point_cloud`에는 경로·품질 점수·점 개수가 들어 있다. Suitcase 742개 시퀀스의 `video`는 모두 null이다. **별도 `physical_instance_id`, 소유자 ID, 세션 간 동일 물체 매핑은 확인되지 않았다.** 숫자로 구성된 시퀀스 이름의 부분 문자열을 임의로 개체 ID로 해석하지 않는다.

### 실제 집계 방식

1. 공식 `links.json`에서 `full.suitcase`의 7개 URL을 확보한다.
2. 26.5MB인 `_000.zip`만 받아 메타데이터를 추출한다.
3. gzip 해제 후 JSON 배열 길이, 고유 이미지 경로 수, 시퀀스별 프레임 수를 집계한다.
4. 대용량 ZIP은 HTTP Range로 ZIP64 끝 레코드 및 중앙 디렉터리만 읽는다.
5. JPEG 엔트리 집합과 메타데이터 경로 집합을 비교하고, 엔트리별 파일 크기를 합산한다.
6. `test_unseen` 152개 JPEG만 추출해 모두 검은색인지 확인한다.

핵심 집계 예시:

```python
import gzip, json
from collections import Counter

with gzip.open('suitcase/frame_annotations.jgz', 'rt') as f:
    frames = json.load(f)
with gzip.open('suitcase/sequence_annotations.jgz', 'rt') as f:
    sequences = json.load(f)

counts = Counter(x['sequence_name'] for x in frames)
print(len(frames), len({x['image']['path'] for x in frames}))
print(len(sequences), len(counts))
print(len(frames) / len(counts), min(counts.values()), max(counts.values()))
visible = [x for x in frames if x.get('meta', {}).get('frame_type') != 'test_unseen']
print(len(visible))
```

출처: [공식 데이터 타입](https://github.com/facebookresearch/co3d/blob/main/co3d/dataset/data_types.py), [공식 다운로드 구현](https://github.com/facebookresearch/co3d/blob/main/co3d/dataset/download_dataset_impl.py), [공식 챌린지 설명](https://github.com/facebookresearch/co3d/blob/main/co3d/challenge/README.md). 증빙 묶음에는 원본 메타데이터 ZIP, `sequence_counts.csv`, JSON 요약, HTTP 응답, ZIP 목록 및 실제 사용한 Range 추출 모듈을 제공한다.

## 5. 다운로드 용량과 접근 방법

### 전체 Suitcase ZIP 목록

모든 링크의 기본 주소는 `https://dl.fbaipublicfiles.com/co3dv2_231130/`이다. 조사 시 아래 9개 파일 모두 HEAD 200 및 `Accept-Ranges: bytes`를 반환했다. 전체용 이미지 ZIP 6개와 singlesequence 이미지 ZIP에서 실제 Range GET 206 및 멤버 추출도 확인했다.

| ZIP | 압축 크기(bytes) | 압축 크기(GB) | 내부 파일 크기 합계(bytes) | 이미지 엔트리 |
| --- | ---: | ---: | ---: | ---: |
| [suitcase_000.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_000.zip) | 26,545,940 | 0.026546 | 59,523,826 | 0 |
| [suitcase_001.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_001.zip) | 20,166,855,282 | 20.166855 | 20,282,896,157 | 15,971 |
| [suitcase_002.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_002.zip) | 20,099,516,278 | 20.099516 | 20,227,905,185 | 21,121 |
| [suitcase_003.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_003.zip) | 19,901,316,096 | 19.901316 | 20,053,985,910 | 24,041 |
| [suitcase_004.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_004.zip) | 19,875,337,051 | 19.875337 | 20,030,787,485 | 28,277 |
| [suitcase_005.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_005.zip) | 20,062,733,071 | 20.062733 | 20,198,543,755 | 19,954 |
| [suitcase_006.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_006.zip) | 19,720,292,093 | 19.720292 | 19,881,634,291 | 27,303 |
| **전체 합계** | **119,852,595,811** | **119.852596** | **120,735,276,609** | **136,667** |

GB는 10억 bytes, GiB는 2³⁰ bytes다. 압축본과 압축 해제본을 모두 유지하면 논리적 합계는 **240.588 GB**다. 실제 디스크 할당 공간, 다운로드 임시 파일 및 여유 공간은 추가로 필요하며 확인되지 않았다. 파일 크기 합산은 추정 압축률을 이용한 값이 아니다. 전체 다운로드 또는 압축 해제는 수행하지 않았다.

### singlesequence

| ZIP | 압축 크기(bytes) | 내부 파일 크기 합계(bytes) | 구성 |
| --- | ---: | ---: | --- |
| [suitcase_000_singlesequence.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_000_singlesequence.zip) | 120,164 | 206,773 | 메타데이터·LICENSE·manyview split |
| [suitcase_001_singlesequence.zip](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_001_singlesequence.zip) | 639,686,277 | 647,437,182 | 3개 시퀀스, 606개 JPEG 및 부가 데이터 |
| 합계 | 639,806,441 (0.640 GB) | 647,643,955 (0.648 GB) | 비공개 프레임 제외 506개 |

시퀀스는 `410_55734_107452`, `50_2928_8645`, `495_71129_138259`이며 각각 202개 기록이다. 마지막 시퀀스의 100개는 비공개 대상이다. 공식 README의 약 100개 시퀀스·8.9GB는 모든 카테고리 singlesequence에 대한 설명으로, Suitcase 수량·용량이 아니다.

### 효율적인 접근

**권장:** 메타데이터 → 카테고리 전반의 대표 이미지 소량 → 품질·중복 검수 → 선택한 이미지·마스크만 Range 추출.

- 이미지·깊이·점군 전체가 아니라 **RGB와 전경 마스크**만 받으면 재식별 입력 준비가 가능하다.
- ZIP64 중앙 디렉터리의 멤버 offset과 압축 길이를 이용해 특정 시퀀스 또는 특정 프레임만 가져올 수 있다. 공식 다운로드 CLI의 시퀀스 선택 기능은 아니며, 조사에서 별도 구현·검증한 방법이다.
- Range 요청이 지원되지 않는 환경에서는 작은 메타데이터 ZIP은 그대로 받고, 필요한 이미지가 들어 있는 약 20GB ZIP 단위 다운로드를 별도 검토한다. 서버가 Range를 무시하고 200을 반환하면 전체 다운로드로 이어가지 말고 즉시 중단해야 한다. 제공 모듈도 이 조건을 검사한다.
- 공식 CLI에는 `--download_categories suitcase` 및 `--single_sequence_subset`이 있지만 개별 시퀀스 선택 인자는 없다. 기본 실행은 전체 범주를 받으므로 다음 단계에서도 무심코 실행하면 안 된다.
- 현재 공식 저장소 트리에서는 기본 체크섬 파일 `co3d/co3d_sha256.json`이 보이지 않았다. 공식 CLI의 기본 checksum 설정을 포함해 실제 실행 전 확인이 필요하다. 본 조사에서는 CLI 대량 다운로드를 실행하지 않았다.
- full과 singlesequence를 동일 루트에 압축 해제하면 같은 이름의 카테고리 메타데이터가 바뀔 수 있으므로 별도 디렉터리에 보관한다.

이번에 확보한 일반 샘플 36장·마스크 12장의 합계는 **3,921,162 bytes**다. 전체 메타데이터 ZIP 26.5MB, singlesequence 메타데이터 ZIP 0.12MB, 원격 목록 및 소규모 확인 파일만 전송했다. 20GB급 이미지 ZIP 전체는 받지 않았다.

## 6. DINOv2 재식별 실험 활용 가능성

### 동일 개체의 다른 시점

동일 시퀀스의 서로 다른 프레임을 등록·Query로 나눌 수 있다. 실제 12개 시퀀스에서 처음·중간·마지막 프레임을 비교했고, 전면·반대 면·측면·위에서 본 모습과 비스듬한 시점의 변화가 관찰되었다. 단, 모든 시퀀스가 전후좌우를 완전히 포함하거나 360°를 고르게 덮는다고 확인하지는 않았다. `R`, `T`, 품질 점수와 이미지 검수를 함께 사용해 시점 폭을 판단해야 한다.

### 다른 개체와 Hard Negative

샘플에는 검정·회색·청록·붉은색 캐리어와 서로 다른 하드/소프트 형태가 있었다. 검정 계열 후보는 확인했지만 **비슷한 제조사·모델·색상의 Hard Negative가 충분하다는 결론은 내리지 않는다.** 전체 대표 이미지 검수 또는 별도 수집이 필요하다. 닮은 두 시퀀스가 실제 같은 가방인지부터 확인해야 하며, 확인 불가능하면 다른 개체의 negative로 강제 지정하지 않는다.

### 기존 예비 평가와의 관계

`projects.md`의 기존 10개 캐리어·40개 Query, Top-1 100%, F1 0.8205는 촬영 영상·threshold 최적화 데이터가 공유된 예비 결과다. CO3Dv2는 더 많은 새로운 시퀀스를 제공하지만, 시퀀스 내부 비교에는 같은 세션의 배경·조명이 남는다. 높은 CO3Dv2 성능은 독립 촬영 일반화나 현장 성능을 증명하지 않는다. 낮은 성능도 곧바로 파인튜닝이 필요하다는 증거가 되지 않으며, crop·마스크·흐림·잘못된 ID의 영향을 먼저 분리해야 한다.

### 평가 데이터 선정 원칙 — 아직 실행하지 않은 권고

1. CO3D의 new-view synthesis용 train/val/test를 재식별 프로토콜로 그대로 쓰지 않는다. 특히 `test_unseen`을 제외한다.
2. 시퀀스 간 중복 실물을 검수해 임시 `identity_group`으로 묶는다. 애매한 사례는 제외 또는 별도 표시한다.
3. 향후 validation/test, 파인튜닝 train은 `identity_group` 단위로 분리한다. 각 평가 개체 안에서는 등록과 Query에 서로 다른 이미지를 배정한다.
4. 이미지가 충분한 시퀀스에서 시점 구간을 나누고 인접·중복 프레임을 제거한다. 처음과 마지막은 시간 차이가 커도 같은 시점일 수 있으므로 실제 시점도 확인한다.
5. 전경 crop/마스크를 사용한 결과와 배경이 남은 결과를 비교해 배경 의존성을 점검한다. 마스크 선택 규칙은 평가 전에 고정한다.
6. threshold는 validation에서만 결정하고 최종 test는 한 번 분리해 보고한다. 미등록 캐리어 Query도 포함해 실제 알림 오탐을 검증한다.
7. 이후 실제 모델 평가에서 지표는 Query 수뿐 아니라 시퀀스별 평균과 실패 사례도 보고한다. 연속 영상 프레임을 모두 독립 표본으로 보아 과도한 확신을 계산하지 않는다.

## 7. 데이터 품질 및 한계

### 직접 확인한 내용

| 요소 | 확인 결과 | 한계 |
| --- | --- | --- |
| 이미지 해상도 | metadata 짧은 변 70~1,499px, 중앙값 710px; 긴 변 96~2,000px, 중앙값 1,262px | 모든 파일의 실제 디코딩 해상도를 대조하지 않음 |
| 작은 이미지 | 짧은 변 224px 미만 2,301개; 518px 미만 41,580개 | 모델 입력 크기와 별개로 확대 시 잃은 정보는 복구되지 않음 |
| 전경 마스크 | 전체 136,667개 record에 경로가 있고 샘플 PNG 12개를 확보·시각 확인 | 샘플 `403_52992_103475`에는 침구 일부가 남음. 자동 마스크 정확도 전체 미검수; `mask.mass`만으로 품질 보증 불가 |
| 캐리어 영역 | 샘플에서는 bbox crop/전경 분리 가능 | 손잡이·바퀴·가림 경계는 검수 필요 |
| 배경 | 실제 샘플에서 타일·나무 바닥·카펫·침구·실내 가구 등 확인 | 대부분 실내; 공항 수취대 다양성은 확보되지 않음 |
| 조명 | 실내 색온도·반사·어두운 영역 차이 관찰 | 동일 실물의 독립 세션 조명 변화는 미확인 |
| 각도 | 여러 면과 위쪽 시점 변화 관찰 | 모든 시퀀스의 360°·고도 범위는 미검수 |
| 흐림·가림 | `339_35216_64044`, `592_89351_179703` 등 샘플 일부에서 흐림·경계 잘림 또는 가림 관찰 | 빈도·심각도 전체 통계 없음 |
| 카테고리 범위 | `472_66870_131642`처럼 작은 직사각형 가방도 확인 | 공항용 바퀴 달린 캐리어만으로 제한되지 않음 |
| 비공개 테스트 | `test_unseen` 152개 전부 검은 RGB 이미지 직접 확인 | 통계에 포함되지만 재식별 입력에서 제외해야 함 |

샘플은 시퀀스 이름 정렬 후 인덱스 `0, 67, 134, 201, 268, 335, 402, 469, 536, 603, 670, 741`을 선택하고, 각 시퀀스의 시간순 처음·중간·마지막을 사용했다. 이는 재현 가능한 탐색 샘플이며, 무작위 대표성이나 전체 Hard Negative 분포를 보장하지 않는다. 증빙 묶음의 `sample_contact_sheet.jpg`로 원본 예시를 확인할 수 있다.

### 데이터 누출 및 중복 위험

- 동일 시퀀스의 인접 프레임은 물체뿐 아니라 배경·조명·해상도·압축 특성까지 공유한다. 임의 frame split은 성능을 과대평가할 수 있다.
- 시퀀스마다 배경이 달라 모델이 캐리어 대신 배경으로 시퀀스를 맞힐 수도 있다. 마스크·crop 평가와 독립 세션 검증이 필요하다.
- 서로 다른 시퀀스에 같은 실물이 있을 가능성을 공식 메타데이터로 배제할 수 없다. 실제 발생 수는 미확인이다. 중복이면 negative 라벨 오류 또는 train/test 누출로 이어질 수 있다.
- DINOv2 사전학습 자료와 CO3Dv2 이미지의 중복 여부는 이번 조사에서 확인하지 못했다. 사전학습에서 완전히 미관측된 데이터라고 주장하지 않는다.

## 8. Roboflow·ABO와 비교

Roboflow Universe 검색은 단일 데이터셋이 아니라 여러 업로더의 프로젝트 목록이다. 서로 중복된 이미지와 증강 버전이 있을 수 있으므로 검색 결과의 이미지 수를 합산해 하나의 데이터 규모로 보고하면 안 된다.

| 기준 | CO3Dv2 Suitcase | Roboflow Universe Suitcase | Amazon Berkeley Objects(ABO) |
| --- | --- | --- | --- |
| 전체 이미지 수 | Suitcase 136,667개 파일; 비공개 제외 136,515개 기록 — 직접 집계 | 통합 수량 없음. DataCluster 업로더 공개 프로젝트는 표시상 100장·1개 버전. 설명의 3,000+/6,000+/7,000+는 공개 제공 수와 구분 | 전체 ABO catalog 398,212개, spin 586,584개 — 공식 외부 수치. **Suitcase만의 수는 미확인** |
| 개체 규모 | 742개 시퀀스; 실물 수 미확인 | 다른 실물 수 미확인 | 전체 147,702개 listings, spin 있는 listings 8,222개·고유 spin 8,209개 — 공식 수치. 캐리어 subset 수·실물 수 미확인 |
| 동일 개체 다중 시점 | 시퀀스 내 제공 | 조사한 탐지 프로젝트에는 동일 개체 묶음 보장 없음 | spin에 24 또는 72개 뷰 제공; 캐리어 해당 여부 추가 확인 필요 |
| ID | `sequence_name`, 전역 물리적 ID 없음 | 조사한 페이지는 `suitcase` 등 class 표시; 재식별 instance ID 확인 안 됨 | (`item_id`, `domain_name`) 상품 listing ID와 `spin_id`; 소유자별 실물 ID와는 다름 |
| 재식별 적합성 | 시점 변화 보조 평가에 유리, 세션 공유·중복 검수 필요 | 탐지/crop 보조 자료로 우선 고려; Re-ID ID 재라벨링 필요 | 상품·모양 검색과 다중 시점에 유리, 실제 사용 흔적·현장 도메인은 부족 |
| 접근 | 26.5MB metadata, Range 선택 추출 직접 성공 | 프로젝트/버전별 export 확인 필요; 전체 유료 자료와 공개본 구분 | metadata에서 캐리어 listings와 spin을 연결하고 개별 이미지 경로·CDN을 활용 가능; 링크 지속성 보장은 없음 |
| 라이선스 | 실제 v2 ZIP의 CC BY-NC 4.0 | 프로젝트별 상이. DataCluster 공개 프로젝트는 CC BY 4.0 표시, 확대 자료는 업로더 별도 조건 | 현행 CC BY 4.0; 2023년에 NC 제한 제거 — 공식 확인 |

`class_id=suitcase`는 “캐리어 종류”라는 라벨이고, `instance_id=carrier_001`은 “그 특정 캐리어”를 묶는 ID다. COCO의 annotation ID나 instance segmentation의 개별 마스크 번호도 여러 이미지에 걸쳐 같은 실물을 연결하는 전역 ID와 다르다. Roboflow의 탐지 라벨만으로 재식별 정답을 만들 수는 없다. ABO의 상품 ID 역시 같은 모델의 서로 다른 실물을 구분하지 못할 수 있다.

이번 범위에서는 ABO 전체 메타데이터를 내려받아 캐리어만 집계하지 않았다. 따라서 CO3Dv2가 모든 공개 데이터셋 중 최선이라고 확정하지는 않는다. **현재 확보 가능한 Suitcase 다중 시점 규모가 실제 확인된 세 후보 중에는 CO3Dv2가 가장 바로 활용하기 좋다.** 상업적 재사용 관점에서는 ABO의 현행 라이선스가 더 유연하다.

출처: [Roboflow 검색](https://universe.roboflow.com/search?q=suitcase), [DataCluster 공개 프로젝트](https://universe.roboflow.com/datacluster-labs-agryi/suitcase-luggage-dataset-indoor-object-image), [ABO 공식 등록 정보](https://registry.opendata.aws/amazon-berkeley-objects/), [ABO README](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/README.md), [ABO listing 구조](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/listings/README.md), [ABO spin 구조](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/spins/README.md).

추가 검색에서 568장이라고 노출된 Roboflow fork는 직접 열었을 때 404였으므로 사용 가능한 비교 자료 수량으로 채택하지 않았다.

## 9. 라이선스 검토

**v2 실제 배포 ZIP의 `suitcase/LICENSE`에서 CC BY-NC 4.0을 직접 확인했다.** 해당 파일은 저장소 루트 LICENSE와 바이트 단위로 같았다. README의 codebase 라이선스 설명만으로 이미지 라이선스를 추정한 것이 아니다. 코드 일부 헤더에는 BSD-style이라는 표현이 있으나, 데이터 검토는 실제 데이터 패키지의 LICENSE를 기준으로 했다.

| 사용 목적 | 공식 조항과 적용 판단 | 별도 확인 사항 |
| --- | --- | --- |
| 대학 캡스톤 비상업 연구 | NC 범위의 복제·변형·공유가 허용되므로 해당 범위에서 사용 가능하다는 해석 | 대학 소속 자체가 모든 이용을 비상업으로 만드는 것은 아님 |
| 모델 평가 | 비상업 연구 평가에 데이터 사용 가능하다는 해석 | 데이터/예시 이미지 공유 시 표시 의무 준수 |
| 파인튜닝 | 비상업 목적의 데이터 이용·변형 범위에서 가능하다는 해석 | 이번에는 실행하지 않음; 향후 이용 목적과 배포 형태 재확인 |
| 학습된 모델 배포 | 라이선스는 Licensed Material·Adapted Material의 비상업 공유를 규정 | **학습 가중치의 법적 지위와 배포를 명시적으로 정한 조항은 확인되지 않음**. 가중치 배포까지 자동 허용/일괄 금지라고 단정하지 않음 |
| 상업 서비스 | 데이터 원본 또는 허용 대상 변형물을 상업적으로 재사용할 권한은 현재 NC 라이선스로 부여되지 않음 | CO3Dv2로 학습한 모델을 상업 서비스에 쓰려면 별도 허락 또는 법률 검토 필요; 자체 권리 확보 데이터로 학습하는 대안 |

공식 조항: 비상업 목적의 원본 복제·공유 및 변형물 생산·공유(Section 2), 원본/수정본을 공유할 때 작성자·저작권·라이선스·출처·수정 여부 표시(Section 3), 라이선스 밖의 개별 합의는 별개(Section 7). 학술 인용도 공식 README의 CO3D 논문 정보를 따른다. 특허·상표·개인정보 등의 권리가 모두 부여되는 것은 아니다.

프로젝트 코드, DINOv2 원 가중치, CO3Dv2 데이터의 라이선스는 각각 별도로 관리한다. 단순히 CO3Dv2로 평가만 한 경우와 CO3Dv2로 학습한 가중치를 배포하는 경우도 구분해 기록한다.

출처: [실제 데이터 ZIP](https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_000.zip)의 `suitcase/LICENSE`, [공식 저장소 LICENSE](https://github.com/facebookresearch/co3d/blob/main/LICENSE), [CC BY-NC 4.0 법률문](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en). 위 용도별 판단은 라이선스 조항에 근거한 해석이며 권리자의 추가 보증은 아니다.

## 10. 최종 사용 권장 여부

| 의사결정 | 권장 |
| --- | --- |
| CO3Dv2만으로 예비 평가가 가능한가? | **시점 변화·시퀀스 구별 보조 평가에는 가능**. 실사용 재식별 일반화의 단독 근거로는 부족 |
| 캐리어 개체 수가 충분한가? | 680개 시퀀스에 비공개 제외 100장 이상 있어 선별 후보 규모는 충분. 실제 서로 다른 실물·품질 합격 개수는 미확인 |
| 전체 다운로드가 필요한가? | 필요 없음. 메타데이터·대표 이미지 검수 후 선택 RGB/마스크만 확보 |
| singlesequence로 시작할까? | 로더·crop 기능 점검용은 가능. 3개 시퀀스로 주요 지표를 보고하지 않음 |
| 파인튜닝을 해야 하는가? | 이번 조사로 판단 불가. 먼저 독립적인 기준 평가와 실패 원인 분석이 필요 |
| 추가 데이터 우선순위 | 같은 실물의 서로 다른 촬영 세션, 같은 색·모델의 서로 다른 실물, 수취대 시점·가림·이동·조명, 미등록 캐리어 |

특히 같은 모델·색상인 새 캐리어 두 개는 이미지에서 구별할 단서가 거의 없을 수 있다. 이 경우 파인튜닝만으로 해결된다고 가정하지 말고 스티커·태그·손상·손잡이 등의 실제 관측 가능한 단서를 포함해야 한다.

## 11. 다음 단계 실행 계획

다음 단계는 **평가 데이터셋 구축**이며 이번 조사에서 실행하지 않았다.

| 순서 | 작업 | 제안 완료 기준 | 상태 |
| --- | --- | --- | --- |
| 1 | 현재 메타데이터로 시퀀스 후보 목록과 예산 확정 | 비공개 제외, 최소 프레임·해상도 기준, 원하는 시점 수, 최대 전송량 명시 | 예정 |
| 2 | 대표 이미지로 실제 개체·품질 검수 | 별도 심사표에 rolling suitcase 여부, 중복 의심, 흐림·가림, 시점 범위 기록 | 예정 |
| 3 | 검수 통과 시퀀스에서 RGB·mask만 선택 확보 | manifest에 release/ZIP/sequence/frame/path/size/역할 기록; Range 응답·CRC·디코딩 검증 | 예정 |
| 4 | 재식별 분할·입력 규칙 고정 | 물리적 동일성 의심 그룹의 split 누출 0건; 등록·Query 경로 중복 0건; 시점 검수 | 예정 |
| 5 | 독립 세션 자체 촬영 데이터 연결 | 각 실물에 세션 A 등록·세션 B Query, 미등록 및 유사 모델 사례 확보 | 예정 |
| 6 | 별도 승인된 후속 단계에서 동결 DINOv2 평가 | validation threshold 고정, test 검색/오탐 지표 및 조건별 실패 사례 | 예정 |
| 7 | 결과에 따른 개선·파인튜닝 판단 | crop/품질/ID 오류를 먼저 분리하고 필요성을 근거로 제시 | 예정 |

초기 규모 제안은 **검수 통과 50~100개 시퀀스, 개당 등록 3장·Query 8~12장**이다. 이는 확보 완료 수량이 아니라 작업량을 제한하기 위한 제안이며, 다양성·Hard Negative 검수 결과에 따라 조정한다. 처음에는 고정된 평가 프로토콜을 검증할 만큼의 규모로 진행하고 넓힐지 판단한다.

직접 촬영한 추가 이미지 약 20장은 이번 사용자 설명으로 확보 사실만 확인했다. 이미지 파일, 실물 ID, 세션 ID, 촬영 조건은 확인하지 않았으므로 20개 새로운 캐리어 또는 독립 세션 데이터라고 기록하지 않는다.

## 12. 미확인 사항 및 추가 필요 자료

- 742개 시퀀스의 실제 물리적 개체 수와 시퀀스 간 동일 실물 중복 수.
- 품질 검수 후 공항용 rolling suitcase로 사용할 수 있는 실제 개수.
- 전체 시퀀스의 시점 범위·mask 정확도·흐림·가림 비율 및 충분한 Hard Negative 존재 여부.
- 비공개 제외 136,515개 파일 전체의 디코딩·무결성 검사. 이번에는 일반 36개와 비공개 152개 RGB를 점검했다.
- 모든 실제 파일을 저장했을 때 APFS 할당 공간과 Mac Studio의 여유 공간. 전체 내부 파일 논리적 크기만 집계했다.
- 공식 게시 checksum 파일의 현재 위치 및 직접 계산한 ZIP 해시와의 일치 여부.
- DINOv2 사전학습과 데이터 중복 여부.
- ABO 캐리어 subset의 상품·spin·이미지 수. 현재 전체 통계를 캐리어 수로 바꾸어 해석하지 않았다.
- CO3Dv2 학습 가중치의 구체적 배포·상업 이용 조건에 대한 권리자 답변 또는 법률 판단.
- 추가 자체 촬영 사진의 개체·세션 매핑, 교수/멘토와 합의한 오탐·미탐 목표.

이번 조사 완료 범위는 공식 자료 분석, 메타데이터 직접 집계, ZIP 목록 대조 및 선택 추출 검증, 소규모 샘플·비공개 이미지 확인, 라이선스·비교 검토다. 모델 평가·학습·파인튜닝, 대용량 전체 다운로드, 기존 구현 코드 수정, 평가 데이터셋 구축은 수행하지 않았다.

### 증빙 및 출처 목록

직접 집계 증빙: `verified_summary.json`, `sequence_counts.csv`, `head-probes.json`, `suitcase_*.zip.directory.json`, 원본 메타데이터 ZIP 2개, `sample_selection.json`, `sample_results.json`, 샘플 이미지·마스크 및 contact sheet, `audit_metadata.py`, `remote_zip.mjs`.

1. [CO3Dv2 공식 저장소](https://github.com/facebookresearch/co3d)
2. [공식 v2 링크 목록](https://github.com/facebookresearch/co3d/blob/main/co3d/links.json)
3. [공식 다운로드 시작 코드](https://github.com/facebookresearch/co3d/blob/main/co3d/download_dataset.py)
4. [공식 다운로드 구현](https://github.com/facebookresearch/co3d/blob/main/co3d/dataset/download_dataset_impl.py)
5. [공식 데이터 타입](https://github.com/facebookresearch/co3d/blob/main/co3d/dataset/data_types.py)
6. [공식 챌린지 설명](https://github.com/facebookresearch/co3d/blob/main/co3d/challenge/README.md)
7. [Meta 다운로드·이용 조건](https://ai.meta.com/datasets/co3d-downloads/)
8. [CO3D 원 논문](https://arxiv.org/abs/2109.00512) — v2 Suitcase 수량 출처로 사용하지 않음
9. [저장소 LICENSE](https://github.com/facebookresearch/co3d/blob/main/LICENSE)
10. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en)
11. [Roboflow 검색](https://universe.roboflow.com/search?q=suitcase)
12. [DataCluster 공개 탐지 프로젝트](https://universe.roboflow.com/datacluster-labs-agryi/suitcase-luggage-dataset-indoor-object-image)
13. [ABO 공식 AWS 등록 정보](https://registry.opendata.aws/amazon-berkeley-objects/)
14. [ABO 공식 README](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/README.md)
15. [ABO listing 구조](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/listings/README.md)
16. [ABO spin 구조](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/spins/README.md)
