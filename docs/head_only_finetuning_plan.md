# DINOv2 Head-only 파인튜닝 실행 계획

작성일: 2026-11-02 (Asia/Seoul)  
상태: **코드·Drive 구조 조사 완료 / 계획 검토용 / 구현·학습·신규 모델 평가 미실행**  
조사한 코드: `d8f1ab535ed50ae4fccfb22a8b114756cf7f9bb4`

## 1. 이번 작업의 범위와 결정

- `facebook/dinov2-base`를 그대로 사용하고 Backbone의 가중치와 버퍼를 동결한다.
- 이미지가 아닌 **임베딩을 출력하는 Projection Head**만 metric learning으로 학습한다. 학습 ID 수에 묶인 분류기를 검색 결과로 사용하지 않는다.
- Train에 없던 Validation/Test ID의 등록 임베딩을 추가하여 새 실물을 검색하는 성능을 평가한다. 새 ID 등록 시 Head를 다시 학습하지 않는다.
- Baseline과 Head는 동일한 승인 이미지, 분할, 등록/Query 역할, 전처리, 검색 후보, 평가 코드로 비교한다.
- AI 생성 이미지와 이미지 증강을 사용하지 않는다. CO3Dv2, 이전 AI Gallery 자료, 루트의 MOV 4개도 이번 데이터에 자동 편입하지 않는다.
- 원본은 읽기 전용이다. 라벨 정정·제외·동일성 그룹은 별도 manifest에 기록하며 원본 이름·폴더·이미지를 수정하지 않는다.
- 아래 수치와 알고리즘을 구현 기본안으로 제안한다. 실제 사용 ID 목록과 분할은 **전체 디코딩·라벨 검수 후** 생성하고 고정한다.

이전 `projects.md`의 “Baseline 결과에 따라 파인튜닝 검토” 기록은 보존한다. 이번 요청은 Baseline과 Head 비교를 준비하는 후속 단계이며, 이전 실험 수치를 신규 실험의 성공 기준으로 사용하지 않는다.

## 2. 확인된 코드와 실행 환경

| 근거 | 실제 동작 | 재사용/변경 방향 |
| --- | --- | --- |
| `dinov2-carrier-baseline/main.py:31` | 짧은 변 256 bicubic resize → 224 center crop → ImageNet 정규화 | 기존 동작은 이력 재현용으로 보존. 신규 공통 전처리는 7절 참조 |
| `main.py:54`, `:64` | `root/ID/파일`만 읽고 빈 ID를 건너뜀 | `ID/session01/파일`을 manifest로 재귀 열거. 빈 ID/누락은 보고하고 검증 단계에서 중단 |
| `main.py:79` | MPS → CPU 선택, CUDA 분기 없음 | 명시적 `auto/cuda/mps/cpu`와 CUDA → MPS → CPU 선택 추가 |
| `main.py:85`, `:95` | EXIF 보정·RGB, inference mode, 정규화된 CLS 임베딩 | 이미지 로더와 CLS 추출 원리 재사용. 모델 revision과 전처리 버전 고정 |
| `main.py:100` | 전달된 이미지 전체를 먼저 디코딩해 보관 | 캐시는 배치 단위 디코딩·해제로 추출하여 원본 해상도에 따른 RAM 증가 방지 |
| `main.py:117` | 이미지 임베딩 평균 후 L2 정규화한 ID prototype | Baseline/Head 공통 검색에 재사용 |
| `main.py:131`, `:258` | 모든 Query–ID 쌍의 threshold sweep과 해당 데이터 최고 F1 출력 | pairwise 지표는 보존하되 Validation 보정과 Test 적용을 별도 명령으로 분리 |
| `main.py:224` 이후 | cosine 검색, Top-1, similarity/ranking/threshold CSV | 공통 evaluator로 확장. mAP와 미등록 Query 지표는 현재 없음 |
| `prepare_video_baseline.py` | 영상에서 예비 crop 생성 | 이번 정지 이미지 데이터 준비에는 사용하지 않음 |
| `requirements.txt` | 버전 하한만 존재, lock 없음 | 구현 시 실제 설치·검증한 버전 기록. 학습 전용 의존성 분리 |
| `.gitignore` | JPG/PNG와 pt/pth/safetensors/npy/npz 등 제외 | WebP/HEIC, ckpt/bin, 캐시·실험 폴더 제외 보완 필요 |
| `README.md` | 소스 데이터는 Git에서 제외하고 구조만 보존 | 원본 복원·설정 필요. README에 나오는 `extract_frames.py`는 실제 존재 |

현재 환경은 **Linux x86_64 / Python 3.12.14**이다. torch, transformers, opencv-python, pytest, pillow-heif는 미설치다. NumPy 2.3.5, Pillow 12.3.0, pandas 2.2.3, matplotlib 3.10.8은 확인했다. GPU/MPS 실행은 확인하지 않았다. 이 환경의 허용 네트워크 목록에는 Hugging Face가 포함되어 있지 않아 모델 확보 경로를 먼저 해결해야 한다. 다운로드 실패를 실제로 실행한 것은 아니다.

현재 저장소에 C01~C175 원본은 없고, 표본 7장만 저장소 밖에 내려받았다. Mac Studio의 RAM·여유 공간·설치 버전은 확인하지 않았다.

## 3. 실제 데이터 현황과 데이터 경로

직접 조회한 원본: [Google Drive 캐리어사진](https://drive.google.com/drive/folders/1ahliT3jK5Zlo6y09JAUC4pXM9VfGnPoW)

| 항목 | 확인 결과 |
| --- | ---: |
| ID 폴더 | 174개: C01~C175 중 C138 없음. C21·C24 존재 |
| 하위 세션 폴더 | 175개: 모든 ID에 session01, C15에만 session02 추가 |
| 이미지 파일 엔트리 | 850개, 서로 다른 Drive file ID 850개 |
| JPG / PNG / WebP / HEIC | 75 / 89 / 654 / 32 |
| ID별 파일 수 | 최소 2, 최대 10, 중앙값 5, 평균 약 4.885 |
| 2장뿐인 ID | C08, C31, C49, C92, C106, C108, C151, C159, C174 |
| 0장 / 1장 ID | 목록상 0개 / 0개. 디코딩·중복 제거 후 다시 산정 |
| 이미지 크기 합 | 401,271,709 bytes, 약 382.68 MiB |
| 루트의 비이미지 | MOV 4개, 이번 입력에서 제외 |

이는 **파일 목록 집계**이며 정상 디코딩 사진 수·고유 실물 수·학습 합격 수가 아니다. 상세 근거와 검수 상태는 [데이터 조사 보고서](head_only_dataset_audit_2026-11-02.md), ID별 수량은 [CSV](head_only_id_counts_2026-11-02.csv)에 있다.

Drive 검색에서는 C21·C24와 일부 이미지가 누락되었다. 최종 수량은 루트 직접 목록과 **174개 ID 폴더 + 175개 세션 폴더 전부의 직접 목록**으로 확정했다. 검색 결과만으로 결측/빈 폴더를 판정하지 않는다.

### 로컬 원본 설정

아직 확인된 로컬 전체 데이터 경로가 없다. 구현 전 Drive 전체 폴더를 저장소 외부의 사용자가 지정한 위치에 복사·동기화하고 다음을 설정한다. 아래 경로는 입력 예시이며 존재한다고 가정하지 않는다.

```bash
export CARRIER_DATA_ROOT="/실제/원본을/복원한/캐리어사진"
export CARRIER_RUN_ROOT="/실제/별도/저장공간/carrier-runs"
```

- `CARRIER_DATA_ROOT` 바로 아래에 C01, C02, …, C175가 있어야 한다. ZIP 다운로드가 한 겹 더 중첩되었는지도 확인한다.
- Drive는 동명 파일을 허용한다. C21의 동명 HEIC 두 개를 덮어쓰지 않도록 file ID 기반 별칭과 원래 이름을 매핑한다. 이름만으로 파일을 고유 식별하지 않는다.
- Drive 메타데이터 inventory와 로컬의 파일 수·크기·해시를 대조한다. 동기화 placeholder는 실제 바이트를 읽을 수 있어야 한다.
- 경로가 없거나 구조/수량이 달라지면 실제 경로와 차이를 출력하고 종료한다. 테스트용 폴더나 임의 경로로 대체하지 않는다.
- 출력 폴더가 원본 안이거나 원본과 같은 경로이면 거부한다. 데이터 접근 코드는 읽기 모드만 사용한다.
- 클라우드에서는 모델 네트워크 허용 설정 또는 별도로 확보한 로컬 Hugging Face snapshot 경로가 필요하다. 임의의 다른 모델로 대체하지 않는다.

## 4. 데이터 무결성·라벨 검수와 통과 조건

### 4.1 자동 조사

구현 첫 단계에서 전체 850개와 복원 후 추가/누락 파일을 다음 기준으로 조사한다.

1. 파일별 원본 상대 경로, Drive file ID(가능한 경우), 확장자, 실제 포맷, bytes, SHA-256을 기록한다. 폴더 ID·파일명·기존 이름 속 번호를 각각 보존한다.
2. Pillow `verify()` 후 파일을 다시 열어 `load()`까지 수행한다. EXIF 적용 후 크기·mode·RGB 변환 결과, WebP/HEIC decoder 가용성, 애니메이션/다중 프레임 여부를 기록한다.
3. JPG/PNG/WebP는 공통 RGB 입력으로 읽는다. 투명 PNG의 alpha는 고정된 흰 배경으로 합성한다. 다중 프레임 이미지는 자동 첫 프레임 선택 대신 검수 대상으로 둔다.
4. HEIC 32장은 `pillow-heif` 지원을 검증해 읽고, 지원하지 못하면 `decoder_blocked`로 보고한다. 단순 확장자 변경이나 원본 JPEG 덮어쓰기를 하지 않는다. decoder 미해결 상태로 일부 ID를 조용히 제외하고 주 실험을 실행하지 않는다.
5. SHA-256은 바이트 중복, EXIF/RGB 정규화 후 pixel hash는 재저장·회전 메타데이터 차이의 동일 이미지를 찾는다. pHash Hamming distance ≤6은 **검토 후보 기준**으로만 사용한다.
6. 원본 출처·연속 프레임·재업로드·제품 페이지 관계를 확인한다. 동결 DINOv2의 유사도 상위 후보는 보조 검수에만 쓰며 높은 유사도만으로 실물 ID를 합치거나 지우지 않는다.
7. 손상·빈 폴더·지원 불가·같은 파일의 다른 ID 라벨·파일명 충돌을 별도 CSV에 기록한다. 누락/손상 때문에 평가 분모가 바뀌면 실행을 중단하고 새 manifest를 만든다.

### 4.2 사람이 확인할 라벨 원칙

- **positive의 단위는 동일 물리적 캐리어**이다. 같은 브랜드·모델·색상·판매 페이지라는 이유만으로 같은 실물로 간주하지 않는다.
- 소유/촬영 기록, 고유 흠집·태그·스티커·부품, 촬영 시퀀스 연속성 등 근거를 함께 기록한다. 근거가 부족하면 `identity_uncertain`으로 보류한다.
- 한 ID에 다른 실물이 섞였으면 검수된 매핑에서 canonical instance ID를 분리한다. 다른 ID의 사진이 실제 같은 실물이면 canonical ID를 합친다. 원본 폴더는 그대로 둔다.
- 같은 제품 모델의 **서로 다른 실물이 확인된 경우**에는 서로 다른 ID를 유지하고 Hard Negative로 평가한다. 같은 제품 모델이라는 사실과 같은 실물이라는 사실을 구분한다.
- 상품 이미지·스크린샷이 여러 실물의 조합인지 확인할 수 없으면 주 Re-ID 학습·평가에서 보류한다. 제품 인식 성능을 실물 재식별 성능으로 보고하지 않는다.
- 모든 이미지의 출처를 확인해 AI 생성 여부를 검수한다. 알려진 AI 생성 파일은 제외하고, 출처가 불명확하면 승인 전 보류한다. 확장자·육안만으로 실사임을 확정하지 않는다.
- 같은 이미지에 여러 대상 캐리어가 있으면 현재 범위에서는 학습/평가 입력에서 제외한다. 이번 기본 전처리에는 새 수동/자동 crop·객체 검출·합성을 추가하지 않는다.
- C05·C06의 크기별 실물, C15 두 세션의 실물 동일성, C27 등 상품 이미지의 provenance를 우선 확인한다. C15의 session02를 독립 세션의 증거로 자동 채택하지 않는다.

검수 산출물:

| 파일 | 내용 |
| --- | --- |
| `inventory.csv`, `id_summary.csv` | 전체 엔트리와 ID/세션/포맷별 수량, 정상 디코딩·고유 사진 수 |
| `excluded.csv` | 손상, 확인된 AI, 다중 대상 등 확정 제외 사유 |
| `review_required.csv` | 실물 불명확, 제품 혼합, 유사 이미지, decoder 문제 등 미해결 항목 |
| `identity_map.csv`, `leakage_groups.csv` | 원래 라벨 → canonical instance → product/source/duplicate 그룹 |
| `approved_manifest.csv` | 승인 이미지와 세션·출처·해시·검수자·판정 날짜·근거 |

`excluded`와 `review_required`를 구분한다. 검수 전 데이터에 합격 표시를 기본으로 채우지 않는다. 전체 원본 엔트리는 승인/제외/보류 중 하나로 수량이 정산되어야 한다.

## 5. 재현 가능한 분할

### 5.1 Train/Validation/Test

- 목표 비율은 **60/20/20**이며 이미지가 아닌 검수된 실물 ID가 단위다.
- 같은 실물, 동일/복제 이미지, 같은 원본에서 파생한 이미지 및 동일 제품 모델 그룹이 분할을 가로지르지 않도록 연결 그룹을 만든다. 불명확한 실물 관계는 우선 보류한다.
- 실제 같은 실물은 canonical ID로 통합한다. 확인된 동일 제품의 다른 실물은 ID를 유지하되 같은 상위 분할에 함께 배치한다. 제품 모델 일반화까지 주장하려면 이 엄격한 그룹 분할을 주 실험으로 쓴다.
- 그룹 구성은 상품 SKU/모델·출처 등 근거로 정한다. 단순히 “검은색 캐리어”라는 이유로 하나의 그룹으로 묶지 않는다.
- 목표 ID 수는 60/20/20의 최대 나머지 방식으로 정하고, 나머지가 같으면 Train → Validation → Test 순서로 배분한다. canonical ID 목록으로 정렬한 그룹을 NumPy PCG64 seed **42**로 섞은 뒤 크기 내림차순으로 안정 정렬한다. 각 그룹을 넣었을 때 전체 분할의 목표 대비 제곱 상대 오차 합이 가장 작은 분할에 배치하고, 동점은 Train → Validation → Test 순서로 결정한다. 그룹 hash·정렬/배치 알고리즘 버전을 저장하고 같은 입력·seed에서 같은 manifest hash가 나와야 한다.
- 그룹을 쪼개 비율을 맞추지 않는다. 실제 ID/그룹 수·출처·포맷·이미지 수 분포와 목표 비율의 차이를 보고한다.
- 174개 전부가 승인되고 그룹이 단일 ID라면 104/35/35가 목표 수량 예시다. **현재 확정 분할 수가 아니다.**
- 학습용 표본은 Train에서만 만든다. 정규화 통계·PCA·whitening 등의 데이터 기반 fitting은 기본안에서 사용하지 않는다.
- Validation으로 Head/epoch/threshold를 선택한다. Test 정답과 결과는 이 선택에 사용하지 않는다.

### 5.2 Validation/Test의 등록·Query와 미등록 ID

- 각 분할의 N개 승인 ID 중 미등록 수는 floor(0.2×N+0.5), 나머지는 등록 대상으로 정한다. 정렬한 canonical ID를 NumPy PCG64의 SeedSequence([**43**, split_code])로 섞어 역할을 정하며 split_code는 Validation=1, Test=2다. 알고리즘 버전과 실제 수량을 저장한다.
- 물리적으로 같은 실물/중복은 두 역할에 걸칠 수 없다. **다른 실물임이 확인된** 같은 제품 모델은 같은 분할 안의 등록/미등록 역할에 둘 수 있어 어려운 미등록 오탐을 측정한다.
- 주 평가의 등록 수는 **ID당 1장**, 나머지 승인 사진은 Query로 사용한다. seed **44**로 사진을 정하고 파일 목록을 저장한다.
- 미등록 ID는 Gallery에 한 장도 넣지 않고 승인 사진을 unknown Query로만 사용한다. unknown도 Train/다른 평가 분할과 ID·누출 그룹이 겹치면 안 된다.
- 단일 session01만 있다면 서로 다른 사진/근접 중복 그룹에서 등록·Query를 나눈다. 이것을 독립 세션 평가라고 부르지 않는다.
- 실제 독립 촬영 세션이 검증된 별도 자료가 생기면 Gallery=session A, Query=session B의 별도 프로토콜을 만든다. 현 단계에서 해당 결과는 N/A다.
- 등록 이미지 선택의 민감도는 고정한 추가 seed 45/46으로 보조 보고할 수 있지만, 유리한 Test 선택을 주 결과로 대체하지 않는다.
- Validation/Test의 등록·미등록 수가 지나치게 적거나 그룹 분할이 불가능하면 이를 보고하고 주 평가를 보류한다. 각 역할에 최소 5 ID를 확보하는 것을 실행 전 최소 조건으로 두되, 이 수량이 낮은 오탐률 추정에 충분하다는 뜻은 아니다.

### 5.3 이미지가 부족한 경우

- **고유 승인 사진 ≥2장**: Train의 positive pair 또는 평가의 등록 1 + Query ≥1로 사용 가능.
- 1장: 주 Train/closed-set 평가에서 제외하고 재촬영 필요로 기록한다. 같은 사진을 두 번 복제해 positive나 Query를 만들지 않는다.
- 0장: 제외 사유와 원래 파일 수를 기록한다.
- 미등록 평가도 주 실험은 같은 ≥2장 기준을 사용한다. 단일 사진만 있는 unknown을 추가하려면 별도 보조 프로토콜로 미리 명시한다.
- 중복 제거/손상 제외로 수가 줄어들면 분할 생성 전에 다시 판정한다. 현재 2장 ID 9개의 사용 가능 여부도 아직 미확정이다.

분할 산출물은 `split_manifest.csv`, `protocol.json`, `split_report.json`이다. 승인 manifest hash·코드 버전·seed·등록 수·unknown ID 목록·Gallery/Query 목록을 저장한다. 캐시와 학습/평가 프로그램은 manifest hash가 다르면 실행을 거부한다.

## 6. Baseline과 평가 정의

### 6.1 공통 검색

이미지별 표현을 `f(x)`라 할 때:

- Baseline: `e = normalize(CLS_DINOv2(x))`
- Head: `z = normalize(head(e))`
- 두 경우 모두 `prototype(ID) = normalize(mean(등록 이미지 표현))`
- Query와 모든 등록 ID prototype의 cosine을 내림차순으로 정렬한다. 동점은 canonical ID 순서로 고정한다.

신규 Baseline도 이번 데이터·공통 전처리로 다시 측정한다. 2026-09-28의 Top-1 100%와 threshold 0.79는 이번 Test 결과/임계값으로 가져오지 않는다.

### 6.2 순위 지표와 임계값 지표

| 평가 | 정의 |
| --- | --- |
| Closed-set Top-1 | 등록된 ID의 Query 중 최고 점수 ID가 맞는 비율. unknown 제외 |
| ID-level mAP | 각 Query에서 정답 ID prototype의 AP를 계산 후 평균. ID마다 prototype 하나이므로 AP=1/정답 순위, 즉 MRR와 동일 |
| Macro / micro | 주 선택 지표는 ID별 AP 평균의 macro mAP. Query 수가 많은 ID에 치우치지 않도록 macro Top-1과 micro도 함께 저장 |
| Pairwise Precision/Recall/F1 | 모든 Query–등록 ID 쌍에 같은 실물 여부를 부여해 threshold 판정. unknown의 모든 쌍은 negative |
| Query-level open-set | max cosine ≥ threshold이면 Top-1 ID로 수락, 아니면 unknown으로 거절 |
| Unknown FPIR | 수락된 미등록 Query / 전체 미등록 Query |
| Known FNIR | 1 − 올바른 ID로 수락된 등록 Query / 전체 등록 Query. 거절과 오식별을 분리 집계 |
| 추가 분석 | 실제/예측 ID, 정답 점수, 오답 최고 점수, 1·2위 차이, 오탐·미탐 목록 |

Query-level Precision/Recall/F1에서는 올바르게 수락한 known=TP, 잘못 수락한 unknown=FP, 거절한 known=FN이다. **known을 다른 ID로 수락한 경우는 FP와 FN에 각각 1을 더한다.** unknown 거절은 TN으로 따로 보고한다. Pairwise confusion과 이 식별 집계를 혼합해 단일 이진 confusion처럼 해석하지 않는다.

등록 1장/ID와 prototype 순위에서 mAP가 MRR인 한계를 명시한다. 다중 positive의 image-level mAP가 필요하면 승인 사진 ≥3장 ID에 등록 2장을 두고 평균하지 않은 이미지 순위의 AP를 계산하는 **별도 보조 평가**를 한다. 기본 비교의 분모·등록 수를 중간에 바꾸지 않는다.

### 6.3 임계값 선택과 고정

- 허용 오탐률이 아직 합의되지 않았으므로 연구 기본 기준은 **Validation query-level F1 최대**, 동점이면 높은 threshold다.
- 후보는 Validation max score의 고유값과 전체 수락/전체 거절 경계를 포함한다. `score >= threshold`를 양쪽 모델에서 동일하게 적용한다.
- Baseline과 Head는 score 분포가 다르므로 각각의 Validation에서 별도 threshold를 정한다. 같은 숫자를 강제하지 않고 같은 선택 규칙을 사용한다.
- pairwise 비교에는 Validation pairwise F1로 정한 별도 threshold를 저장한다. 운영 검색용 threshold와 파일 키를 구분한다.
- threshold·선택 기준·Validation manifest hash·모델 hash·동점 규칙을 `thresholds.json`에 저장한다.
- Test 명령은 이 파일을 읽기만 하고 최적 threshold를 선택하지 않는다. Test에서 sweep을 만들 경우에도 선택·배포 판단에는 사용하지 않는 사후 분석임을 표시한다.
- 추후 FPIR 상한이 정해지면 **Test를 열기 전** 선택 기준을 변경하고 Validation에서 보정한다. 현재 표본 규모에서 FP=0을 “오탐률 0 보장”으로 보고하지 않는다.

결과: 기존 이름의 similarity/ranking/threshold CSV를 보존하고 `query_decisions.csv`, `metrics.json`, `thresholds.json`, `experiment_config.json`을 추가한다. macro/micro, 분모, known/unknown 수, 제외 수를 저장한다.

## 7. 입력과 DINOv2 캐시

### 전처리 기본안

이번 요청의 허용 범위에 맞춰 **EXIF 방향 해석 → RGB → 전체 이미지 224×224 bicubic resize → [0,1] 변환 → 기존 ImageNet mean/std 정규화**로 통일한다. 임의 crop, 좌우반전, 회전 증강, 색상/밝기 변화, random erasing, MixUp/CutMix, 생성 이미지는 없다.

기존 구현의 256 resize + center crop과는 다르다. 전체 resize는 캐리어 끝이 center crop으로 잘리는 문제를 피하지만 종횡비를 왜곡할 수 있다. 이 선택은 학습 전 표본으로 입력 적합성을 확인하고 protocol에 고정한다. 변경이 필요하면 Baseline과 Head 모두 다시 캐시·평가하며 Test 성능으로 전처리를 고르지 않는다. 기존 center-crop CLI 기본값은 과거 결과 재현용으로 유지한다.

### 캐시 사용

Backbone이 완전히 동결되고 이미지 변환도 결정적이므로 **CLS 캐시를 기본 경로로 권장**한다.

- `facebook/dinov2-base`의 hidden size 768을 로드 시 확인한다. 다른 값이면 조용히 가정하지 않고 실패한다.
- Backbone `eval()`, 모든 parameter `requires_grad=False`, forward는 `inference_mode()`로 한 번만 수행한다.
- unit-length CLS를 CPU float32 배열로 저장한다. 학습 시 일반 tensor로 다시 읽어 Head의 autograd가 작동하도록 한다.
- 모든 분할의 frozen feature를 계산하는 작업은 fitting이 아니다. 다만 학습 loader에는 Train 행과 Train 라벨만 전달하고 Validation/Test는 optimizer 입력에서 차단한다.
- 캐시 키: 이미지 SHA-256 + 모델 ID/정확한 revision/가중치 hash + decoder/EXIF/alpha 정책 + 전처리 버전 + CLS/L2 설정.
- Train 외 데이터로 feature 통계를 학습하거나 공동 PCA/정규화를 fitting하지 않는다.
- 입력 또는 모델·전처리가 바뀌면 기존 캐시 사용을 거부한다. NaN/Inf·누락 행·차원·norm·키 중복을 검사한다.
- 처음에 실제 2~4장으로 이미지 직접 추론과 캐시 경로의 임베딩/검색 결과가 허용 오차 내 일치하는지 검증한다.

## 8. Head와 loss 비교

### 작은 고정 실험군

| 이름 | 구조 | loss |
| --- | --- | --- |
| B0 | Head 없음, 768차원 frozen CLS | 학습 없음 |
| H1-SC | Linear(768 → 128) + L2 normalize | Supervised Contrastive, temperature=0.1 |
| H1-TR | 같은 Linear Head | batch-hard triplet, cosine distance=1−cos, margin=0.2 |
| H2-SC | Linear(768 → 256) → GELU → Linear(256 → 128) + L2 normalize | 같은 Supervised Contrastive |
| H2-TR | 같은 MLP Head | 같은 batch-hard triplet |

Train의 서로 다른 실제 사진을 positive로 사용한다. 증강한 가상 view를 만들지 않는다. 매 배치 **P=8 ID × K=2개의 서로 다른 사진**을 기본으로 ID 균형 샘플링한다. epoch마다 Train ID를 시드 기반으로 섞어 모든 ID를 최소 한 번 포함하고, 각 ID의 사진 2장은 비복원 추출한다. 마지막 배치가 1 ID면 그 배치와 다른 ID를 보충해 최소 2 ID를 유지하며, 한 배치 안에서 같은 이미지로 positive를 복제하지 않는다. epoch당 step/ID 출현 수와 sampler RNG 상태를 기록한다. 사진 수가 많은 ID의 지배를 막고, 학습 가능한 ID가 8 미만이면 P를 줄이며 2 미만이면 학습을 중단한다.

Triplet의 가장 어려운 negative는 **검수된 Train ID 사이에서만** 고른다. 실물 불명확 ID를 negative로 강제하지 않는다. 작은/노이즈 데이터에서 batch-hard가 불안정할 수 있으므로 loss, active triplet 비율, positive/negative 거리, embedding collapse를 함께 본다.

### 학습·선택 규칙

- AdamW, lr=1e-3, weight_decay=1e-2, float32, 최대 100 epoch, gradient norm clip=1.0.
- seed 2026/2027/2028로 같은 네 후보를 반복한다. 무제한 구조/lr 탐색을 하지 않는다.
- 각 실행은 **Validation macro mAP 최고** checkpoint를 저장한다. 1e-4 이상 개선이 10 epoch 없으면 Early Stopping. 동점은 더 이른 epoch.
- 구조/loss는 세 seed의 Validation macro mAP 평균으로 선택한다. 동점이면 macro Top-1, 그다음 작은 Head 순서.
- 최종 후보와 seed별 checkpoint를 고정한 뒤 각각의 Validation threshold를 저장한다. Test에서 좋은 seed를 골라 대표 성능으로 내지 않는다.
- checkpoint: Head state, 구조/출력 차원, optimizer/RNG 상태(재개용), epoch, seed, Train/Validation 지표, split/cache/model hash, 설정/패키지 버전.
- `best`와 `last`를 분리하며 다른 run의 파일은 덮어쓰지 않는다. 재개 시 설정/hash가 다르면 실패한다.
- Backbone 전체 가중치를 run마다 복사하지 않는다. 고정된 snapshot 식별자와 Head만 저장한다.
- `model.train()` 호출이 Backbone을 train mode로 바꾸지 않도록 보장한다. optimizer parameter ID 집합은 Head의 학습 parameter 집합과 정확히 일치해야 한다.

## 9. 장치·메모리·Apple Silicon

| 항목 | 대략적 부담과 확인 방법 |
| --- | --- |
| DINOv2-base 가중치 | 약 86M parameter라 float32 약 0.32 GiB. 정확한 수는 실제 로드 후 기록 |
| Backbone 추출 | 입력 batch 기본 4, 부족하면 2/1로 줄임. forward 활성값·라이브러리·원본 decode까지 포함한 실제 peak를 측정 |
| CLS 캐시 850×768 float32 | 2,611,200 bytes, 약 2.49 MiB + 메타데이터 |
| H1 / H2 | 약 9.8만 / 23만 parameter. float32 가중치는 약 0.38 / 0.88 MiB, optimizer 등 추가 |
| Head 학습 | 캐시만 읽으면 Backbone을 메모리에 올릴 필요 없음. B=16의 pairwise 행렬도 작음 |
| 원본/디스크 | 이미지 목록상 약 383 MiB. 복사·다운로드 ZIP·HF 캐시·실험 산출물과 실제 여유 공간은 별도 확인 |

이는 측정 결과가 아닌 계산/예상이다. 전체 실행의 GPU/MPS 메모리를 Head 크기만으로 판단하지 않는다. 모든 원본을 한꺼번에 디코딩하지 않고 배치 단위로 처리한다.

- 장치 선택은 `--device auto|cuda|mps|cpu`. CPU에서도 모든 단계가 동작해야 한다.
- macOS arm64의 별도 venv에서 지원되는 Python/PyTorch/Transformers/Pillow 조합과 HEIC/WebP decoder를 실제 확인하고 버전을 저장한다.
- MPS 기본 float32, mixed precision·fused optimizer·CUDA 전용 연산은 초기 범위에서 사용하지 않는다. DataLoader `num_workers=0`부터 시작한다.
- MPS 연산 실패를 정상 완료로 숨기지 않는다. CPU fallback을 명시적으로 선택하고 로그에 장치 변경을 남긴다.
- Python/NumPy/PyTorch와 sampler seed, 지원되는 deterministic 옵션을 고정한다. 장치 간 bitwise 일치를 보장하지 않고 CPU 기준 허용 오차를 검증한다.
- 초기 extraction 메모리/속도 점검 뒤 batch 크기를 정하며, 이미지 배치 변경은 이미지별 결정적 임베딩의 동등성 검사를 통과해야 한다.
- Linux 검증 결과를 Mac/MPS 검증 완료로 기록하지 않는다.

## 10. 비교·오류 분석·개선 실패 해석

1. Baseline과 최종 Head의 같은 Test Query에 대한 Top-1, macro/micro mAP, pairwise 및 query-level Precision/Recall/F1, FPIR/FNIR, 오식별/거절 건수를 나란히 보고한다.
2. seed별 결과와 평균·분산을 저장한다. 쌍을 맞춘 ID 단위 bootstrap(제품 그룹 의존성이 있으면 그룹 단위)으로 성능 차이의 95% 구간을 보고한다. Query 각각을 독립 표본으로 부풀리지 않는다.
3. 사전에 정의한 같은 제품·유사 외관 Hard Negative subset을 따로 보고한다. 상품 모델/색상/방향/가림/출처와 1·2위 margin을 비교한다.
4. 전체 오류를 지표 선택 이후 분석한다. Test의 어려운 ID를 빼거나 threshold를 다시 골라 같은 Test에서 개선을 주장하지 않는다.
5. Train 성능 상승 + Validation 하락은 과적합, positive/negative 거리가 함께 무너짐은 collapse, 고유 실물 근거 부족은 라벨 문제, source별 성능 차이는 배경/출처 shortcut 가능성으로 분석한다.
6. 캐시 차원·L2/prototype 정규화·Head gradient·sampler positive pair·checkpoint 선택·threshold hash를 먼저 점검해 구현 오류와 데이터/표현 한계를 구분한다.
7. Baseline이 이미 포화이면 작은 데이터와 128차원 투영이 정보를 잃을 수 있다. Head-only가 근본적인 도메인 차이를 해결한다고 가정하지 않는다.
8. 개선 구간이 0을 포함하거나 오탐이 악화되면 “확실한 개선 없음”으로 기록하고 Baseline을 유지할 수 있다. Test를 계속 튜닝하지 않고 별도 데이터/후속 실험을 제안한다.
9. 단일 session01, 유사 프레임, 상품 사진 중심 자료는 독립 세션·수취대 일반화 근거가 약하다. 검증된 독립 자료 없이는 “실제 공항 성능 개선”을 주장하지 않는다.

## 11. 제안하는 변경 파일

아래는 **구현 시 만들거나 수정할 파일 목록**이다. 이번 계획 단계에서는 이 코드들을 생성하지 않았다.

| 경로 (`dinov2-carrier-baseline/` 기준) | 역할 |
| --- | --- |
| `reid_core.py` (신규) | RGB 로딩·공통 전처리·device·frozen CLS·prototype의 공통 함수. 기존 코드에서 필요한 부분만 추출 |
| `audit_dataset.py` (신규) | 재귀 목록·디코딩/해시·중복 후보·검수 CSV. 원본 쓰기 금지 |
| `split_dataset.py` (신규) | 승인 라벨/누출 그룹 기반 분할, Gallery/Query/unknown manifest와 보고서 |
| `embedding_cache.py` (신규) | 고정 모델 revision·전처리 기반 추출, cache key/정합성 검증 |
| `head_models.py` (신규) | 두 Head와 두 loss, PK sampler 또는 학습 보조 함수 |
| `finetune_head.py` (신규) | Train-only loader, Validation/early stop, checkpoint·재개 |
| `evaluate_reid.py` (신규) | Baseline/Head 공통 순위·open-set 평가, calibrate와 evaluate 하위 명령 |
| `configs/head_only.yaml` (신규) | 위 기본값·seed·환경변수명. 실제 원본 절대 경로는 Git에 넣지 않음 |
| `tests/test_protocol.py`, `test_training.py`, `test_inputs.py`, `test_metrics.py` (신규) | 아래 의미 있는 자동 검증 |
| `main.py` (수정) | 필요 시 공통 함수 import. 과거 CLI·기본 center crop·CSV 의미 유지 |
| `requirements-head.txt`, `requirements-dev.txt` (신규) | HEIC/YAML 및 테스트 의존성. 설치 검증 후 정확한 버전 기록 |
| `README.md` (수정) | 데이터 설정, 새 CLI, Mac 설치, 평가 지표 구분과 한계 |
| 저장소 루트 `.gitignore` (수정) | WebP/HEIC 대소문자, ckpt/bin 및 데이터/캐시/run 폴더 제외 |
| 저장소 루트 `projects.md` (추가 기록) | 단계별 실제 수행 증거와 다음 작업 |

### 예정 CLI 계약과 실행 순서

**다음 명령은 아직 존재하지 않는 신규 스크립트의 구현 후 인터페이스 제안이다. 현재 실행 가능한 명령으로 표시하지 않는다.** 아래의 출력 root는 원본/저장소 밖 실제 경로로 설정해야 한다.

```bash
# macOS에서는 실제 checkout 경로에서, 클라우드에서는 확인된 아래 경로에서 시작
cd /workspace/MyCarrier/dinov2-carrier-baseline

# 1. 구현 및 의존성 설치 후 전체 검수 입력 생성
python audit_dataset.py --data-root "$CARRIER_DATA_ROOT" --output-dir "$CARRIER_RUN_ROOT/audit-v1"

# 2. 사람이 identity_map/review CSV를 검수하여 approved_manifest 생성한 뒤
python split_dataset.py --manifest "$CARRIER_RUN_ROOT/audit-v1/approved_manifest.csv" --config configs/head_only.yaml --output-dir "$CARRIER_RUN_ROOT/protocol-v1"

# 3. 전체 고정 CLS 캐시 생성: 모델 확보와 revision 고정 후
python embedding_cache.py --protocol "$CARRIER_RUN_ROOT/protocol-v1/protocol.json" --data-root "$CARRIER_DATA_ROOT" --device auto --output-dir "$CARRIER_RUN_ROOT/cache-v1"

# 4. Validation Baseline 순위 평가 + threshold 보정
python evaluate_reid.py calibrate --representation baseline --split validation --protocol "$CARRIER_RUN_ROOT/protocol-v1/protocol.json" --cache-dir "$CARRIER_RUN_ROOT/cache-v1" --output-dir "$CARRIER_RUN_ROOT/baseline-val"

# 5. 네 Head/loss × 세 seed의 Train/Validation 실행
python finetune_head.py --config configs/head_only.yaml --protocol "$CARRIER_RUN_ROOT/protocol-v1/protocol.json" --cache-dir "$CARRIER_RUN_ROOT/cache-v1" --output-dir "$CARRIER_RUN_ROOT/head-search"

# 6. 선택한 Head의 Validation threshold 보정
# SELECTED_HEAD는 Validation으로 선정한 실제 checkpoint 파일 경로
python evaluate_reid.py calibrate --representation head --checkpoint "$SELECTED_HEAD" --split validation --protocol "$CARRIER_RUN_ROOT/protocol-v1/protocol.json" --cache-dir "$CARRIER_RUN_ROOT/cache-v1" --output-dir "$CARRIER_RUN_ROOT/head-val"

# 7. 모델/프로토콜 고정 후 같은 Test를 평가. 세 seed는 동일 절차 반복
python evaluate_reid.py evaluate --representation baseline --split test --thresholds "$CARRIER_RUN_ROOT/baseline-val/thresholds.json" --protocol "$CARRIER_RUN_ROOT/protocol-v1/protocol.json" --cache-dir "$CARRIER_RUN_ROOT/cache-v1" --output-dir "$CARRIER_RUN_ROOT/baseline-test"
python evaluate_reid.py evaluate --representation head --checkpoint "$SELECTED_HEAD" --split test --thresholds "$CARRIER_RUN_ROOT/head-val/thresholds.json" --protocol "$CARRIER_RUN_ROOT/protocol-v1/protocol.json" --cache-dir "$CARRIER_RUN_ROOT/cache-v1" --output-dir "$CARRIER_RUN_ROOT/head-test"
```

CLI들은 기본적으로 기존 출력 경로 덮어쓰기를 거부하고 run별 명확한 출력 경로를 요구한다. 실제 구현 README에서 설치·검수 수동 단계·후보 선택·seed별 경로를 구체화한다.

## 12. 구현 시 필수 자동 테스트

| 검증 | 반드시 잡아야 할 실패 |
| --- | --- |
| 분할 누출 | 같은 canonical ID/바이트 hash/pixel hash/파생 원본/누출 그룹이 두 상위 분할에 있으면 실패 |
| 역할 누출 | Gallery와 Query가 동일 이미지/복제, unknown ID가 Gallery에 존재, Query 정답 누락 |
| 재현성 | 입력 순서가 달라도 같은 seed/내용의 manifest와 hash가 같음 |
| Backbone 동결 | 학습 1 step 전후 실제 Backbone parameter·buffer 불변, grad=None, eval 유지, optimizer는 Head만 포함 |
| Head 학습 | 유효 positive/negative 배치에서 Head grad가 유한하고 실제 가중치가 바뀜. loss 역전파 전체를 inference mode로 감싼 실수 검출 |
| 입력 호환성 | JPG/PNG/WebP/HEIC, EXIF, grayscale/RGBA, 종횡비 차이 → 규정된 float32 RGB tensor. decoder 미설치·손상은 명시적 상태 |
| 캐시 일치 | 직접 추론 vs 캐시, CPU vs 사용 가능한 MPS/CUDA의 norm·차원·cosine 허용 오차. stale cache 및 누락 행 거부 |
| 지표 정답 | 손계산 가능한 순위/AP, wrong known 수락의 FP+FN, unknown 거절, threshold 동점/경계 검증 |
| Test 격리 | Test calibrate 금지, thresholds의 Validation/모델 hash 검증, Test 라벨 변경이 학습·선택에 영향 없음 |
| 예외 | 빈/단일 사진 ID, 불균형, 검수 후 사진 부족, NaN, 누락 checkpoint, 출력 충돌, 잘못된 data-root |
| 원본 보존 | audit/캐시/학습 후 원본 파일 hash 목록 불변. 출력 root가 원본 내부이면 실패 |
| Git 제외 | WebP/HEIC/체크포인트/캐시/run 샘플 경로의 ignore 검증. 기존 추적 CSV/히스토그램은 보존 |
| 실행 확인 | tiny fixture로 전체 CLI 연결, 실제 모델 소량 smoke, Mac/MPS 소량 실행을 각각 구분 |

실제 Backbone/장치 테스트는 모델과 해당 장치가 있을 때만 수행하고, 나머지는 offline fixture로 검증한다. 없는 장치는 skip 사유를 명시한다. synthetic fixture는 소프트웨어 검증용이며 학습 데이터/성능 수치에는 포함하지 않는다.

## 13. 단계별 작업과 완료 게이트

| 순서 | 작업 | 완료 조건/다음 단계 진입 기준 |
| --- | --- | --- |
| 0 — 이번 작업 | 코드·기록·Drive 목록·표본 조사 및 계획 문서화 | 174 ID/850 엔트리 근거와 미확인 항목 기록. 구현 착수 전 계획 검토 |
| 1 | 환경·원본 복원, audit/입력 지원/Git 제외 구현 | 실제 data-root 확인, HEIC 포함 전체 디코딩 결과·누락/중복 목록, 원본 불변 |
| 2 | 라벨·출처·제품 그룹 검수 | C05/C06/C15와 모든 ID의 실물 근거, 승인/제외/보류 수량 정산. 주 실험에 미해결 라벨 없음 |
| 3 | split/evaluator 및 자동 테스트 구현 | ID/제품·중복 그룹 누출 없음, known/unknown·등록/Query 목록과 seed/hash 고정 |
| 4 | frozen CLS 캐시 및 신규 Baseline | 직접 추론/캐시 일치, Validation threshold 저장, 아직 Test로 선택하지 않음 |
| 5 | Head-only 학습/Validation 비교 | 동결·Head gradient 검증 통과, 네 후보×세 seed 기록, best checkpoint/최종 후보 고정 |
| 6 | 최종 Test 비교·오류 분석 | 동일 조건 결과 CSV/설정/지표·불확실성·Hard Negative 분석. 개선 없음도 결과로 보존 |
| 7 | 재현 문서·기록 정리 | 명령·환경·manifest/checkpoint hash·실행/미실행 구분, 데이터/대형 artifact 미커밋 확인 |

중단 사유는 경로 미확인, HEIC 누락, 실물 라벨 미해결, 평가 가능한 그룹/표본 부족, 누출 검사 실패, Backbone 변경, 지표/캐시 불일치다. 해당 단계의 실패를 건너뛰고 모델 성능을 산출하지 않는다.

### projects.md 갱신 원칙

- 각 중요 단계 완료 후 **기존 기록을 삭제·재작성하지 않고** 날짜가 있는 새 항목을 추가한다. 과거 AI 실험/CO3D/예비 수치는 역사로 보존한다.
- 단계별로 목적, 실제 실행 명령/환경, 입력·분할 hash, 산출물 경로, 실행한 검사와 결과, 미실행/blocked 사유, 다음 작업을 남긴다.
- 모델 추론·학습·테스트·Mac 검증을 각각 구분한다. 계획 작성/fixture 통과를 학습 완료 또는 실제 성능 검증으로 쓰지 않는다.
- 원본 이미지, 전체 개인 경로 manifest, embedding cache, 모델 snapshot, 대용량 checkpoint는 Git 밖에 둔다. Git에는 코드·설정 예시·집계/비교 보고서와 필요한 artifact hash만 남긴다.
- 이번 갱신은 조사·계획 수립 사실만 기록한다. 실행하지 않은 학습·자동 테스트의 완료 표시는 하지 않는다.

## 14. 계획 확정 전에 확인할 판단 항목

기술 기본안은 위와 같이 구체화했다. 구현으로 넘어갈 때 우선 확인할 것은 **현재 계획의 채택**, 원본 복원 위치, C05/C06/C15 및 상품 이미지의 실물/출처 검수 책임과 근거다. 허용 오탐률이 정해지기 전에는 Validation F1 기준의 연구 비교로 제한한다.

전체 손상/중복·실물 라벨 검수, 실제 split 파일, 모델 가중치 확보, 신규 Baseline 수치, 학습 결과, 자동 테스트와 Mac/MPS 검증은 **아직 없다**. 이 문서는 해당 작업의 순서와 통과 조건을 정한 실행 계획이다.

## 후속 기록 — 2026-11-02 Phase 1 구현

위 계획 작성 이후 Phase 1 Audit을 구현하고 실제 850개 파일의 전체 디코딩/해시 검사, Contact Sheet 및 자동 테스트 41개를 실행했다. 세부 결과와 남은 검수는 [Phase 1 결과 보고서](phase1_dataset_audit_results_2026-11-02.md)와 projects.md의 후속 항목을 따른다. 승인 실물은 아직 없으며 split/학습/Test는 미실행이다. 위 본문의 미실행 표시는 계획 작성 당시의 상태다.
