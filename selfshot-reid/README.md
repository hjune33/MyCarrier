# 자체 촬영 RGB · Frozen DINOv2

CO3Dv2와 별도 데이터/실험입니다. 기존 CO3D CSV·Crop·Phase 1·DINOv2 베이스라인/결과는 변경하지 않습니다. [실제 결과 및 한계](reports/SELFSHOT_REPORT.md)를 먼저 확인하세요. **전체 데이터셋은 미완료이며 확인된 실물 부분집합만 평가했습니다. 파인튜닝은 하지 않습니다.**

## 실제 입력과 정답 범위

- [Drive 캐리어사진](https://drive.google.com/drive/folders/1ahliT3jK5Zlo6y09JAUC4pXM9VfGnPoW): 21폴더/JPG75장/142,487,047 bytes. MOV4개는 받지 않았습니다.
- 75장은 원본 사진42/등록사진3/영상크롭30입니다. 05의 복수 객체를 분리한 manifest는84행(원본사진 ROI51/등록3/영상30)입니다. 원본75장과 ROI84개는 다른 수량입니다.
- 후보 ID22개 중 **사용자 확인5개**, pending17개. 14/15는 `MC_014_015_BLACK_SOFT` 하나, 네이비 small/large 및 그레이 small/large는 각 별도 ID입니다. 그레이4장은 같은 두 실물이라는 사용자 후속 확인을 반영했습니다. 나머지는 일부 관계 미확인이라는 답변에 구체적 폴더 지정이 없어17개 모두 pending입니다.
- 정확한 원본 provenance: `reports/source-metadata.json`, `source-inventory.csv`. raw JPG는 ID별 파일명으로 Git 제외 `datasets/selfshot-reid/originals/<Drive-ID>.jpg`에 보존합니다. 원본은 읽기 전용 취급, SHA·크기·디코딩 검증. EXIF GPS는 manifest로 수집하지 않습니다.
- `manifest.csv`의 `physical_id`는 확인된 ID만 채웁니다. 미확정 ID는 별도 `candidate_physical_id`입니다. `object_count`는 주석 대상 개수이며 배경/부분 노출된 다른 캐리어 전수를 센 값이 아닙니다.
- `source_video_id=testN`은 파일명 기반의 잠정 출처 그룹입니다. 다른 촬영 세션/독립 영상 또는 다른 실물의 증거가 아닙니다. capture_session은 미확인 상태로 유지합니다.

## 설치와 데이터 복원

Python3.12·Node22(Mac 권장). 기존 baseline 환경을 바꾸지 않는 별도 가상환경입니다.

```bash
python3.12 -m venv selfshot-reid/.venv
selfshot-reid/.venv/bin/python -m pip install -r selfshot-reid/requirements.txt
```

원본은 Git에 없습니다. 로컬 사본이 없으면 위 Drive의 **21개 하위 폴더만** 내려받아 압축을 푸세요. 루트 MOV4개는 선택하지 않습니다. 폴더/한글 파일명은 원래대로 유지합니다. 예:

```text
/persistent/캐리어사진/
  캐리어05_네이비_브라운지퍼/*.jpg
  캐리어05_그레이_브라운지퍼/*.jpg
  캐리어14_블랙_소프트_test4/*.jpg
  캐리어15_블랙_소프트_test5/*.jpg
  ...
```

```bash
selfshot-reid/.venv/bin/python selfshot-reid/prepare.py import-local \
  --source-dir /persistent/캐리어사진
selfshot-reid/.venv/bin/python selfshot-reid/prepare.py prepare
```

NFC/NFD 한글 이름을 정규화해 원본 파일명·SHA로 매칭합니다. 다른 파일을 추측해 쓰거나 원본을 수정하지 않습니다. 누락/다른 SHA면 중단하고 필요한 정확한 파일명을 보여줍니다. 이미 검증된 원본은 재사용하고 변경된 기존 원본은 덮어쓰지 않습니다. import는 MOV/모델을 복사하지 않습니다. 실제75장 임시 복원·SHA/디코딩 검증과75장 재사용 재실행을 확인했습니다.

이번 환경은 로컬 macOS입니다. 초기 iCloud 사본은 dataless로 즉시 읽히지 않아 공식 인증 Drive 커넥터로75장을 확보했습니다. 추출 Crop/캐시까지 포함한 로컬 루트는 약1.3GiB, 가상환경은 약693MiB였습니다. 원본+현재 Crop 버전만으로도 약575MiB이며 모델/이전 버전은 별도입니다. Git은 원본·Crop·가중치를 복원하지 않습니다. 장기 보존하려면 이 데이터 루트와 SHA 목록을 별도 백업 매체에 복사해야 합니다. 이번에는 외부 장치/클라우드의 영속성을 검증하지 않았습니다.

## Crop과 검수

기존 `co3dv2-reid/crop_evaluation.py`의 bbox·PNG를 읽기만 하여 재사용합니다. EXIF 회전 후 RGB 좌표, 긴 변5% 여백·종횡비 유지·원본 해상도 PNG를 저장합니다. 다중 객체는 사각형별 safe 영역에서 여백 확장을 제한합니다. 접촉/가림 때문에 독립 사각형이 불확실하면 pending이며 기본 지표에 사용하지 않습니다. 원본 경계 밖을 생성/복원하지 않습니다. EXIF 외에 물체를 임의 회전하지 않습니다.

`roi-observations.json`은 **AI RGB 제안**입니다. 전체75장 개요·05의 분리 확대와 기본 후보12장 Crop을 검토했지만75장 전체의 원본 해상도 사람 품질 검수를 뜻하지 않습니다. 후보40/pending44의84개 중 **확인된 ID+명확한 AI RGB12개만** 기본 실험에 사용했습니다. 사람 RGB 승인 수는0입니다.

- `identity-review.csv`: 후보22행. 확정은 physical_id·근거·검수자·날짜를 요구하며 기존 사용자 확인5개를 임의 변경하지 않습니다.
- `rgb-review.csv`: 객체84행. `roi_status`/`rgb_status`: pending/accept/reject. 실제 사람 판정에는 근거·검수자·날짜가 필요합니다. 사람 reject는 AI 후보보다 우선합니다. 기존 편집·원본 SHA를 보존합니다.
- `priority-review.csv`: 이미 확인된05의 불확실 ROI9개만 모은 우선 큐입니다. 14/15의 identity는 다시 확인할 필요가 없으며, 원본 잘림을 허용할 추가 진단 범위만 별도 판단합니다.
- `readiness.json`의 `review_page`: 원본·RGB ROI·letterbox224 미리보기와14페이지 Contact Sheet. status의 model_executed=false는 **데이터 준비 단계**를 뜻하며 실제 모델 실행 증거는 `environment.json`과 `evaluation-results.json`입니다.

검수 입력이 바뀌면 원본/검수/프로토콜 해시가 다른 파생 폴더가 생깁니다. 이전 버전은 보존합니다. 최종 확정 판정을 AI가 채우지 않습니다. 평가 결과를 본 뒤 선정안을 바꾸면 기존 결과를 덮어쓰지 말고 소형 report 파일들을 새 버전 폴더로 복사한 뒤 `--report-dir`·`--observations`로 새 실험을 실행하세요. 같은 output의 `evaluation-plan.json`과 입력이 다르면 차단합니다.

## Frozen 실행

기본 전체 readiness 검사는 pending17개 때문에 실패합니다. 아래 **명시적인 부분집합 모드**만 확인된 ID를 사용합니다. 이 옵션은 pending 라벨을 확정하거나 품질 조건을 완화하지 않습니다.

```bash
selfshot-reid/.venv/bin/python selfshot-reid/prepare.py check-ready
# 현재 의도된 실패: 17 candidates pending
selfshot-reid/.venv/bin/python selfshot-reid/prepare.py check-ready --confirmed-only
selfshot-reid/.venv/bin/python selfshot-reid/evaluate.py --confirmed-only \
  --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415
```

공식 모델의 immutable commit을 고정하고 기존 baseline `choose_device`/`embed_paths`의 CLS L2 정규화 추출을 재사용합니다. eval/모든 requires_grad=false/inference_mode, optimizer0회. MPS가 없으면 기존 함수가 CPU를 선택합니다. 실제 검증은 Mac MPS이며 CPU 추론은 실행하지 않았습니다.

**첫 실행 전 고정한 전처리**는 회색128·BICUBIC·종횡비 유지 letterbox224+ImageNet 정규화입니다. 기존 resize256/center224는 별도 실험이며 이번에는 실행하지 않았습니다. 가로로 촬영된 물체를 자동으로 세로 정렬하지 않았으므로 시점과 물체/카메라 roll이 함께 달라지는 제약이 있습니다. 전체 모델 입력과 원본 해상도 ROI를 모두 저장합니다.

Gallery 규칙: 등록사진→직접사진→영상크롭, 정확한 정면→복합정면→측면→후면→상단, 같은 시점이면 단독 대상→복수 대상, 파일명/ID. 임베딩 추출 전에 멤버십을 동결합니다. 기본은 적합 사진1개 이상인4개 ID가 Gallery에 있으며, Query를 만들 수 있는 ID는 네이비2개뿐입니다. 다른 실물의 같은 사진 ROI라도 **원본 SHA 전체가 Gallery와 Query 양쪽에 걸치면 제외**합니다.

등록1/2 비교는 사진2개를 먼저 예약한 동일2개 ID와 공통 Query5개를 양쪽 모두에 사용합니다. normalized mean/max를 각각 계산합니다. 이 비교는 기본4개-ID/7-Query 실험과 모집단이 달라 직접 증감 비교하지 않습니다. 작은 네이비의 등록2장은 둘 다 정면이어서 '서로 다른 두 시점 등록' 효과를 검증하지 않습니다.

## 산출물·검증·남은 작업

- `basic-ranking.csv`: 정답/예측·Top1/true/최고오답 cosine·margin·true rank·시점. `evaluation-results.json`: Top1/3·Recall@K·ID/시점별 결과·혼동행렬·paired 변화. K가 ID수보다 크면 effective_k도 기록합니다.
- `hard-negative-ranking.csv`: 기본 Query7개의 nearest impostor/margin. `all-RGB-negative-pairs.csv`: 기본 RGB12개 전체45개 다른 실물 이미지 쌍, `negative-physical-pairs.csv`:6개 실물 관계. 후자의 Top10은 image-pair mining이며 검색 정확도와 구분합니다. 같은 원본의 두 실물 쌍은 표시하고 독립 표본으로 해석하지 않습니다.
- `hard-positive-ranking.csv`: 동일 실물 낮은 cosine 순. `14-15-cross-folder-positive.csv`:9쌍. `14-15-diagnostic-ranking.csv`: 양방향6개 부분 관찰 Query의 순위/마진. 모두 실제 관측 결과이며14/15를 음성으로 사용하지 않습니다.
- 이미지 비교: Git 제외 `datasets/selfshot-reid/error-analysis/`의 `all-RGB-hard-negative-*`, `hard-negative-*`, `hard-positive-*`, `14-15-*` JPG.
- `unknown`: 현재5확정/4기본 Gallery ID와 승인된 독립 Validation/Test split 부재 때문에 미실행. threshold/FP/FN/precision/recall/F1/rejection은 null입니다. 과거0.79를 쓰거나 Test에서 threshold를 고르지 않습니다. FAR/FPR·FNIR 정의는 JSON에 남깁니다. 실제 Train/Validation/Test 분할·파인튜닝 데이터셋은 생성하지 않습니다.

```bash
selfshot-reid/.venv/bin/python -m unittest discover -s selfshot-reid/tests -v
selfshot-reid/.venv/bin/python selfshot-reid/tests/verify_real.py
# 이미 캐시에 있는 모델의 동일 MPS 재실행(네트워크 사용 없음)
HF_HUB_OFFLINE=1 selfshot-reid/.venv/bin/python selfshot-reid/evaluate.py --confirmed-only \
  --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415
```

CI는 모델/원본/인증 없이 합성 fixture의18개 논리 테스트만 실행합니다. 실제75원본·84ROI·18임베딩·검색 재계산·G/Q SHA누출0·공통 Query일치·보호4447파일·동일MPS 반복/CSV 검증은 `tests/verify_real.py`의 별도 로컬 결과입니다. 실제 브라우저 클릭/ROI 편집 UI 테스트는 이번에 실행하지 않았습니다. 정적 검수 링크266개는 확인했습니다.

후속은 미확인 실물 관계와 ROI9개를 좁혀 확인한 후 **새로 사전 고정한 실험**으로 시점/회전/등록 구성의 영향을 분리하는 것입니다. 같은 Test에서 발굴한 hard subset을 학습/모델 선택에 사용하면 그 Test를 독립 성능으로 재사용할 수 없습니다. 파인튜닝의 필요성·효과는 아직 검증되지 않았습니다.
