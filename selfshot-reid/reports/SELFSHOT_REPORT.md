# MyCarrier — 자체 촬영 Frozen DINOv2 실제 결과

2026-10-15 · 원격 d3c8be4에서 시작 · 기존 Draft PR #1 · **전체 데이터셋 미완료, 확인된 실물 부분집합의 동일 세션 예비 평가**. 파인튜닝/YOLO/FAISS/CO3D 모델 실행 없음.

## 데이터와 정답 범위

Google Drive 공식 인증 커넥터에서21폴더/JPG75장/142,487,047bytes와 미다운로드 MOV4개를 확인했다. 초기 로컬 iCloud 사본은 dataless로 읽기가 지연되어 검증 가능한 원본으로 즉시 재사용하지 못했다. JPG75장만 확보해 원본 크기·자체 SHA-256·디코딩을 확인했다. SHA는 내려받은 원본의 재현/복사 무결성 기준이며 Google이 공개한 별도 checksum과 동일하다고 주장하지 않는다. 원본은 ID별 파일명으로 보존했고 MOV는 받지 않았다.

원본 출처는 직접사진42/등록사진3/영상크롭30이다. 05 복수 개체를 각각 분리해 객체 manifest84행(직접사진 ROI51/등록3/영상30)을 만들었다. 원본75장과 객체84개는 별도 수량이다. 화면의 상자/광고/부분 노출 캐리어 전부를 정답 객체로 주석한 것은 아니다.

후보 ID22개 중 **사용자 확인5개**, 나머지17개 pending이다. 사용자는 나머지 중 일부 관계 미확인이라고 답했으며 어떤 폴더인지 지정하지 않아17개를 임의로 승격하지 않았다. **전체 실물 수가22개로 확정된 것이 아니다.** 새 사용자 확인에 따라 그레이4장도 같은 small/large 한 쌍으로 반영했다.

| 확정 physical_id | 전체 객체 행 | 기본 RGB 후보 | 별도 진단/보류 |
|---|---:|---:|---|
| MC_005_NAVY_SMALL | 8 | 6 | 2 ROI/경계 pending |
| MC_005_NAVY_LARGE | 5 | 4 | 1 원본 경계 pending |
| MC_005_GRAY_SMALL | 4 | 1 | 3 혼입/원본 경계 pending |
| MC_005_GRAY_LARGE | 4 | 1 | 3 혼입/원본 경계 pending |
| MC_014_015_BLACK_SOFT | 6 | 0 | 부분 관찰 진단6개 |

다른17개 후보의57행은 실물 정답 미확정으로 모델 입력에서 제외했다. 확인된5개에 해당하는27개 객체 중12개만 기본 후보이고, 14/15의6개는 부분 관찰 진단이다. 총 **18개 RGB Crop의 실제 임베딩**을 추출했다. 현재 사람 RGB/ROI accept는0개이며 기본12개는 사용자 확인 ID+명확한 **AI RGB 검토** 조건이다. 사람 최종 ROI 승인을 뜻하지 않는다.

## RGB와 프로토콜 고정

기존 CO3D bbox/PNG 코드를 읽기만 하여 재사용했다. EXIF 회전 후 RGB 픽셀에서5% 여백과 native 종횡비를 유지했다. 두 캐리어가 함께 있는05는 개별 bbox와 safe 영역으로 여백을 제한한다. 애매한 사각형 분리는 pending이다. 원본에 없는 본체/바퀴를 복원하지 않았고 원본 RGB/기존 CO3D/베이스라인을 수정하지 않았다.

최초 임베딩 실행 전에 **BICUBIC+회색128 letterbox224+ImageNet 정규화**와 Gallery 규칙을 고정했다. baseline resize256/center224는 비교 실험으로 실행하지 않았다. EXIF 외에 물체를 세로로 재정렬하지 않았다. 따라서 물체의 면뿐 아니라 물체/카메라 roll 차이가 같이 존재한다. 모델/입력 변경 효과를 학습 효과로 해석하지 않는다.

Gallery는 등록사진→직접사진→영상크롭, 정면→복합정면→측면→후면→상단, 같은 시점이면 단독 대상 우선, 이후 파일명/ID 순이다. 프로토콜/ROI/멤버십을 모델 점수 전에 고정했고 결과를 보고 바꾸지 않았다. 첫 실행 기록은 로컬 history에 보존했다. 준비 단계 프로토콜 메타데이터를 최종 정렬한 뒤 동일 이미지·Crop SHA·역할을 재확인해 반복했으며 선택/점수에 따른 재선정은 없었다.

기본 Gallery4개 ID는 네이비 S/L 정면(#22/#19), 그레이 S/L 측면(#15의 별도 ROI)이다. 그레이는 각1장뿐이라 **Gallery distractor만 존재하며 그레이 Query 정확도는 측정하지 못했다**. Query는 네이비S4장/L3장, 총7장(상단5/측면2)이다. 사진#19 등 두 실물 ROI가 하나의 원본 SHA를 공유하면 해당 원본 전체를 Query에서 제외했다. 같은 원본의 다른 실물을 Gallery와 Query로 나누지 않는다.

## 실제 실행 환경

- Apple Silicon macOS26.5.1 / Python3.12.14 / MPS 사용 가능·실제 MPS 실행.
- facebook/dinov2-base revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`, 저장 safetensors SHA `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`.
- PyTorch2.8.0 / Transformers4.57.1 / Pillow12.3.0 / NumPy2.3.5. 전체86,580,480 parameters의 requires_grad=false, eval, inference_mode, eager attention, seed42, optimizer0회.
- 보존한 baseline의 choose_device/embed_paths를 재사용한 CLS768차원·L2 정규화·cosine. CPU fallback 코드는 있으나 실제 CPU 추론은 미실행이다.
- 모델 가중치·원본·Crop·임베딩은 Git 제외다. 코드/CSV/소형 JSON/보고서만 Git 관리한다.

## 기본 재식별 — 4 Gallery IDs / 7 Query

| 지표 | 실제 결과 |
|---|---:|
| Top-1 / Recall@1 | 0/7 = 0% |
| Top-3 / Recall@3 | 5/7 = 71.43% |
| Recall@5 | 7/7, 단 effective K=4라 전체 Gallery 포함 |
| 네이비 작은 실물 | 0/4 |
| 네이비 큰 실물 | 0/3 |
| 상단 Query | 0/5 |
| 측면 Query | 0/2 |

혼동행렬: 네이비S→그레이S3건, 네이비S→네이비L1건, 네이비L→그레이S3건. 모든7개 Query의 true cosine minus 최고 오답 cosine이 음수이며 약 **-0.214~-0.032**다. 검색 실패는 실제 관측이지만, 7장/2개 Query 실물/한 제품군/공유 배경·촬영 조건의 결과이다. 공항 성능이나 DINOv2 전체 성능으로 일반화하지 않는다. 독립 표본 가정의 신뢰구간도 보고하지 않는다.

## Hard Negative — 전체45개 다른 실물 이미지 쌍

기본 RGB12개 사이의45개 음성 이미지 쌍/6개 서로 다른 실물 관계를 계산했다. 다음은 **사후 채굴한 cosine 상위10개 이미지 쌍**이다. 이미지 쌍 수와 물리 개체 쌍 수를 혼동하지 않는다. 같은 원본 안의 다른 실물은 실제 음성이지만 상관된 관측이다. 이 표는 별도 hard subset의 검색 정확도가 아니다. 기본 Query7개의 nearest impostor와 margin은 별도 hard-negative-ranking.csv에 보존했다.

#번호는 roi-observations.json/source overview의0부터 시작하는 source_index이며 전체 파일명/Drive ID는 CSV로 추적한다.

| 순위 | 이미지 A | 이미지 B | cosine | 같은 원본 |
|---:|---|---|---:|---|
| 1 | 네이비S #16(상단) | 네이비L #17(상단) | 0.864211 | False |
| 2 | 네이비L #19(정면) | 네이비S #22(정면) | 0.851029 | False |
| 3 | 네이비S #16(상단) | 네이비L #18(상단) | 0.842080 | False |
| 4 | 네이비L #18(상단) | 네이비S #18(상단) | 0.838840 | True |
| 5 | 네이비L #20(측면) | 네이비S #20(측면) | 0.833947 | True |
| 6 | 네이비L #19(정면) | 네이비S #19(정면) | 0.831939 | True |
| 7 | 그레이L #15(측면) | 그레이S #15(측면) | 0.809305 | True |
| 8 | 네이비S #21(상단) | 네이비L #18(상단) | 0.797209 | False |
| 9 | 네이비L #17(상단) | 네이비S #18(상단) | 0.790341 | False |
| 10 | 네이비S #21(상단) | 네이비L #17(상단) | 0.770475 | False |

실물 관계별 최고값: 네이비S↔L **0.864211**, 그레이S↔L **0.809305**(같은 사진1쌍만), 그레이S↔네이비L0.725154, 그레이S↔네이비S0.722724, 그레이L↔네이비L0.655999, 그레이L↔네이비S0.589938. 색상 차이는 일부 단서지만 이 결과만으로 색상/사이즈의 인과 효과를 분리할 수 없다. 그레이는 한 뷰씩만 있어 디자인·색상·크기·시점이 균형 잡힌 실험이 아니다.

## Hard Positive — 낮은 같은 실물 cosine Top10

기본 RGB와 별도14/15 부분 관찰에서 같은 실물36쌍을 계산했다. 낮은 cosine을 우선 분석하되 자동으로 검색 실패라고 부르지 않는다. 부분 관찰 쌍은 기본 지표에 섞지 않는다.

| 순위 | 이미지 A | 이미지 B | cosine | 범위 |
|---:|---|---|---:|---|
| 1 | 네이비S #21(상단) | 네이비S #22(정면) | 0.407702 | primary RGB subset |
| 2 | 네이비S #19(정면) | 네이비S #21(상단) | 0.418720 | primary RGB subset |
| 3 | 14·15 블랙 #58(정면+측면) | 14·15 블랙 #56(후면+상단) | 0.487245 | partial-object diagnostic only |
| 4 | 네이비S #22(정면) | 네이비S #18(상단) | 0.488367 | primary RGB subset |
| 5 | 네이비S #16(상단) | 네이비S #22(정면) | 0.495491 | primary RGB subset |
| 6 | 네이비S #21(상단) | 네이비S #20(측면) | 0.499369 | primary RGB subset |
| 7 | 네이비S #19(정면) | 네이비S #16(상단) | 0.524128 | primary RGB subset |
| 8 | 네이비L #19(정면) | 네이비L #17(상단) | 0.525327 | primary RGB subset |
| 9 | 14·15 블랙 #58(정면+측면) | 14·15 블랙 #55(측면+상단) | 0.538919 | partial-object diagnostic only |
| 10 | 14·15 블랙 #56(후면+상단) | 14·15 블랙 #59(정면) | 0.543263 | partial-object diagnostic only |

14/15의 교차 폴더9쌍 cosine은 **0.487245~0.760363**이다. 각 폴더에서 고정 규칙으로1장 등록한 뒤 다른 폴더3장을 Query로 한 양방향 진단에서는 **6/6 정답1위**, 정답-최고오답 margin 약0.0456~0.3107이었다. 비교 distractor는 기본4개05 실물뿐이다. 이들은 부분 잘림이 있는 RGB이며 독립 영상/세션이 검증되지 않았으므로 기본 성능이나 공항 일반화 수치로 사용하지 않는다. 14/15는 전 구간 같은 실물이며 음성/unknown으로 나누지 않았다.

## 등록1장 vs2장 — 고정된2개 ID / 같은 Query5장

이미지2개를 먼저 예약한 네이비S/L만 사용했다. 두 arm의 대상ID·Query5장·전처리는 일치하며 Mean/Max 각각 계산했다. 기본4개-ID/7-Query 결과와는 모집단이 다르므로 0%→60% 같은 개선 해석은 금지한다.

| 매칭 | Gallery1 | Gallery2 | 동일 Query paired 변화 |
|---|---:|---:|---|
| 정규화 Mean | 3/5 = 60% | 2/5 = 40% | 개선0/악화1, -20%p |
| Max cosine | 3/5 = 60% | 2/5 = 40% | 개선0/악화1, -20%p |

두 경우 모두 네이비L은2/2, 네이비S는1/3→0/3이었다. 두 장이 자동으로 개선되지는 않았다. 다만 **작은 실물의 두 등록은 둘 다 정면**이고 큰 실물은 정면+측면이다. 이는 두 개의 상이한 시점 등록 효과를 제대로 분리한 실험이 아니며 효과 없음/악화가 보편적이라는 결론도 아니다. 후속은 다른 시점의 두 등록을 사전 고정한 별도 실험으로 판단한다. 두 개 ID에서 Top-3는 자명해 의미 있는 개선 지표로 사용하지 않는다.

## 미등록·threshold·분할

현재 확정5개 중 기본에 쓸 수 있는 ID4개뿐이고 그레이 Query가 없다. 승인된 독립 Validation/Test known+unknown 분할도 없어 **unknown 평가를 강행하지 않았다**. threshold/FP/FN/Precision/Recall/F1/unknown rejection은 null이다. 과거0.79 사용0회, Test threshold 최적화0회다. FAR/FPR=unknown accepted/all unknown, FNIR=known rejected 또는 wrong ID/all known으로 정의만 기록했다.

이번 self-shot Gallery/Query 실험 계획은 생성했지만 Train/Validation/Test 학습·임계값 검증 분할은 생성하지 않았다. CO3D의 최종 manifest/split도 변경하지 않았다. 실제 미생성 분할에 대해 누출 검증 완료라고 주장하지 않는다. 향후 미확정 실물 확인·독립 세션/조건 확보 후 identity-disjoint Validation에서 threshold를 정하고 별도 Test에 고정해야 한다.

## 실제 테스트·재현·보존

- 신규 self-shot Python **18/18**, 기존 CO3D Python **62/62**, Node **9/9** 통과. identity14/15·네이비/그레이/크기 분리, EXIF좌표, 다중 객체 safe ROI, 수동 미승인 좌표로 AI readiness 우회 금지, CSV 사람 입력/원본 보존, SHA 누출 차단, 결정적 Gallery, paired Query 일치, Mean/Max/순위·음성 라벨, import/복원 오류를 합성 fixture로 검사했다. 합성 지표는 실제 모델 수치와 구분한다.
- 실제 원본75장·RGB ROI84개를 원본부터 재계산했다. letterbox224·Crop PNG bytes/SHA·EXIF 대응,18개768차원 unit embedding, 실제 ranking 재계산, Gallery/Query source SHA교집합0, paired4arm의 Query5개 일치,45개 음성 쌍 재계산을 확인했다.
- 동일 MPS 두 실행의18개 embedding 최대 절대차 **0**, ranking CSV6개 bytes 동일. 선택 이미지/Crop SHA/역할도 동일했다. 이는 같은 하드웨어/라이브러리 실행 결과이며 다른 장치의 bitwise 동등성을 보장하지 않는다.
- 동일 prepare 재실행의 **190개 파생/준비 파일 SHA 변경0**. 기존 Phase1/CO3D/베이스라인·검수/실험 등 **4,447개 보호 파일 SHA 변경0**. projects.md의 기존 byte prefix 보존도 검사한다.
-75개 실제 원본을 별도 임시 루트로 복원하고 SHA/디코딩을 확인했으며 두 번째 import는75개 재사용이었다. 원본·MOV를 수정하지 않았다. 실제 외부 백업/클라우드 영속성 검증은 아니다.
- 정적 원본/검수 링크266개 누락0. 실제 브라우저 클릭/편집·모바일/CPU 추론은 이번 미실행이다. AI 개요/05 확대 검토와 실제 사람 native 품질 승인은 다르다.

## 남은 검수와 파인튜닝 판단

동결 모델이 **이 RGB/Gallery 구성**에서 비슷한 실물을 혼동하는 실제 사례는 확인했다. 그러나 회전/시점, 등록사진 조합, 상대 크기를 없애는 resize, 같은 제품군/소수 실물, 배경·촬영 세션, 그레이 Query 부족이 함께 얽혀 있다. 임베딩 유사도가 높다는 사실만으로 파인튜닝이 필수이거나 이를 해결한다고 결론 내리지 않는다. 미세한 손상/태그 등 식별 정보가 사진에 없으면 학습만으로 복원할 수도 없다.

다음 우선순위는 (1) 미확인17개의 실제 관계를 확인 가능한 범위만 명시, (2) 확인된05의 불확실 ROI9개 검수/보류 결정, (3) 회전 정렬/다중 시점 등록을 **새 실험으로 사전 고정**해 전처리·등록 구성을 분리, (4) 충분한 정답 실물과 독립 Validation/Test/unknown 확보 후에만 파인튜닝 필요성을 재판단하는 것이다. 현재 Test에서 채굴한 hard 사례를 학습/선택에 사용하면 같은 Test를 독립 성능으로 재사용하지 않는다. 현재 파인튜닝 효과·독립 세션·실제 공항 성능은 미검증이다.

## 검수 자료의 정확한 로컬 경로

저장소 루트: `/Users/junu/Documents/ChatGPT/MyCarrier/`.

- 원본/ROI/입력 검수: `datasets/selfshot-reid/derived/990531f1b53b3054add4/index.html`
- 오류 분석·Top10 Contact Sheets: `datasets/selfshot-reid/error-analysis/index.html`
- 확인된05의 불확실 ROI9개: `selfshot-reid/reports/priority-review.csv`
- 실물22개 상태: `selfshot-reid/reports/identity-review.csv`
- RGB/ROI84행 편집: `selfshot-reid/reports/rgb-review.csv`
- 전체 출처·SHA: `selfshot-reid/reports/source-inventory.csv`
- 실제 환경/수치/검증: `environment.json`, `evaluation-results.json`, `real-validation.json`, `restore-validation.json`.

Git에는 코드·소형 CSV/JSON/보고서만 포함한다. 제외 원본/Crop/모델/초기 실행 기록은 로컬 데이터 루트에 보존했다. 로컬 약1.3GiB 데이터와693MiB 환경이 있으며 여유는 약6.9GiB였다. 외부 백업은 미검증이다. Drive 원본75장과 기록한 SHA로 import-local 복원 후 같은 ROI/프로토콜을 재생성할 수 있다. 기존 실험과 source baseline은 그대로다.

공식 모델/CLS 출처: [facebook/dinov2-base 모델 카드](https://huggingface.co/facebook/dinov2-base), [Transformers DINOv2 문서](https://huggingface.co/docs/transformers/en/model_doc/dinov2). 실행 명령과 복원 방법은 상위 README.md 참조.
