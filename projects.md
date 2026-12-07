# DINOv2 캐리어 재식별 프로젝트 정의

> 기준일: 2026-09-29  
> 상태: 기준 모델 예비 실험 완료, CO3Dv2 suitcase 보조 평가 준비 전

## 최종 목표

사용자가 등록한 캐리어 사진과 이후 영상에 등장하는 캐리어를 연결하는 재식별(Re-ID) 시스템을 연구한다. 우선 파인튜닝하지 않은 `facebook/dinov2-base`의 성능을 객관적으로 측정해, 실제 목표에 충분한지 또는 도메인 파인튜닝이 필요한지 판단한다. 궁극적으로는 캐리어 수취대 영상의 가림·움직임·조명 변화 속에서도 등록한 캐리어를 검색하는 것을 목표로 한다.

데이터셋 평가와 실제 사용 환경 평가는 구분한다. 공개 데이터셋은 여러 캐리어 개체의 일반적인 개체 구별 능력을 보는 보조 평가이고, 실제 수취대 환경에서의 성능은 별도의 현장 데이터로 확인해야 한다.

## 현재 확정된 결정

- 파인튜닝부터 시작하지 않고, 동결된 사전학습 DINOv2의 기준 성능부터 측정한다.
- 기준 성능이 사전에 정한 목표에 미달하는 경우에만 파인튜닝을 진행하고, 전후 비교에는 같은 데이터 분할과 평가 프로토콜을 적용한다.
- CO3Dv2의 `suitcase` 범주를 보조 벤치마크로 사용한다. 저장 공간 여유가 있는 Mac Studio에서 이어간다.
- CO3D 실험에서는 시퀀스를 캐리어 개체 ID로 취급하고, 동일 개체의 등록·검색 이미지는 서로 다른 시점에서 선택한다. 인접 프레임 중복을 줄이고 가능하면 전경 마스크를 활용한다.
- threshold는 validation 데이터에서 정하고, 별도 test 데이터에서 최종 성능을 보고한다.
- 현재 보유한 360도 회전 영상은 시점 변화에 대한 예비 자료로 사용한다. 수취대 벨트 영상과 동일한 조건의 데이터로 간주하지 않는다.
- MVB 데이터셋 제공 문의 메일을 보냈으며 회신을 기다린다.

## 사용 기술

- **특징 추출 모델:** Hugging Face의 `facebook/dinov2-base` 사전학습 가중치
- **실행 장치:** Apple Silicon에서 가능하면 PyTorch MPS, 사용할 수 없으면 CPU
- **이미지 표현:** 이미지별 DINOv2 임베딩을 만들고, 캐리어별 등록 이미지 임베딩의 평균을 기준 벡터로 사용
- **비교 방식:** cosine similarity로 각 query crop을 모든 등록 캐리어와 비교
- **평가:** Top-1 검색 정확도, threshold별 precision·recall·F1·accuracy, 오탐·미탐 및 similarity 히스토그램
- **데이터 준비:** 영상 프레임 추출 기본값 초당 3장, 현재 실험용 캐리어 crop은 수동 생성
- **결과물:** similarity/ranking/threshold CSV와 히스토그램
- **보조 데이터:** CO3Dv2 suitcase. ABO는 가능성을 검토했으나 아직 평가 데이터로 채택하지 않음.

## 사용하지 않기로 한 기술/주장

- 초기 베이스라인 단계에는 YOLO 객체 탐지와 FAISS 검색을 포함하지 않는다. 수동 crop으로 임베딩 매칭 자체를 먼저 분리해 평가한다.
- 현재 결과만으로 “수취대에서 정확도가 높다”, “실사용에서 잘 작동한다”, “파인튜닝이 필요 없다”고 주장하지 않는다.
- CO3D는 모델이 아니라 데이터셋이다. CO3D 결과를 사용자의 실제 캐리어 또는 수취대 환경 성능으로 해석하지 않는다.
- 기존 회전 영상 실험의 Top-1 100%는 작고 조건이 공유된 예비 평가 결과다. 일반화 정확도나 현장 성능으로 인용하지 않는다.
- 같은 데이터에서 threshold를 최적화한 결과를 독립 test 성능처럼 제시하지 않는다.

## 현재 실험 단계

1. 직접 촬영한 360도 회전 영상으로 파이프라인이 동작하는지 예비 평가를 마쳤다.
2. 다음 단계는 Mac Studio의 가용 저장 공간을 확인하고, CO3Dv2 suitcase 다운로드 범위를 정하는 것이다.
3. CO3D 시퀀스별로 시점이 다른 등록·검색 이미지를 구성하고, 개체 단위 validation/test 분리와 마스크 기반 crop을 준비한다.
4. 동결 DINOv2를 실행해 개체 검색과 threshold 성능을 측정한다.
5. 결과를 보고 실제 목표를 충족하는지 판단한 뒤, 필요할 때만 파인튜닝 비교 실험으로 넘어간다.

## 최근 실험 결과

**직접 촬영 회전 영상 예비 실험 (2026-09-28)**

- 영상 10개, 등록 캐리어 10개, query 40장
- 영상 앞부분에서 등록 이미지 3장, 뒷부분에서 테스트 이미지 4장을 사용
- Top-1: 40/40 = **100.0%**
- F1이 가장 높았던 threshold: **0.79**
- 해당 threshold에서 precision **0.8421**, recall **0.8000**, F1 **0.8205**, pairwise accuracy **0.9650**
- 혼동행렬: TP 32, FP 6, FN 8, TN 354
- 동일 캐리어 similarity 중앙값 0.8563, 다른 캐리어 중앙값 0.5523. 두 분포는 일부 겹쳤다.

**해석 한계:** 등록과 query가 대부분 같은 영상의 앞·뒤 구간이라 배경·조명·촬영 조건이 공유되고 프레임도 유사할 수 있다. 자동 crop에 손이나 배경이 포함된 사례도 있다. threshold 0.79도 같은 평가 데이터에서 최적화했다. 따라서 이는 파이프라인 예비 수치이며, 독립 촬영 데이터나 수취대 환경의 일반화 성능을 나타내지 않는다.

결과 원본: `dinov2-carrier-baseline/outputs/video_baseline/EXPERIMENT_REPORT.md` 및 같은 폴더의 CSV/히스토그램

## 해결되지 않은 문제

- CO3Dv2 suitcase 전체 평가에 필요한 다운로드·압축 해제 공간과 사용할 split 범위
- CO3D 시퀀스에서 실제 개체 다양성과 이미지 품질을 어떻게 확보할지
- validation/test 개체 수와 등록·query 이미지 선택 규칙을 어떻게 고정할지
- 허용 가능한 오탐·미탐 수준과 프로젝트 성공 기준이 아직 합의되지 않음
- 회전 영상과 수취대 영상 사이의 도메인 차이를 평가할 현장 데이터가 없음
- MVB 제공 문의 회신 여부
- ABO에서 캐리어 상품과 360도 뷰가 충분한지 미확인
- 교수/멘토의 구체 피드백은 현재 기록된 내용이 없음

## 다음 해야 할 일

- [ ] Mac Studio의 여유 공간과 CO3Dv2 suitcase 다운로드·압축 해제 용량 확인
- [ ] CO3D suitcase 데이터 범위와 시퀀스 목록 확정
- [ ] 개체 ID 단위 train/validation/test 프로토콜과 이미지 선정 규칙 확정
- [ ] 중복 프레임 제거, 마스크 적용, 등록·query 이미지 준비
- [ ] 동결 DINOv2 CO3D 평가 실행 및 Top-1·threshold별 지표 산출
- [ ] validation에서 threshold를 정하고 test에서 최종 수치 보고
- [ ] 프로젝트 목표에 맞는 오탐·미탐 허용 기준을 지도교수/멘토와 합의
- [ ] 별도 촬영 세션 또는 수취대 영상으로 실제 조건 검증
- [ ] 기준 모델이 목표에 미달할 때 파인튜닝 데이터와 비교 설계
- [ ] MVB 문의 회신 확인 및 필요한 경우 접근 가능성 재평가

## 교수/멘토 피드백

현재 확인 가능한 교수/멘토 피드백은 기록되어 있지 않다. 피드백을 받으면 날짜, 제공자, 요지, 반영 여부를 추가한다.

## 변경 이력

| 날짜 | 변경 내용 |
| --- | --- |
| 2026-09-28 | 사전학습 DINOv2의 기준 성능을 먼저 평가하고, 결과에 따라 파인튜닝 여부를 결정하기로 함. |
| 2026-09-28 | 직접 촬영한 360도 회전 영상 예비 결과를 기록하고, 같은 영상 구간 공유로 인한 평가 한계를 명시함. |
| 2026-09-28 | CO3Dv2 suitcase를 보조 평가 데이터로 검토하고, 저장 공간이 넉넉한 Mac Studio에서 진행하기로 함. |
| 2026-09-29 | 프로젝트 정의와 현재 상태를 `projects.md`로 정리함. |

## 2026-10-02 MVB 다운로드 링크 상태 확인

- 논문 저자가 전달한 Google Drive 링크의 파일 ID `1qVX6xpDSNTLsGri7WBfE2ftM4MjVNG-g`를 확인한 결과, 현재 연결된 Google Drive API에서 `404 File not found`가 반환됨.
- 이는 파일 삭제, 링크 공유 해제, 또는 특정 계정으로만 접근이 제한된 경우가 유력함. 단순히 `open?id=` 형식이 오래되어 생긴 문제로 보이지 않음.
- Baidu Netdisk 링크는 저자가 보낸 문자열의 `https\\://`가 아니라 실제 브라우저에서는 `https://pan.baidu.com/s/1CxQJxMgFsgphCJW2MOC0rg`로 입력해야 하며, 추출 코드는 `[비공개 코드 제외]`임.
- MVB 공식 논문은 원래 `volumenet.cn`을 공개 다운로드 경로로 안내했고, 2019 PRCV 솔루션 GitHub도 해당 사이트에서 MVB를 받도록 안내하고 있으나, 현재 원 공식 배포 경로는 정상 접근이 확인되지 않음.
- 저자에게 Google Drive의 '링크가 있는 모든 사용자' 권한 재설정 또는 새 Drive/OneDrive/Dropbox 링크 재공유를 요청하는 것이 가장 확실한 해결책임.


## 2026-10-14 Phase 1 — CO3Dv2 Suitcase 정밀 조사

**상태: 조사·메타데이터 집계 및 선택 추출 검증 완료. 모델 평가·학습·파인튜닝 및 평가 데이터셋 구축은 미실행.**

### 수행한 작업과 실제 확인 결과

- 공식 `main/co3d/links.json`이 지정한 `co3dv2_231130` 배포본을 조사했다. CO3D v1과 분리했다.
- `suitcase_000.zip`(26,545,940 bytes)의 프레임·시퀀스 메타데이터를 실제 확보·집계했다.
- 전체 이미지 경로 136,667개, 시퀀스 742개. 시퀀스당 평균 184.1873장, 최소 3장, 최대 204장, 중앙값 202장.
- 대용량 ZIP은 전체 다운로드 없이 HTTP Range로 중앙 디렉터리만 확보했다. 실제 JPEG 엔트리 136,667개와 메타데이터의 고유 이미지 경로가 정확히 일치했고 경로 차이는 0개였다.
- `meta.frame_type=test_unseen`의 152개 JPEG를 소규모로 확인했고 모두 검은색 자리표시자였다. 이를 제외한 프레임 기록은 136,515개이며, 전체 품질 검수 완료 수량은 아니다.
- 비공개 프레임 제외 후 2장 이상인 시퀀스 741개, 20장 이상 692개, 100장 이상 680개를 집계했다. 실제 물리적 개체 수·중복 여부·품질 합격 수는 미확인이다.
- 전체 Suitcase 압축 파일 크기 119,852,595,811 bytes(119.853 GB), ZIP 내부 파일의 압축 해제 논리적 크기 합계 120,735,276,609 bytes(120.735 GB)를 확인했다. 전체 압축 해제 및 실제 디스크 할당 공간 측정은 하지 않았다.
- 전체용 ZIP 7개 및 singlesequence ZIP 2개에서 HEAD 200을 확인했다. 이미지 ZIP 목록의 Range GET 206 및 선택 멤버 추출에 성공했다.
- 일반 샘플은 12개 시퀀스·이미지 36장·마스크 12장을 확보하고 시점·배경·흐림·가림·마스크 결과를 검토했다. Hard Negative가 충분하다는 검증은 하지 않았다.
- singlesequence Suitcase는 3개 시퀀스·606개 프레임 기록, 비공개 100개 제외 후 506개 기록이며 압축 용량은 639,806,441 bytes였다.
- 실제 v2 ZIP의 `suitcase/LICENSE`에서 CC BY-NC 4.0을 확인했다. ABO 현행 라이선스는 CC BY 4.0이지만 캐리어 subset 규모는 조사하지 않았다.

### 기술적 결정 변경·보완

- 기존의 “시퀀스를 캐리어 개체 ID로 취급” 결정은 **시퀀스를 임시 ID로 사용하되 전역 실물 ID로 보장하지 않는 것**으로 보완한다. 서로 다른 실물 742개라고 보고하지 않는다.
- CO3Dv2는 시점 변화·개체 구별의 보조 평가로 조건부 권장한다. 동일 시퀀스 촬영 세션 공유가 남으므로 독립 촬영·공항 일반화의 단독 근거로 사용하지 않는다.
- 119.85 GB 전체 다운로드는 우선하지 않는다. 현재 확보한 메타데이터를 사용해 대표 이미지를 검수한 후 필요한 RGB·mask만 Range로 선별 확보한다.
- 공식 new-view synthesis의 split을 재식별용 분할로 자동 채택하지 않는다. `test_unseen`은 제외하고 물리적 동일성 의심 그룹·인접 프레임·배경 누출을 검토한다.
- singlesequence 3개 시퀀스는 기능 점검용으로만 고려하고 주요 성능 평가에는 사용하지 않는다.
- 파인튜닝 필요성은 이번 조사로 확정하지 않는다. 데이터 품질·crop·ID 오류를 분리하고 독립 평가 결과를 본 후 결정한다.

### 남은 문제

- 시퀀스 간 동일 실물 중복, rolling suitcase 적합성, Hard Negative 규모 및 전체 마스크/이미지 품질 미검수.
- 실제 배포 메타데이터에는 현재 공식 dataclass 선언에 없는 `camera_name` 필드가 있어 로더 호환성 확인 필요.
- 공식 기본 체크섬 파일 위치와 공개 해시 대조는 미확인. 전체 다운로드·무결성 검사 완료로 기록하지 않는다.
- Mac Studio 여유 공간, 자체 촬영 약 20장의 개체·세션 매핑, 공항 조건 독립 세션 자료는 확인하지 않았다.
- CO3Dv2로 학습한 가중치 배포·상업 이용 조건은 라이선스의 명시적 ML 조항이 없어 별도 확인이 필요하다.

### 다음 권장 작업 — 예정

1. 메타데이터를 기반으로 최소 프레임·해상도·시점 및 전송 예산을 정한다.
2. 대표 이미지 검수로 중복 의심 그룹과 평가 가능한 캐리어 후보를 선별한다.
3. 선택한 RGB·mask만 확보하고 개체 그룹 단위 validation/test 및 등록·Query 선정 규칙을 고정한다.
4. 동일 실물의 별도 촬영 세션, 유사 모델의 다른 실물 및 미등록 캐리어 데이터를 추가한다.
5. 별도 후속 단계에서 동결 DINOv2 기준 평가를 수행한다. 이번 조사 종료 후 자동 실행하지 않는다.

보고서: `CO3Dv2_Suitcase_Report.md`  
증빙: `CO3Dv2_Suitcase_Evidence.zip` — 원본 메타데이터, 시퀀스별 CSV, 직접 집계 JSON, ZIP 목록, 샘플 및 재현 스크립트.  
주요 공식 출처: https://github.com/facebookresearch/co3d/blob/main/co3d/links.json


## 2026-10-29 — 실사 Gallery vs 실사+AI Gallery 비교 실험 준비

**상태: 실험 방향 확정·비교 도구 구현 및 단위 검증 완료. 실제 DINOv2 모델 평가 미실행.**

- 이전에 논의한 AI Gallery → 실사 Query 역방향 실험은 취소했다.
- 변경된 비교: A=실사 Gallery, B=동일 실사+AI Gallery, C(선택)=실사+같은 장수의 추가 실사 사진. A/B/C의 Query와 모델·전처리·캐리어 ID를 동일하게 유지한다.
- 기존 `dinov2-carrier-baseline/main.py`의 CLS 임베딩·ID별 평균 prototype·cosine 방식에 맞춘 독립 비교 스크립트 및 단위 테스트/프로토콜을 별도 산출물로 준비했다. **현재 해당 스크립트는 Git 저장소에 업로드되지 않았으며 사용자에게 다운로드 산출물로 제공한다.**
- 평가 코드 검증: `pytest` **5개 통과**, `py_compile` 통과. **모델 추론 및 실제 실험 통과를 뜻하지 않는다.**
- Google Drive `캐리어사진`에 캐리어별 폴더 27개와 일부 실사 뷰를 확인했다. 그러나 이전 생성 AI 이미지 45장의 현 위치·원본 매핑 및 독립 촬영 Query는 미확인이다.
- 본 실행 환경에서 `transformers` 미설치 및 AI 이미지 데이터 미확보로 DINOv2 A/B/C 실험은 **보류**했으며 실제 Top-1·향상 폭 수치는 없다.
- **다음:** iCloud/로컬의 AI 파일·생성 원본 관계 및 Query 독립성 확인 → 동일 실사 Query 기반 A/B 실행 → C 가능 시 장수 통제 → 결과 검수 및 projects.md/Git 결과 반영.

## 2026-11-02 — 실사 데이터 Head-only 파인튜닝 사전 조사·계획

**상태: 현재 코드·Drive 폴더/파일 집계 및 실행 계획 작성 완료. 계획 검토용이며 코드 구현·전체 데이터 검수·신규 모델 평가·학습·자동 테스트·Mac/MPS 검증은 미실행.**

- 현재 저장소의 `main.py`, 영상 준비 코드, README, requirements, `.gitignore`와 기존 프로젝트 기록을 확인했다. 정규화 CLS → ID별 평균 prototype → cosine 검색은 재사용할 수 있지만, session 중첩 로딩·HEIC·CUDA 선택·ID/그룹 분할·mAP·Validation 전용 threshold 보정·Head 학습은 추가 설계/구현이 필요하다.
- Google Drive `캐리어사진`을 루트 및 **174개 ID 폴더, 175개 세션 폴더 전체의 직접 목록**으로 확인했다. C01~C175 중 C138만 없으며 C21·C24는 존재한다. 검색 결과의 누락은 직접 목록으로 교정했고 172개라는 초기 검색 수량을 채택하지 않았다.
- 이미지 파일 엔트리는 **850개**: JPG 75, PNG 89, WebP 654, HEIC 32. ID당 2~10개, 중앙값 5개다. 2개뿐인 ID는 9개이며 목록상 빈/단일 사진 ID는 없다. 정상 디코딩·중복 제거 후 유효 사진 수나 고유 실물 수는 아직 확정하지 않았다.
- 모든 ID에 session01이 있고 C15에만 session02가 추가되어 있다. 루트 MOV 4개는 이번 이미지 수량/학습 범위에서 제외했다. C21에는 동일 이름·다른 file ID의 HEIC 두 개가 있어 로컬 복원 시 덮어쓰기 방지가 필요하다.
- 저장소 밖으로 표본 7장을 내려받아 육안·Pillow verify/전체 decode를 확인했다. 해당 7장은 디코딩에 성공했다. C05·C06의 정면 표본에는 서로 다른 크기의 캐리어 두 대가 함께 있어 주 입력 제외가 필요하다. C05/C06 실물별 라벨, C15 두 세션의 실물 동일성, 상품 이미지/스크린샷의 출처·실물 라벨은 검토 필요다. 원본은 수정하지 않았다.
- 이번 비교는 `facebook/dinov2-base` Backbone 완전 동결 + Projection Head만 metric learning하는 방향이다. AI 생성 이미지와 이미지 증강을 사용하지 않으며, 이전 AI Gallery/CO3Dv2 실험 기록은 이력으로 보존한다.
- 실행 계획에는 승인 실물/제품·중복 그룹별 60/20/20 분할, 등록/Query/미등록 역할 고정, frozen CLS 캐시, 두 Head × 두 loss × 세 seed 비교, Validation 선택/threshold와 Test 분리, 동일 평가 조건 및 자동 검증 기준을 제안했다. 실제 분할 ID 목록은 전체 검수 후 확정한다.
- 현재 환경은 Linux x86_64/Python 3.12.14이며 torch/transformers/pytest/pillow-heif가 미설치다. 전체 원본의 로컬 경로는 미확인이다. 데이터 경로를 가정하지 않고 복원·환경변수 설정 방법을 계획에 명시했다. 신규 Baseline/Head 성능 수치는 없다.

산출물:

- [Head-only 실행 계획 및 변경 파일·예정 명령·검증 게이트](docs/head_only_finetuning_plan.md)
- [실제 데이터 집계·표본 검수·제외/보류 구분 보고서](docs/head_only_dataset_audit_2026-11-02.md)
- [174개 ID별 파일/포맷/세션 수량 CSV](docs/head_only_id_counts_2026-11-02.csv)

**다음:** 계획 검토 → 실제 원본 경로/모델 확보 → 전체 무결성·라벨 검수 도구와 Git 제외 규칙 구현 → 승인 manifest/누출 없는 분할 → Baseline → Head 학습 → 고정 Test 비교. 각 중요 단계 후 기존 기록을 보존한 날짜별 항목으로 실제 실행·산출물·미실행 사유를 추가한다. 이번 단계에서 후속 학습을 자동 실행하지 않는다.

## 2026-11-02 — Phase 1 Audit 구현 및 실제 전체 파일 검사

**상태: Audit 시스템 구현·전체 850개 파일의 무결성 검사·Contact Sheet 생성·자동 테스트 완료. 실물 라벨/출처 검수 대기이며 분할·학습 진입 불가.**

- 작업 전 기존 코드·Head-only 계획·데이터 조사 보고서·프로젝트 기록을 재확인했다. Drive 루트/174개 ID/175개 세션을 다시 직접 조회해 기존 850개 파일 목록과 일치함을 확인했다.
- 원본을 수정하지 않고 `/workspace/datasets/carrier-source`에 전체 파일을 복원했다. C21 동명 HEIC 두 개는 file ID 별칭으로 모두 보존했고, 원래 이름·ID·경로·bytes는 `/workspace/datasets/carrier-source-manifest.json`에 기록했다. 850개 모두 예상 크기와 일치하고 로컬 파일 모드는 0444다.
- `audit_dataset.py`, `audit_core.py`, `audit_contacts.py`를 추가했다. JPG/PNG/WebP/HEIC, ID/sessionXX 구조, verify 후 모든 프레임 load, EXIF/RGB 처리, SHA/pixel SHA/표준 pHash, 해시 기반 수동 판정, 검수 CSV·보고서·ID별 시트를 구현했다. 판매 게시물·제품 모델·검증된 물리적 실물 필드를 구분하며 미검수 이미지는 자동 승인하지 않는다.
- 실제 실행: **174 ID, 850/850개 파일 전체 디코딩 성공(872프레임)**. HEIC 32개도 정상이다. 손상/decoder 차단/누락은 0개이며 원본 SHA와 폴더 상태는 실행 전후 일치했다. JPG 75개 중 22개가 2프레임 MPO로 감지되어 검토 사유를 추가했다.
- **approved 0 / excluded 2 / review_required 848**. 두 제외 사진은 C05·C06의 다중 캐리어 정면 사진으로, 이전 육안 관찰과 이번 SHA가 일치해 적용했다. 검토가 남은 ID는 전체 174개다. C05/C06 크기별 실물, C15 세션 동일성, C21 원래 파일명 충돌, MPO 주프레임 정책, 모든 이미지의 실물/출처 근거는 미해결이다.
- 바이트/정규화 픽셀 완전 중복은 0쌍, pHash 거리 ≤6 유사 후보는 **12쌍(23개 이미지)**이다. 다른 ID 후보는 C98–C103 1쌍(거리4)이다. 후보라는 이유로 라벨 병합·자동 제외하지 않았다.
- Contact Sheet **174개 / 850셀 / 렌더 실패 0개**와 정적 HTML을 생성했다. C05/C15/C21의 실제 시트와 전체 셀↔inventory 대응을 확인했다.
- 자동 테스트 **41 passed, 0 skipped**. 실제 포맷 fixture(HEIC 포함), 손상/결측/구조/원본 보존, 해시/판정 근거, 제품·실물 분리, 출력/Contact Sheet 누락·오류 및 readiness를 검증했다. AnyIO pytest 플러그인 deprecation 경고 1개가 있었다. Baseline main/영상 코드/기존 requirements는 HEAD와 동일함을 확인했고 Git 제외 규칙도 검사했다.
- 실제 환경: Linux x86_64/Python 3.12.14, Pillow12.3.0, NumPy2.3.5, pillow-heif1.8.1, ImageHash4.3.2, pytest9.2.0. macOS Apple Silicon 실행과 전체 사진의 사람 검수는 미완료다. DINOv2 추론·Head 학습·최종 Test는 실행하지 않았다.

실행 명령·입력/구현 hash·환경·결과: [Phase 1 결과 보고서](docs/phase1_dataset_audit_results_2026-11-02.md) / [설치·실행·검수 CSV 안내](docs/phase1_dataset_audit_usage.md)

전체 산출물은 `/workspace/carrier-runs/phase1-audit-2026-11-02/`에 있으며 원본/시각화/전체 경로 manifest·대형 artifact는 Git에 포함하지 않는다. `summary.json`은 `integrity_passed=true`, `source_unchanged=true`, **`next_stage_ready=false`**다.

**다음:** Contact Sheet·출처를 근거로 물리적 실물 ID/판매 게시물/제품 모델과 제외·보류를 검수하고 MPO·중복 후보를 판정한다. SHA에 연결된 CSV를 새 출력 경로에 재적용한 뒤, 다음 Phase에서 누출 그룹·실물당 고유 사진 수와 분할 가능성을 검증한다. 정상 디코딩만으로 분할/학습을 시작하지 않는다.

## 2026-11-02 — Phase 2 관계 검수·Proxy 프로토콜 구현

**상태: 검수 도구·manifest/분할·관계 배열·계약·테스트 구현 및 실제 미판정 자료 실행 완료. 사람 검수 대기이며 모델 추론·학습·최종 Test는 미실행.**

- 작업 전 현재 코드·프로젝트 기록·Head-only 계획·Phase 1 결과를 재확인했다. 기존 Audit/Baseline/41개 테스트를 수정하지 않고 `review_dataset.py`, `split_dataset.py`와 Phase 2 테스트 4개 파일을 추가했다. 별도 웹앱·의존성은 추가하지 않았다.
- `prepare`로 실제 ID 검수 174행, 이미지 850행, pHash 후보 12쌍, MPO 22개, 실물 예약 자리 표시자 3개와 평가 선택 양식을 생성했다. 기존 PNG를 재사용하는 HTML과 22개 주/보조 프레임 비교 PNG를 만들었으며 검수자·근거·실물 매핑을 채우지 않았다.
- 제품·실물/Proxy·누출 그룹을 분리했다. 같은 제품의 확인된 다른 실물은 Hard Negative이며, 직접 불확실 쌍만 제외하고 확인된 동일 실물 alias에만 전파한다. 제품/누출 그룹 전체로 Negative mask를 만들지 않는다. 모호한 평가 후보·known/unknown 경쟁, 반복 뷰 Gallery/Query 교차, 상충하는 관계는 차단한다.
- URL 없는 `folder_reviewed`는 명시적 검수 근거를 가진 저신뢰 Proxy이며 실물/실사 검증으로 자동 승격되지 않는다. 원본 SHA·ID 소속 목록 hash에 판정을 연결하고 이미지 제외를 우선한다. 실제 3개 캐리어의 기존 그룹 예약은 분할 전에 요구하되 예약 후 새 촬영 대기는 Proxy readiness를 막지 않는다.
- 실제 미입력 `compile` 결과: **검증 실물 0 / Proxy 채택 0 / 기존 제외 2 / 보류 848**. 전체 라벨 신뢰도는 미확정이며 Train/Validation/Test 채택은 모두 0이다. 채택 집합의 Negative/Hard Negative/불확실 쌍 수는 0(미판정 원본이 모두 다르다는 의미가 아님), 후보 12쌍과 대표 프레임 22개는 미검수다. 원본 ID 소속 누출 묶음은 174개, 크기 2~10개이며 실제 실물/제품 그룹 확인 결과가 아니다.
- `proxy_ready=false`, `physical_reid_ready=false`, `physical_aux_ready=false`, 예약 매핑 미완료다. 채택/유효 학습 쌍 부재, 3개 예약 미입력, 평가 최소 수량 미충족, 독립 촬영 manifest 부재를 구분해 기록했다. 기존 Phase 1 `next_stage_ready=false`는 그대로다.
- 학습 ID 순서·관계 배열·manifest/protocol/hash와 SupCon 분모 제외·Triplet mining 전 차단·무효 anchor/batch 처리를 계약으로 저장했다. 정적 배열 검사만 실행했으며 loss/gradient나 실제 batch 검증 완료로 기록하지 않았다.
- 최종 자동 테스트 **86 passed, 0 skipped**(기존 41 + 신규 45). AnyIO deprecation 경고 1개가 있었다. 원본 850개·Phase 1 산출물 191개·기존 코드/테스트의 SHA 불변을 작업 전 snapshot과 대조했다. 실제 미판정 컴파일과 빈 학습 계약의 해시/형식 검증도 통과했지만 학습 가능한 상태가 아니다.

산출물: [Phase 2 실제 결과](docs/phase2_review_results_2026-11-02.md) / [입력·실행 방법](docs/phase2_review_usage.md) / [후속 학습 계약](docs/phase2_training_contract.md)

실제 검수 입력은 `/workspace/carrier-runs/phase2-review-inputs-2026-11-02/`, 최신 최종 결과는 `/workspace/carrier-runs/phase2-review-results-2026-11-02-v2/`다. 전체 자료는 Git 밖에 있다. 외부 장기 저장소 복사본은 확인하지 않아 외부 백업 완료로 기록하지 않는다.

**다음:** 사람이 3개 실물 예약과 C05/C06/C15/C21, 후보 쌍·MPO, 나머지 ID를 검수한다. 새 출력 버전에 판정을 적용해 각 readiness·누출·평가 후보·계약을 확인한 뒤 Proxy Baseline 준비로 넘어간다. DINOv2 추론·Head 학습·최종 Test·실제 loss/gradient·Mac 실행·신규 촬영은 이번에 수행하지 않았다.

## 2026-11-02 — Phase 2 Holdout 5개 예약·전체 시각 검수 초안 적용

**상태: 5개 예약·174개 시트의 검수 초안·사용자 확인 판정 반영·94개 테스트 완료. 출처 확인 불가로 새 채택 0장이며 Baseline 진입 불가. 이전 기록은 보존한다.**

- 작업 전 현재 코드·프로젝트 기록·Phase 2 결과를 재확인했다. 기존 `review_dataset.py`/`split_dataset.py`의 예약 정책만 3개에서 5개로 확장했다. `source_state=existing|awaiting_photos`와 예약 registry를 추가하고 구형 CSV는 수정 없이 읽는다. 별도 웹앱이나 새 학습 의존성은 추가하지 않았다.
- 사용자 요청에 따라 aux01=C09(7장), aux02=C10(3장), aux03~aux05=사진 없는 별도 실물 ID로 예약했다. **5개 예약 완료**, 기존 10장은 Proxy 모든 분할에서 제외된다. 미촬영 3개는 원본 폴더/가상 표본을 만들지 않고 예약 ID만 등록했다. 추가 촬영 대기는 Proxy 선행조건이 아니다.
- 기존 Contact Sheet **174개·850셀을 실제 육안 검토**했다. 우선 4개 ID·24셀 및 나머지 **17개씩 10묶음(170 ID·826셀)**의 초안을 작성했다. 시각적 출처/제품 제안은 실제 라벨 승인과 구분했고 C05/C06/C15/C21 및 pHash 12쌍·MPO 22개를 우선 검토했다.
- 사용자 답변 “다중 대상 9장 제외, 단독 3장 후보 유지”에 따라 C05 셀1~5와 C06 전체4장을 제외했다. 기존 제외2장을 포함한 **총 제외9장**이다. C05 단독3장은 보류 후보로 유지했다. C15의 두 세션은 사용자 확인으로 `confirmed_same`을 기록했으나 출처/독립 세션/검증 실물 승인은 하지 않았다.
- C170/C171에 대한 사용자 답변 “같은제조사의 같은모델인데 실사용자가 달라.”를 근거로 같은 모델·서로 다른 실물 관계를 기록했다. 후속 채택 시 Hard Negative를 유지하며 제품 그룹을 Negative mask로 바꾸지 않는다. 시각적으로 스티커가 비슷하다는 이유로 동일 실물로 병합하지 않았다.
- 판매·상품 사진 출처 확인 질문에 사용자가 **“확인 불가: 이번에는 검수 초안만 작성”**이라고 답했다. 이에 따라 실제 **verified_physical 0 / Proxy 채택 0 / 제외 9 / 검토 필요 841**로 컴파일했다. 검토 필요173개 ID 중 Holdout 10장을 빼면 Proxy 검토 후보는171개 ID·831장이다. 전체 라벨 신뢰도는 미확정850이며 `folder_reviewed` 자동 채택은 없다.
- 초안 상태 제안은 Proxy 후보121 ID / 추가 검토46 / 제외 제안5 / 예약2다. 제외 제안5 중 C06만 실제 반영됐고 C20/C57/C68/C130은 미적용이다. pHash 초안은 다른 시점8·반복 후보3·비중복1이나 **12쌍 모두 실제 판정은 보류**다. MPO22개/44개 프레임 썸네일도 실제 검토했지만 대표 프레임 승인은0이다. 보조 프레임을 새 사진으로 세지 않았다.
- 관계 입력은 사용자 확인 동일 실물1행·상이 실물1행/같은 제품1행이다. 누출 그룹173개·크기2~10장, 채택/분할 ID·유효 Negative·Hard Negative·잠재 anchor는0이다. C170/C171은 미채택이므로 관계는 보존하되 학습 배열에는 아직 들어가지 않는다. Train/Validation/Test 및 분할별 채택 출처·신뢰도도 모두 빈 상태다.
- `reservation_complete=true`; **proxy_ready=false / physical_reid_ready=false / physical_aux_ready=false**. Proxy 차단은 채택 target/유효 쌍 부재와 Validation/Test 최소 known5·unknown5 미충족이며 촬영 대기는 차단 사유가 아니다. 독립 촬영 manifest 부재는 보조 평가의 별도 차단 사유다. Phase 1의 엄격한 `next_stage_ready=false`는 그대로다.
- 실제 전체 자동 테스트 **94 passed, 0 failed/error/skipped**(기존41 + 종전 Phase2 45 + 신규8). 새 테스트는 2existing+3awaiting, C09/C10 모든 Proxy fold 제외, 잘못된 입력 차단, 구형 CSV/3개 예약, 촬영 대기 비차단을 포함한다. 실제 빈 training contract는 형식/hash 검증 `valid=true`, identity_count0이며 실제 loss/gradient/batch 검증이 아니다.
- 원본850개·Phase 1 산출물191개·이전 Phase2 입력32개와 기존 Audit/Baseline/41개 테스트 코드의 SHA 불변을 확인했다. 새 입력/결과는 별도 디렉터리에 저장했다. `projects.md`는 작업 전 내용의 정확한 prefix를 보존했다.

산출물: [현재 검수 결과·실행 명령·차단 사유](docs/phase2_five_holdout_review_2026-11-02.md) / [갱신된 입력 방법](docs/phase2_review_usage.md). 새 입력은 `/workspace/carrier-runs/phase2-five-inputs-2026-11-02/`, 결과는 `/workspace/carrier-runs/phase2-five-results-2026-11-02/`다. 결과의 `visual_drafts/index.md`에 우선 검수와 10개 묶음·원본 시트 링크가 있으며 `review_inputs/user_confirmations.json`에 실제 답변을 보존했다.

입력 CSV/구성 hash 전체는 결과 `summary.json`에 있다. `protocol.json` SHA-256은 `c562aedb63d01d0bc868e556dad0fdfb7b11a30e2f828658476210ff4e99f006`, `training_contract.json`은 `c8c530f22a8da63ef38955e6aba3a02d3ed84600e11b8b8aad53235b9bbc7239`다. 실제 실행·보존 확인과 초안 hash는 `execution_record.json`으로 남긴다. 클라우드의 로컬 묶음은 외부 장기 백업 완료로 기록하지 않는다.

**다음:** 실제 출처/AI 미사용 근거·범위 밖 가방·pHash 반복 후보·MPO 대표 프레임·불확실 관계를 사람이 확인해 현재 CSV의 새 버전에 반영한다. 승인 근거가 없는 자료는 계속 보류하고, 채택 자료로 누출·평가 후보·유효 쌍·최소 수량을 충족한 뒤 Proxy Baseline 준비로 이동한다. 이번에는 DINOv2 추론·Head 학습·최종 Test·RunPod·실제 loss/gradient·Mac/MPS 실행·신규 촬영을 수행하지 않았다.

검수 자료 전달용 로컬 ZIP도 생성했다: `/workspace/carrier-runs/phase2-five-review-package-2026-11-02.zip`(79,616,003 bytes, 281 entries). 기존 Audit 시트·새 입력/프리뷰·현재 결과/초안·관련 문서를 포함하며 원본 이미지 파일은 포함하지 않는다. ZIP CRC 검사 통과, SHA-256 `cde2d662c2e973b1d817ea74f22a5b0a49eef45e3f17f3c219721034ef08204a`; 인접 `.sha256` 파일을 생성했다. 같은 클라우드 안의 로컬 패키지이며 외부 장기 백업 완료가 아니다.


## 2026-11-02 — Proxy 묶음 검수 시작·실사 확인 반영 (진행 중)

**상태: 850장 실사/AI 미사용 확인 반영·기존 도구 최소 보완·106개 테스트 통과. 첫 18 ID/70장 시각 확인 대기이며 새 Proxy 승인0장.**

- 기존 코드·projects.md·Phase 2 결과를 재확인했다. 사용자 추가 확인에 따라850개 전체에 `ai_status=reviewed_no_ai`를 기록하고, 원본 inventory SHA와 실제 확인 원문을 새 `user_confirmations.json`에 연결했다. AI 여부만으로 재검수/차단하지 않으며 동일 실물 또는 묶음 승인으로 승격하지 않는다.
- `review_dataset.py`만 최소 보완해 `source_type=unknown`을 저신뢰 `provisional_listing` + `folder_reviewed` + `reviewed_photo`에 허용했다. 실제 출처 유형을 만들어 채우지 않고 기존 엄격한 물리적 승인·검수 근거·SHA·MPO 조건을 유지한다. `tests/test_proxy_source_evidence.py` 신규12개 포함 전체 **106 passed**, 실패/오류/생략0, 기존 AnyIO 경고1개. 기존41개 테스트는 수정하지 않았다.
- 후보121 ID·633장을18/17/17/17/17/17/18개씩7묶음으로 준비했다. 기존 HTML 생성 함수와 Contact Sheet를 재사용했다. 첫18개 시트를 실제 다시 확인했으며, 원본75장 중 C05 제외5장을 빼면 후보70장이다. C07/C11/C12의 MPO12개는 별도 검수다.
- 첫 묶음 사용자 답변은 “Contact Sheet를 먼저 보여줘…문제가 없다면70장을…승인하자”이므로 아직 승인으로 적용하지 않았다. 각 ID에 서로 다른 캐리어가 섞였는지 확인할 수 있도록18개 시트를 표 없이 다시 개별 표시한다. C05 1~5제외 및 MPO 대표 프레임 별도 판정은 유지한다.
- 승인 전 실제 컴파일: **verified_physical0 / Proxy0 / 제외9(2ID) / 보류841(173ID)**, Train/Validation/Test0. `proxy_ready=false`, `physical_reid_ready=false`, `physical_aux_ready=false`, 예약5개 완료. 추가 촬영은 Proxy 차단 사유가 아니다. pHash12쌍/MPO22개는 아직 최종 판정 대기다. AI 미사용 확인은 완료됐고 현재 미충족 항목은 사람의 묶음 승인 및 유효 학습/평가 수량이다.
- 원본/이전 산출물/기존 Audit·Baseline 코드 SHA1252개를 작업 전 snapshot과 대조해 불변을 확인했다. 이전 projects.md 내용도 정확한 prefix로 보존한다. DINOv2 추론·Head 학습·최종 Test·RunPod는 실행하지 않았다.

새 입력 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02/`, 승인 전 결과 `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r00/`. Protocol SHA `1db1959126714fcb4be5dbac869e90963a1a35de17d384631fe6f24e08657396`. 실제 사용자 응답·미적용 사유와 입력/테스트/보존 검증을 `review_progress_events.json`, `execution_record.json`, `tests.xml`로 남겼다.

현재 진행 기록: [Proxy 검수 진행 결과](docs/phase2_proxy_review_progress_2026-11-02.md) / [입력 방법](docs/phase2_review_usage.md). 사용자 확인이 도착한 묶음만 승인하고 기존 CSV·분할·누출·관계·readiness를 새 결과 버전으로 검증한다. 현재 학습 데이터 확정 또는 proxy_ready 달성으로 기록하지 않는다.


## 2026-11-02 — Proxy 첫 18 ID 사용자 승인 반영

**상태: 사용자 라벨 승인 18 ID·70장. MPO 대표 프레임 12장 보류로 실제 Proxy manifest는 15 ID·58장. 전체 58채택/9제외/783보류, proxy_ready=false.**

- 사용자가 18개 시트를 본 뒤 “모두 혼합없음, Proxy 승인”이라고 확인했다. 해당 ID의 소속 hash에 연결해 `provisional_listing`/`folder_reviewed`/`reviewed_photo`/출처 유형 `unknown`으로 기록했다. C05 1~5번과 기존 제외 9장은 유지했다. 물리적 실물·독립 세션·출처 URL 검증으로 승격하지 않았다.
- C07 3장·C11 5장·C12 4장, 총 MPO 12장은 별도 프레임 검수 요청에 따라 보류했다. 승인 범위 70장과 실제 manifest 58장을 구분했다. 이미지 상태별 ID 수는 Proxy 15/제외 2/보류 158이며 C05가 Proxy/제외에 겹친다. 검증 실물은 0이다.
- 새 입력 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r01`, 새 결과 `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r01`로 실제 compile했다. 원본·이전 입력/산출물 1322개 파일의 SHA 불변과 기존 projects.md prefix 보존을 확인했다.
- 현재 분할은 Train 9 ID·35장 / Validation 3 ID·11장 / Test 3 ID·12장이다. 누출 그룹의 상위 분할 교차 0, 반복 뷰의 Gallery/Query 교차 0을 확인했다. Validation/Test 각각 known 2·unknown 1이라 최소 5·5에 미달해 proxy_ready=false다. 미확인 실물들이 서로 다르다고 증명한 것은 아니다.
- 유효 Negative는 전체 채택 15 target에서 105쌍, Train 9 target에서 36쌍이며 모두 탐색적 Proxy 상이성 가정이다. 학습 Hard Negative/불확실 쌍 0, 정적 잠재 유효 anchor 35개다. C170/C171 관계는 보존했지만 아직 미채택이다. 실제 training contract 검증은 valid=true, identity_count=9다. 실제 loss/gradient/batch는 미실행이다.
- Holdout 5개 예약을 유지했다. C09/C10 원본 10장은 모든 Proxy 분할에 없고 aux03~05는 사진 대기다. 추가 촬영은 Proxy 준비의 선행조건이 아니다. AI·출처·예약은 현재 차단 사유가 아니다.
- 이번 단계는 코드 변경 없이 사용자 판정 CSV·manifest·분할의 통합 검증을 실행했다. 전체 pytest는 반복하지 않았고 동일 코드의 직전 106 passed 결과를 유지한다. 실행 기록은 r01의 execution_record.json에 있다. DINOv2 추론·Head 학습·최종 Test·RunPod는 실행하지 않았다.
- 다음 17 ID·87장 시트를 실제 재확인했다: C30/C34/C35/C36/C37/C38/C39/C40/C41/C42/C43/C44/C45/C46/C47/C51/C52. MPO 0개, 기존 pHash는 C37 #2/#4 한 쌍이다. C40/C46 #1/#2는 추가 반복 후보 초안으로 additional_pair_drafts.json에 SHA로 연결했으며 자동 대표화하지 않았다. 다음 채택 compile 전에 기존 pair_reviews.csv에 미판정 관계로 추가해 판정 전 readiness를 차단해야 한다. C51 첫 사진 표식과 나머지 묶음도 사람 확인 때 유의한다.

Protocol SHA-256: `57632cf8cff27931672f503b07beaf53edc81bfbb7b1493664e3c5feb0854698`. [최신 묶음별 진행 기록](docs/phase2_proxy_review_progress_2026-11-02.md). 다음 묶음 17개 시트를 개별 표시해 사용자 확인을 받으며 아직 승인하지 않는다. 현재 학습 데이터 확정 완료로 기록하지 않는다.


## 2026-11-02 — Proxy 두 번째17 ID 사용자 승인 반영

**상태: 누적 라벨 승인35 ID·157장, MPO12장 보류 후 실제 manifest32 ID·145장. 전체145채택/9제외/696보류, proxy_ready=false.**

- 사용자가 두 번째17개 시트를 본 뒤 “모두 혼합없음, Proxy 승인”이라고 확인해87장에만 승인했다. source_type=unknown/folder_reviewed/reviewed_photo로 유지하며 실물·독립 세션·중복 관계로 승격하지 않았다. 기존 제외9장과 Holdout5개를 보존했다.
- C40/C46 #1↔#2를 기존 pair_reviews.csv에 경로/SHA로 연결한 미판정 행으로 추가했다. 기존 pHash12쌍과 별도의 추가후보2쌍이며, 현재 채택범위의 C37/C40/C46 미판정3쌍이 readiness를 차단한다. 자동 대표화·검수자/근거 생성은 하지 않았다.
- 새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r02` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r02`다. 원본·이전 입력/산출물1402개 SHA 불변과 기존 프로젝트 기록 prefix 보존을 확인했다.
- 분할: Train19 ID·81장 / Validation7 ID·40장(known6·unknown1) / Test6 ID·24장(known5·unknown1). 확인된 누출 그룹 교차0·확인된 반복 뷰 Gallery/Query 교차0. 미판정3쌍은 현재 모두 Train에 있지만 반복 무누출을 입증한 것으로 기록하지 않는다. proxy_ready=false는 미판정 관계와 평가 unknown 최소수량 부족 때문이다.
- 유효 Negative는 전체496쌍/Train171쌍이며 모두 탐색용 Proxy 가정이다. 학습 Hard Negative/불확실 실물 쌍0, 정적 유효 anchor81개. training contract 검증 valid=true, identity_count19. 실제 loss/gradient/batch는 미실행이다.
- 코드 변경 없이 실제 CSV/manifest/분할·계약·원본 보존의 통합 검증을 실행했다. 동일 코드의 직전 전체106 passed 결과를 유지하며 이번에는 전체 pytest를 반복하지 않았다. DINOv2 추론·Head 학습·최종 Test·RunPod는 실행하지 않았다.
- 세 번째17 ID·81장 시트를 모두 실제 확인했다(C53/C54/C55/C56/C58/C59/C60/C61/C62/C63/C64/C65/C66/C67/C69/C70/C71). MPO0·기존 pHash0. C55/C64/C71의 양면 연결, C56 #2 가림, C66의 적은 전체 시점에 유의해 사용자에게 표시한다. 비슷한 모델이라는 이유만으로 관계/그룹을 자동 생성하지 않았다. 아직 이 묶음은 승인하지 않았다.

Protocol SHA-256: `5c48def79764c36500755aefa780ea599a670fdde76f98244006dc9d70209000`. 실행 상세는 r02의 execution_record.json, [누적 진행 기록](docs/phase2_proxy_review_progress_2026-11-02.md)에 남겼다. 현재 학습 데이터 확정 완료로 기록하지 않는다.


## 2026-11-02 — Proxy 세 번째 17 ID 사용자 승인 반영

**상태: 누적 라벨 승인 52 ID·238장, MPO 12장 보류 후 실제 manifest 49 ID·226장. 전체 226채택/9제외/615보류, proxy_ready=false.**

- 사용자 원문 “혼합없음 프록시 승인”을 표시한 세 번째 17 ID·81장에 반영했다. 소속 hash·사용자 원문·실사 근거를 연결하고 unknown/folder_reviewed/reviewed_photo 저신뢰 경로를 유지했다. 교차 ID 제품·실물 그룹, 검증 실물/독립 세션으로 승격하지 않았다. 기존 제외 9장과 Holdout 5개를 보존했다.
- 새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r03` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r03`다. 원본·이전 산출물 1482개 파일 SHA 불변과 기존 프로젝트 기록 prefix 보존을 검증했다.
- Train 29 ID·129장 / Validation 10 ID·45장 / Test 10 ID·52장, 평가 양쪽 known 8·unknown 2다. 미판정 3쌍 및 unknown 최소수량 미충족으로 proxy_ready=false다. C37/C40은 양쪽 Train, C46은 양쪽 Test unknown_query다. 확인된 누출 그룹 교차 0·확인된 반복 뷰 Gallery/Query 교차 0이며 미판정 후보의 반복 여부까지 확정한 것은 아니다.
- 유효 Negative 전체 1176쌍/Train 406쌍은 모두 Proxy 가정이다. 학습 Hard Negative/불확실 실물 쌍 0, 정적 유효 anchor 129개. training contract valid=true, identity_count29. 실제 loss/gradient/batch는 미실행이다.
- 코드 변경 없이 실제 데이터/분할/계약/보존 검증을 실행했다. 진단용 미판정 집계에 확인된 C15 관계가 포함된 오류를 수정하고 최종 검증을 통과했다. 같은 코드의 직전 106 passed 전체 pytest는 반복하지 않았다. DINOv2 추론·Head 학습·최종 Test·RunPod는 실행하지 않았다.
- 네 번째 17 ID·78장 시트를 모두 실제 확인했다(C72/C73/C74/C75/C76/C77/C78/C79/C80/C81/C82/C83/C84/C86/C88/C89/C91). MPO 0·기존 pHash 5쌍이다. C76의 양면 구조를 사용자 확인 때 유의한다. C81 #1/#5는 추가 반복 후보로 additional_pair_drafts.json에 경로/SHA를 기록했으며 다음 채택 전 기존 pair_reviews.csv에 미판정으로 등록해야 한다. 이 묶음은 아직 승인하지 않았다.

Protocol SHA-256: `a8d0a23aaef5f9831567fbf89755c72ff12e7baa6e5e347d83d2586a09bd9ed2`. 실제 실행 상세는 r03의 execution_record.json, [누적 진행 기록](docs/phase2_proxy_review_progress_2026-11-02.md)에 남겼다. 현재 학습 준비 완료로 기록하지 않는다.


## 2026-11-02 — Proxy 네 번째 17 ID 사용자 승인 반영

**상태: 누적 라벨 승인69 ID·316장, MPO12장 보류 후 실제 manifest66 ID·304장. 전체304채택/9제외/537보류, proxy_ready=false.**

- 사용자 원문 “혼합없음, 승인”을 표시한 네 번째17 ID·78장에만 반영했다. 저신뢰 unknown/folder_reviewed/reviewed_photo 경로를 유지하고 실물·독립 세션·반복 사진 판정으로 승격하지 않았다. C81 #1/#5는 기존 pair_reviews.csv에 미판정으로 등록해 선택 전 관계를 누락하지 않았다. 기존 제외9장·Holdout5개를 보존했다.
- 새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r04` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r04`다. 원본/이전 산출물1562개 SHA 불변과 기존 projects.md prefix 보존을 확인했다.
- Train40 ID·188장 / Validation13 ID·55장 / Test13 ID·61장, 평가 양쪽 known10·unknown3이다. 확인된 누출 그룹 교차0·확인된 반복 뷰 Gallery/Query 교차0. 현재 미판정9쌍은 C37/C46 양쪽 Validation Query, 나머지 양쪽 Train이다. proxy_ready=false는 미판정 관계와 평가 unknown 최소수량 부족 때문이다. 반복 관계가 확정된 것으로 기록하지 않았다.
- 유효 Negative 전체2145쌍/Train780쌍은 모두 Proxy 가정이다. 학습 Hard Negative/불확실 실물 쌍0, 정적 유효 anchor188개. 계약 valid=true, identity_count40. 코드 변경 없이 실제 데이터/분할/계약/보존 검증을 실행했으며 직전106 passed 전체 pytest는 반복하지 않았다. 실제 loss/gradient·DINOv2 추론·Head 학습·최종 Test·RunPod는 미실행이다.
- 다섯 번째17 ID·112장 시트를 모두 실제 확인했다(C94/C95/C97/C98/C99/C100/C102/C103/C105/C107/C110/C111/C112/C113/C114/C115/C116). MPO0·기존 pHash2쌍이다. C111 #6 배경 차이는 사용자 묶음 확인에 표시한다. C99 #3/#9/#10의 정면 반복 후보 세 직접 비교를 additional_pair_drafts.json에 SHA로 연결했으며 해당 ID 채택 전 기존 pair_reviews.csv에 미판정으로 등록해야 한다. 아직 이 묶음은 승인하지 않았다.

Protocol SHA-256: `3cc50207fd50d843913a57d9f788d2d5962394a51f8791fdb3f56960ae7d50c9`. 실행 상세는 r04의 execution_record.json, [누적 진행 기록](docs/phase2_proxy_review_progress_2026-11-02.md)에 남겼다. 학습 준비 완료로 기록하지 않는다.


## 2026-11-02 — 남은 Proxy 후보 묶음 전체 사용자 승인 반영

**상태: 후보121 ID·633장 라벨 승인 완료. MPO12장 보류 후 실제 manifest118 ID·621장. 전체621채택/9제외/220보류, proxy_ready=false(선택 사진 관계 미판정).**

- 사용자 원문 “이 뒤로는 전부 확인했어. 나머지 다 혼합없고, 프록시 승인 진행해”를 남은5~7묶음52 ID·317장에 반영했다. 소속 hash와 사용자 원문에 연결하고 unknown/folder_reviewed/reviewed_photo 저신뢰 경로를 유지했다. 후보 밖53 ID·기존 제외9장·Holdout5개·엄격한 실물 경로는 보존했다.
- 새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r05` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r05`다. 원본/이전 산출물1642개 SHA 불변과 기존 프로젝트 기록 prefix 보존을 검증했다.
- 추가 반복 후보C40/C46/C81/C99세쌍/C156, 총7쌍을 기존 pair_reviews.csv에 미판정으로 등록했다. 전체pair21행 중2행은 기존 사용자관계이고19쌍은 미판정이다. 그중 선택된15쌍이 유일한 Proxy readiness 차단이다. 라벨 승인이나pHash만으로 사진 대표화/실물 판정을 적용하지 않았다.
- Train71 ID·392장 / Validation24 ID·116장(known19·unknown5) / Test23 ID·113장(known18·unknown5)으로 최소평가수량을 충족했다. 확인된 누출 그룹 교차0·확인된 반복 뷰 Gallery/Query 교차0, 미판정15쌍의 현재 Gallery/Query 교차0을 확인했으나 관계를 확정한 것은 아니다.
- 유효 Negative 전체6903쌍/Train2485쌍은 모두 Proxy 가정이다. 학습 Hard Negative/불확실 실물 쌍0, 정적 유효 anchor392개. 계약 valid=true, identity_count71. 코드 변경 없이 실제 데이터 통합 검증을 실행했으며 직전106 passed 전체 pytest는 반복하지 않았다. 실제 loss/gradient·DINOv2 추론·Head 학습·최종 Test·RunPod는 미실행이다.
- 마지막52 ID의 기존 시트도 모두 실제 다시 확인했다(5묶음112장/6묶음99장/7묶음106장, MPO0). C145의 의미 있는 전체손잡이/근접뷰 차이는 유지했다. C156정면반복은 미판정후보로 등록했다. C142 #7 보관덮개로 본체전체가 가려진 사진은 제외를 제안했지만 현재승인상태를 바꾸지 않았다.
- 사진 기술 권고안을 technical_review/proposal.json/md와 MPO22비교MD로 저장하고 사람에게3문항을 요청했다. 권고는 MPO22 frame0, 사진관계19쌍(반복후보10/다른시점8/비중복1), C142 #7 제외 및 C98/C103 실물관계다. 아직 기술 판정은 미적용이다. 권고안 SHA-256 `2df26fccb9708d9d91c001c20ae29a5288188657a4e3767984295ca00c9cd684`.

Protocol SHA-256: `b2c2972be4a2a080220e8b712c87301139745e1fcf55f4168d9ae7e451f67257`. 실제 실행 상세는 r05의 execution_record.json, [누적 진행 기록](docs/phase2_proxy_review_progress_2026-11-02.md)에 남겼다. 라벨 검수 완료와 학습 준비 완료를 구분하며 현재 Baseline 진입은 차단 상태다.


## 2026-11-02 — 사진 기술 검수 확정·Proxy 데이터 준비 완료

**상태: proxy_ready=true. Proxy121 ID·632장 채택 / 제외10장 / 보류208장. 반복 대표 미사용7장 제외 후 실제625장 분할. 물리적 Re-ID/보조평가 준비와 모델 실행은 별개다.**

- 사용자 응답 “22개 모두 frame 0 승인”, “권고안 전체 적용”, “서로 다른 실물로 확인”을 r06/r07/r08 입력에 순차 반영했다. MPO22개 RGB frame0만 사용하고 보조프레임을 추가 표본으로 세지 않는다. 사진관계19쌍(반복10/다른시점8/비중복1)과 C142 #7 본체 완전가림 제외, C98/C103 confirmed_distinct를 적용했다. 제품·물리적 실물 라벨·독립 세션/출처 검증으로 자동 승격하지 않았다.
- 기존 제외9장에 C142 1장만 추가해 총10장(3ID)이며 C05/C142는 채택/제외 양쪽이다. 사진관계 반복10쌍은8그룹이고, 그중 채택6그룹에서7장을 대표 미사용으로 기록했다. 원본/라벨은 보존하며 C28/C31은 미채택 상태다. 같은제품의 다른실물 C170/C171 관계도 유지하지만 현재채택범위 밖이다.
- 최종 입력/결과: `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r08` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r08`. 원본/이전 산출물1887개 SHA와 기존 Baseline/Audit/41개 테스트를 포함한9파일 SHA 불변, 기존 projects.md prefix 보존을 확인했다.
- 고정분할: Train73 ID·378장 / Validation24 ID·119장(Gallery19/Query76/unknown24) / Test24 ID·128장(Gallery19/Query83/unknown26). 평가 양쪽 known19·unknown5, 확인된 누출그룹/반복뷰 GalleryQuery 교차 및 known/unknown ID중첩0이다. 모든 사용 반복그룹은 대표1장만 포함한다. 미판정 사진/프레임0이며 Proxy차단사유가 없다.
- 유효 Negative 전체7260쌍=확인된상이실물1+Proxy가정7259, Train2628쌍은 모두Proxy가정이다. 학습 Hard Negative/불확실 쌍0, 정적유효anchor378, contract valid=true/identity_count73. 실제batch/loss/gradient는미실행이다. source_type=unknown/folder_reviewed/reviewed_photo의 저신뢰를 유지하며 verified_physical0이다.
- Holdout5개예약완료(C09 7장/C10 3장/aux03~05사진대기)이며 원본10장은 모든Proxy분할에 없다. 추가촬영은Proxy선행조건이아니다. physical_reid_ready=false/physical_aux_ready=false/기존Phase1next_stage_ready=false를 유지한다.
- 동일코드의 전체106passed JUnit/코드hash를 보존하고 최종실제입력의 승인범위·MPO/pixelSHA·반복대표·분할·관계배열·hash/order/계약/readiness를 자동/독립검증했다. 이번최종단계는CSV판정변경으로 전체pytest를 반복하지 않았다. DINOv2추론·Head학습·최종Test·RunPod·Mac/MPS는 미실행이다.
- 데이터기준으로 Proxy Baseline 단계 진입가능하다. 기존main.py는 폴더입력 평가경로를 그대로 유지하므로 새manifest/역할·Validation전용threshold·mAP 연결은 후속구현이다. Proxy성능을 실제공항 물리적Re-ID 정확도로 해석하지 않는다. 후보밖52 ID·208장은 계속보류하며 원본/기존기록은 보존했다.

Protocol SHA-256 `51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd`, training_contract SHA-256 `98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f`. [최종 결과·검증·한계](docs/phase2_proxy_dataset_final_2026-11-02.md) / [사용법](docs/phase2_review_usage.md). 실제 사용자근거와 실행검증은 r08의 review_inputs/user_confirmations.json 및 execution_record.json에 있다. 데이터/시각화/대형산출물은 Git 밖에서 보관하며 외부장기백업은 미확인이다.

최종 검수 자료 로컬 패키지 `/workspace/carrier-runs/phase2-proxy-ready-2026-11-02.zip`을 생성했다(79,827,779 bytes, 313 entries). ZIP CRC 검사 통과, SHA-256 `4a13877c3346957054e26e9dc52c3b4a84663889c9a528115e35938f1164e360`; 인접 `.sha256` 파일을 저장했다. 원본850개 사진 파일은 포함하지 않으며 Contact Sheet·프레임 비교·최종입력/결과·관련코드/문서를 포함한다. 패키지의 프로젝트 기록은 ZIP 생성 직전 스냅샷이다. 같은 클라우드의 로컬 패키지로 외부 장기 백업 완료는 아니다.


## 2026-11-03 — Phase 3 Proxy Baseline 구현·테스트, 실제 모델 다운로드 차단

**상태: Baseline 연결·캐시·공통 평가 구현과 219개 자동 테스트 통과. 현재 실행 환경의 Hugging Face 프록시403으로 실제 pretrained 모델·CLS·Validation 지표·threshold는 미생성이다. Phase 3 실측 완료로 기록하지 않는다.**

- 작업 전 현재 코드·프로젝트 기록·Phase 2 최종 결과를 확인했다. baseline_data.py/dinov2_features.py/retrieval_metrics.py/proxy_baseline.py, requirements-baseline.txt, 테스트4개 파일을 추가했다. 기존 main.py는 threshold_metrics만 공통 pairwise 함수에 위임해 전처리·CLS·기존 지표 형식을 유지했다. 별도 웹앱이나 학습 시스템은 없다.
- 공식 protocol51cd/contract98fe/inventoryfe9a hash를 pin하고 원본850 SHA·소속·625사용/632전체split·고정 Train73/Validation24/Test24 및 378/119/128장·역할·known/unknown·반복 대표·누출·Holdout을 실제 검증했다. 모델용 선택은 Train378+Validation119=497장이다. Test 추론/평가 경로는 없으며 원본·라벨·분할·Phase 1/2를 변경하지 않았다.
- 기존 짧은 변256 bicubic→중앙224→ImageNet 정규화와 동일한 입력, 완전 동결·inference_mode CLS768 raw/L2 캐시, source/pixel/model/revision/전처리/순서/hash 검증과 원자적 저장을 구현했다. 원격 모델은 immutable commit·공식 LFS SHA·완전 checkpoint 로딩을 검증한다. 실제 JPG/MPO/WebP/HEIF/PNG 각1장 입력 검증은 통과했지만 실제 DINOv2 가중치 forward는 미실행이다.
- 공통 평가는 known Query76만 Top-1/mAP에 포함하고 unknown24로 FPIR을 계산한다. Query-level 식별 P/R/F1·FNIR과 기존 pairwise 지표를 분리한다. threshold는 Validation 식별 F1 최대→FPIR 최소→높은 threshold로 고정했다. Test로 선택하지 않는다. 실제 성능 수치는 아직 없다.
- 새 CPU 환경 `/workspace/scratch/carrier-baseline-venv`에 Torch2.7.1+cpu/Transformers4.51.3 등을 설치했다. CPU quota4코어·메모리16GiB이며 CUDA/MPS는 없다. 최종 전체 자동 테스트는 **219 passed, 0 failed/error/skipped**(기존106+신규113)다. 처음214개 통과 후 독립 리뷰의 Torch interop 재호출 문제를 수정하고5개 회귀 검사를 추가한 결과다. 합성/fake 테스트를 실제 pretrained 추론 성공으로 기록하지 않았다.
- 사용자가 huggingface.co/cas-bridge.xethub.hf.co 허용 목록 수정과 재시도를 지시해 정상 proxy 경로로 재시도했다. 실제 CLI는 공개 모델 API 요청에서 ProxyError/tunnel403으로 exit1 종료했다. 최종 재확인도 같은403이며 현재 관측 정책은 restricted/enforced, spec_revision1, allowed_hosts=[]다. 저장된 설정의 ready와 현재 실행 환경 적용 상태를 구분했다. proxy 우회·임의 mirror·랜덤 가중치 대체는 하지 않았다.
- pretrained 가중치0·실제 CLS 캐시0·Validation metrics/threshold 미생성이며 실제 캐시 기반 Head 준비는 차단 상태다. 성공 run 디렉터리를 발행하지 않았고 실패 기록은 별도 status 디렉터리에 저장했다. Test 모델 추론/평가·Head 학습·실제 loss/gradient·RunPod·유료 GPU 생성·macOS/MPS 실행은 미실행이다.

테스트·hash·환경·실패 근거와 재개 명령은 `/workspace/carrier-runs/phase3-baseline-status-2026-11-03/`의 execution_record.json/tests.xml/environment-freeze.txt/resume_command.txt에 있다. [실행 방법](docs/phase3_proxy_baseline_usage.md) / [구현·실행 결과와 차단 원인](docs/phase3_proxy_baseline_results_2026-11-03.md). 원본850개·Phase 1 산출물191개·최종 Phase 2 산출물89개 및 기존 Audit/Review/Split/41개 테스트 등은 SHA 불변이다. main.py의 공통 지표 위임만 의도적으로 변경했다. 이전 프로젝트 기록은 정확한 prefix로 보존했다. 데이터·대용량 파일은 Git 밖에 있다.

**다음:** 새 허용 설정이 현재 실행 환경에 적용되거나 기존 공식 로컬 safetensors snapshot이 제공되면 실제 모델 로딩→497 CLS 캐시→Validation 측정/threshold 저장→Head 연결 준비를 이어 진행한다. 현재 Phase 2 proxy_ready=true와 Phase 3 실측 완료는 별개이며 Proxy 성능을 공항 물리적 Re-ID 정확도로 해석하지 않는다.

구현·실패근거 전달용 로컬 ZIP `/workspace/carrier-runs/phase3-baseline-implementation-2026-11-03.zip` 생성(155,515 bytes, 41 entries), CRC검사 통과, SHA-256 `4208050af01867dfe09cb39d8cd1eec050987c313c64c5563cae54f0bf276d10`. 원본·Phase2대형산출물·모델가중치·실제추론결과는 포함하지 않는다. 외부장기백업 완료는 아니다.


## 2026-11-03 — 새 Codex Cloud 이관용 원본·코드 복원 패키지

**상태: 실제 원본850장·최종r08의 SHA/고정분할을 확인하고 데이터 ZIP 생성 및 빈 디렉터리 복원을 검증했다. 전체 자동 테스트268 passed. 모델/실측결과를 새로 만들지 않았다. 외부 장기 백업은 미완료다.**

- 원본174 ID·850개 파일(401,271,709 bytes), 원본 source manifest와 Phase1 사본 일치, C21/C24 존재·C138 부재, 원본0444를 확인했다. Phase1 전체191파일/174 Contact Sheet, Phase2 r08 입력56파일·결과33파일 및 검수근거/manifest/protocol/training contract/관계배열/ID순서, r00 테스트근거 summary, 기존 초기판정과 Phase3 실제 실패·219개 테스트 기록5파일을 확보했다. 누락 원본·가중치·결과를 재생성하지 않았다.
- 새 데이터 ZIP은 `/workspace/restore-packages/2026-11-03/carrier-data-2026-11-03.zip`(479,618,289 bytes, payload1,138파일/487,125,060 bytes), SHA-256 `6b8daa6fa107e303745c0095ebf23541dcfa9b11783e8856ead73f8e43aa52a7`이다. 파일별 manifest를 포함한다. 동일 ZIP의25MiB 조각19개를 생성하고 실제 재조립 후 전체SHA 일치를 확인했다.
- `restore_package.py`와49개 회귀 테스트를 추가했다. 표준 라이브러리로 ZIP SHA/CRC·파일별SHA/크기·경로/멤버십·모드 검증, 안전 추출, 기존 다른파일 덮어쓰기 거부, 분할 ZIP 검증/재조립을 제공한다. 별도 검수시스템은 만들지 않았다. 기존219개 포함 **268 passed/0 failed/error/skipped**를 실제 실행했고 JUnit은 새 패키지 폴더의 restore-tests.xml에 저장했다.
- `/workspace/restore-checks/2026-11-03` 빈 루트에 실제 데이터ZIP을 추출하고1,138개 SHA/크기/모드 일치를 확인했다. 복원된 원본850 SHA·r08 protocol/contract/관계·예약·분할을 load_phase2_dataset으로 재검증했다. 원본625사용/632전체split, Train73 ID·378장/Validation24 ID·119장/Test24 ID·128장 및 Train+Validation497장이 일치한다. Test는 메타데이터 무결성만 확인했으며 추론/평가하지 않았다.
- Proxy121 ID·632채택/10제외/208보류와 반복대표 미사용7장, proxy_ready=true 및 physical_reid_ready=false/physical_aux_ready=false를 유지한다. C09/C10 및 aux03~05의 Holdout5개 예약·분할제외도 유지한다. 원본·기존결과1,138개 SHA와권한 불변, 기존 projects.md prefix 보존을 다시 확인했다.
- Git 반영대상은 실제 존재하는 Phase1/2/3 코드·테스트·문서와 복원도구다. 새코드ZIP은 반영 커밋의 추적파일 스냅샷으로, Git bundle은 이력 보존용으로 분리한다. 최종 코드커밋·ZIP SHA·코드와데이터의 동시 복원 검증은 패키지 폴더의 CODE_RESTORE_MANIFEST.json/RESTORE_VERIFICATION.json/SHA256SUMS에 기록한다. 원본·Audit대형파일·venv·모델은 Git에 넣지 않는다.
- Phase3 실제 pretrained 가중치/CLS cache/Validation 지표/threshold는 현재403 차단으로 없으며 기존 실패기록만 보존했다. DINOv2 추론·Head 학습·최종Test·RunPod·유료GPU·Mac/MPS 실행은 이번에도 하지 않았다. 과거 Git의 소형CSV/그래프는 역사자료이며 새Phase3 실측이 아니다.

[복원·다운로드·전송·검증 방법](docs/restore_package_usage_2026-11-03.md). 현재 Cloud 로컬 ZIP/채팅링크는 장기백업이 아니다. 사용자가 Mac/개인Drive/외장디스크에 복사하고 SHA를 확인한 후에만 외부백업 완료로 처리한다. 기존 파일의 절대경로 기록과 판정·분할·해시는 수정하지 않는다.

후속 확인: 로컬 브랜치 `codex/phase2-phase3-restore-20261103`에 실제 Phase1/2/3 코드·테스트·문서44파일을 커밋했다. 초기 코드ZIP107개 추적파일의 SHA/모드를 실제 추출 검증했고 Git bundle의 완전이력 검증·빈 디렉터리 clone·git fsck도 통과했다. 최종 문서보완 커밋을 포함한 코드ZIP/bundle의 최종SHA는 패키지 검증기록에 저장한다. 원격 `https://github.com/wnsdn822/MyCarrier.git` push는 자동승인 검토가 “사용자의 Git반영 요청은 해당 목적지로의 내용 전송을 명시적으로 승인하지 않았다”는 이유로 거부했다. 우회·재시도하지 않았으며 원격push는 미완료다. 로컬커밋/오프라인bundle 복원은 사용 가능하고, 원격전송은 최종 결과에서 대상·커밋을 제시한 후 별도승인을 받는다.


## 2026-11-03 — 비공개 GitHub 전송: 코드 Push 완료·Release 네트워크 차단

**상태: 연결 계정/비공개 저장소 권한 확인 및 미반영 코드2커밋 Push 완료. Release 생성·데이터 업로드·원격 asset SHA 검증은 네트워크 차단으로 미완료다.**

- 사용자로부터 GitHub를 통한 비공개 Release 업로드와 미반영 커밋 Push를 명시적으로 요청받았다. GitHub 연결 도구로 계정wnsdn822, 저장소wnsdn822/MyCarrier의 visibility=private 및 admin/maintain/push/pull 권한, 별도 collaborator permission=admin을 확인했다. 공개 저장소에는 업로드하지 않았다.
- d4fa25b/01e0594의 변경은 실제 Phase1/2/3 구현·테스트·문서와 복원도구다. 원본/대형산출물 없는 범위를 확인한 후 origin의 codex/phase2-phase3-restore-20261103 브랜치에 정상 Push했다. git ls-remote로 원격HEAD `01e0594c29b75c9858b8d8d6df2065d0ae4a5aff`를 독립 확인했다. 강제Push/기본브랜치 병합/PR 생성은 하지 않았다.
- 기존 데이터ZIP479,618,289 bytes·코드ZIP372,155 bytes 및 SHA256SUMS11항목을 실제 재검증했다. 코드ZIP107파일이01e0594의 Git blob과 전부일치했다. 원본·기존패키지·실험결과는 수정하지 않았다. 기존268 passed 결과를 보존하며 이번에 학습/추론/최종Test를 실행하지 않았다.
- 현재 관측된 Cloud 정책은 restricted/enforced, revision1이다. gh api user 및 정상프록시 HTTPS 연결을 실제 시도했으나 api.github.com과uploads.github.com 양쪽 CONNECT403으로 실패했다. 연결도구의 GitHub 계정/저장소 권한과 Cloud CLI의 API 접근 가능 여부를 구분한다. CLI 계정·Release API 권한은 아직 확인할 수 없으며 우회나 토큰추출을 시도하지 않았다.
- 예정Release태그는 carrier-restore-2026-11-03이다. 기존11개파일에 새 GitHub 다운로드가이드와 평탄한 asset명용 RELEASE_SHA256SUMS를 추가해13개 업로드대상을 준비·로컬SHA검증했다. /workspace/release-transfer/2026-11-03의 release_asset_plan.json/RELEASE_NOTES.md/publish_release.py가 실제 존재한다. 스크립트는 CLI계정·비공개/Push권한·원격커밋·로컬해시를 확인한 뒤 새 draft에 업로드하고 실제재다운로드SHA 확인 후에만 게시한다. 기존Release/asset 덮어쓰기는 하지 않는다.
- 사용자에게 현재 실행환경의 허용목록에 api.github.com/uploads.github.com을 추가·적용하도록 요청했다. 적용 전 Release가 존재하거나 원격데이터 검증이 완료되었다고 기록하지 않는다. 실제생성 후 저장소·태그·asset크기/서버digest/재다운로드SHA를 새 release_transfer_result.json에 기록할 예정이다. 현재는 로컬원본 보존과 원격코드보관만 확인됐다.

[새 환경 다운로드·SHA·복원 명령](docs/github_release_restore_2026-11-03.md). 기존 복원ZIP 내부의 remote_push_completed=false는 패키지생성시점 기록으로 보존하며 현재 Git Push 결과와 구분한다. 모델 가중치·CLS cache·Validation 지표·threshold는 여전히 없고 Head/Test/RunPod는 실행하지 않았다.


## 2026-11-05 — Head-only 파인튜닝 전용 Git 브랜치 생성·인계

**상태: 별도 브랜치 생성 및 학습 인계 문서 추가. Head 코드 학습·실제 Test는 미수행.**

- 비공개 저장소 `wnsdn822/MyCarrier`의 기존 `codex/phase2-phase3-restore-20261103` 커밋 `a0eaaa12b59d0d20296c6738ac9e8a1b2d8de5cf`를 기준으로 `codex/head-only-finetuning-20261105` 브랜치를 분리한다. `main` 및 기존 브랜치는 보존한다.
- 기존 `docs/head_only_finetuning_plan.md` 및 Phase 1~3 구현을 상속하고, Codex 보고서 `docs/recovery_results_2026-11-05.md`와 `docs/phase4_head_only_handoff_2026-11-05.md`를 추가한다. `AGENTS.md`에는 프로젝트 진행 확인·고정 평가·원본 보존·영구 저장소 복원 규칙을 명시한다.
- 2026-11-05 Baseline Validation 결과는 첨부 Codex 보고서에서 옮긴 값이다: known Top-1 29/76(38.1579%), mAP 0.55237455, 식별 F1 0.36496350, FPIR 12/24=0.5, FNIR 51/76=0.67105263. 121 Proxy ID/625 사용 이미지, Train 73/Validation 24/Test 24 ID가 보고됐다. 이번 Git 작업에서 모델을 재실행하거나 신규 Head 가중치를 생성하지 않았다.
- 2026-11-05 Cloud의 원본 이미지·CLS 캐시·가중치·새 미커밋 코드 및 `recovery/` 관련 파일은 현재 Git 브랜치에 자동으로 복사되지 않는다. 최신 코드·데이터의 실제 복원 확인이 Head 학습 선행조건이다.
- 다음 작업: 최신 실행 자료 확인 → 공통 전처리/Validation 오류 점검 → frozen DINOv2 CLS 기반 Head 구현·학습 → Validation 비교 및 후보 Hard Negative 검수 → 설정 고정 후 Test.


## 2026-11-05 — Cloud 재개: 코드 복구와 기존 가중치 검증

- GitHub `codex/phase2-phase3-restore-20261103`의 `a0eaaa12b59d0d20296c6738ac9e8a1b2d8de5cf`를 확인하고 기존 작업 브랜치에 fast-forward했다. Phase 1/2/3 코드·보고서·테스트·기존 복원 도구를 가져왔으며 원격 Release 데이터 asset은 확인되지 않았다. 예비 실험 결과는 보존한다.
- Drive `캐리어사진` 루트 `1ahliT3jK5Zlo6y09JAUC4pXM9VfGnPoW`의174 ID·175세션에서850파일/401,271,709 bytes를 열거했다. 수량과 용량은 과거기록과 일치하지만 다운로드·원본 SHA 대조는 진행 중이며 데이터 복원 완료로 기록하지 않는다. 루트 MOV4개는850이미지복원에 포함하지 않는다.
- 기존 공식 DINOv2 revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`, weights SHA `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`를 재사용했다. 완전 checkpoint 로딩·동결·CPU 합성zero tensor forward에서 finite float32 CLS[1,768]을 확인했다. 실제 이미지 추론이나 Validation 측정 결과가 아니다.
- 기존268개와 복원자동화18개를 포함한286테스트 passed, 실패/error/skip0. 실제 JUnit과 smoke 증빙은 `/workspace/carrier-runs/recovery-2026-11-05/tests.xml`, `model-smoke.json`이다.
- AGENTS.md에 연속성·무결성·환경이관·독립백업규칙을 추가했다. 과거 protocol/contract/inventory pin을 완화하지 않는다. 수량·seed만으로 과거 고정분할을 복구했다고 주장하지 않으며 원문명령/검수CSV 복구를 조사 중이다. Test추론/평가·Head학습·유료GPU는 미실행이다.


## 2026-11-05 — 원본·기존 고정분할 복구 검증 및 Phase 3 Validation 완료

- Drive850파일/174ID·175세션/401,271,709bytes를 원래이름·원본바이트·0444로 복원했다. source manifest32ff…와초기제외CSV a49f… 전체SHA일치에 이어, Phase1 inventory e2ff…/contact_index cd18…/duplicate_candidates fb86…도 완전일치해850장전체의과거원본SHA를 인증했다.
- 원문기록의121ID승인·10제외·22MPOframe0·19사진관계·실물관계·Holdout5개를 적용했다. 실제632채택/10제외/208보류, 반복대표미사용7장후625장. 과거training_contract98fe…를정확복구했고 분할·Trainmanifest·ID순서·graph·관계NPZ5파일이원래SHA와일치한다. Train73ID378장/Validation24ID119장/Test24ID128장의기존고정분할을보존했다.
- 미채택8ID의AI초안설명과과거Audit생성시각/context는누락표시했다. 원래protocol51cd…/reviewinventoryfe9a…의완전복원으로기록하지않고, 새metadata protocol `84c78077213da01b7f7b23c9d715540a4c0aef4cf04368f5a2007031bf97c4d2`를고정했다. 사용자판정은새로만들지않았다. 상세구분/후속해시인증은 recovery/2026-11-05/identity-addendum.json과historical-partition-verification.json에있다.
- 기존DINOv2 revisionf9e44…/weightsd73036…를재사용해동결CPU4threads/batch8로Train+Validation497장CLS768 raw/L2캐시를생성했다. Test캐시행0. 실제Validationknown76장 Top1=38.15789474%, mAP=0.55237455; threshold=0.656487264606105, 식별P/R/F1=0.40983607/0.32894737/0.36496350, FPIR=0.50000000, FNIR=0.67105263. Validation에서만threshold선택; 독립Test/공항성능으로해석하지않는다.
- Python고유313개테스트와JS6개통과. 원래loader를Git용소형metadata사본으로다시검증해497장선택과계약검사가통과했고, 두캐시배열[497,768]finite를확인했다. 기존회전영상CSV/히스토그램/보고서와원본·가중치를보존했다. Test추론/평가·Head학습은0이다.
- AGENTS.md에연속성/독립백업규칙, scripts/에Drive재개·원본SHA검증·검수재연·checkpoint자동화를추가했다. recovery/2026-11-05에원본매핑·원래분할·실행계약·소형검수/지표·재개명령을보존해사라지는채팅ZIP의존을줄였다. 원격Push나새외부백업readback은미실행이며로컬checkpoint를외부백업완료로표시하지않는다.

[복구와실측보고서](docs/recovery_results_2026-11-05.md) / [복원자동화](docs/RECOVERY.md). 실제결과는 `/workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1`, 캐시는동일상위의phase3-cls-train-validation-v1이다. 이후에도사용자별도지시전Test/Head를실행하지않는다.


## 2026-11-05 — Phase 4 오류 분석 및 Head-only 실험 준비

- 사용자 요청으로 Head-only 학습을 허용하고 AGENTS.md를 갱신했다. Test 추론·평가는 계속 금지하며 유료 GPU/RunPod는 생성하지 않는다. 현재 장치는 CPU quota4코어·16GiB, CUDA/MPS 없음이다.
- Validation119장/Query100장의 원본·pixel SHA 및 기존1900 similarity를 점검했다. known오답47건·unknown오수락12건의 실제 이미지와 Gallery19장을 검토했다. 부분뷰 Gallery/시점 차이·유사 리브/손잡이·배경 혼동을 관찰했으며 crop의 단독 원인성을 입증하지 않았다. 정답/오답의 면적 보존 중앙값은 모두57.48%다. 기존 전처리를 유지하고497장CLS캐시를 재사용한다. 분석 보고서는 docs/phase4_error_analysis_2026-11-05.md다.
- 엄격한 cache/reference/dataset 검증 후 Baseline Top1/mAP/threshold/P/R/F1/FPIR/FNIR을 공통 평가기로 다시 계산해 모두 절대오차0을 확인했다. 실제86580480개 Backbone parameter를 동결한 Train8CLS gradient probe에서 Backbone 상태SHA 불변·grad없음, Head에만 유한한gradient/가중치update를 확인했다. 이 probe는 모델 비교 실험 결과가 아니다.
- 사전 고정 비교는 Linear768→128/MLP768→256→128 × SupCon/Triplet × seed42/43/44, 각100epochs/12steps, PK16×2, AdamW lr1e-3/wd1e-4, temp0.07/margin0.2다. Train378장만loss에 사용한다. Validation5epoch마다mAP→Top1→F1→낮은FPIR→빠른epoch로 checkpoint를 선택하고, 모델군은3seed 평균mAP로 선택한다. Threshold는 기존Validation선택규칙 그대로 모델별 산출한다. 아직 이 준비 기록만으로 학습 완료를 주장하지 않는다.
- GitHub 비공개 저장소와 remote 브랜치를 확인했다. Phase3 로컬874c908 복구 브랜치는 remote에 없으며, Drive의 원본 폴더는 접근 가능하나 확인한 복구ZIP 검색에서는 별도백업이 발견되지 않았다. 새 외부업로드/readback은 수행하지 않았다. 실제 확인 근거는 /workspace/carrier-runs/phase4-head-2026-11-05/remote-backup-status-before.json이다.


## 2026-11-05 — Phase 4 Head-only 학습 및 Validation 비교 완료

- Linear/MLP × SupCon/Triplet × seed42/43/44의 12개 실제 학습을 CPU4threads에서 완료했다. 각100epochs·12steps/epoch로 총14,400회 optimizer update를 실행했다. Train73ID·378장의 기존 normalized CLS만 loss에 넣고 Backbone parameter는 optimizer에 0개다. 일반 이미지 증강·AI 이미지·새 Backbone 추론·유료 GPU 생성은 없다.
- 원래 검수·Negative/uncertainty 마스킹 계약을 그대로 사용했다. SupCon은 불확실 쌍을 분모/Positive에서 제외하고, Triplet은 mining 전에 차단한다. 실제 Head gradient와 가중치 변경, 무효 batch의 gradient/optimizer/weight-decay skip, CLS detach와 Train-only 입력을 테스트했다. Python368개 및16개 subtest, 별도 Node 복원 recipe 검사가 통과했다.
- Validation mAP→Top1→F1→낮은 FPIR→이른 epoch로 checkpoint를 선택하고, 세 seed 평균mAP로 모델군을 정했다. 선택은 **Linear + SupCon, seed42, epoch55**다. 이 모델군의3seed 평균 Top1은 75.00%, 평균mAP 0.839265±0.018395(표본SD)다. Linear Triplet과의 평균mAP 차이0.00275는 seed변동보다 작아 일반적 손실함수 우열로 주장하지 않는다.
- 같은 Validation19개 Gallery ID·knownQuery76/unknownQuery24, 동일한 중앙crop/CLS/공통평가를 사용했다. Baseline→선택Head: Top1 38.1579%→78.9474%, mAP0.552375→0.858587, 식별P40.9836%→83.0769%, R32.8947%→71.0526%, F10.364964→0.765957, FPIR50%→20.8333%, FNIR67.1053%→28.9474%. 모델별threshold를 Validation에서만 선택했으며 최종값은 0.3986330161015996다. 이 수치는 Validation 모델선택/calibration 결과로 독립Test·공항실물 정확도가 아니다.
- Known Top1 정답29→60(34개선/3회귀), known정답수락25→54(29개선/기존손실0), unknown오수락12→5(8해소/1신규/4지속)다. 오류분석에서 손잡이·바퀴 근접뷰 Gallery와 시점차이, 비슷한 리브/손잡이·배경을 확인했다. crop의 단독 원인성을 입증하지 못해 전처리를 바꾸지 않았다. 향후 바꾸면 Baseline과캐시부터 새로 측정한다.
- Train에서 허용된 다른ID쌍의 Head cosine 기준 Top30 후보를 CSV/JSON·5개검수시트로 저장했다. 모두 unverified_candidate이며 사용자 검증 전 기존 라벨·관계 배열을 변경하지 않았다. Validation/Test는 후보 추출에 쓰지 않았다.
- 모든 저장checkpoint/state/지표/선택epoch/3seed 통계를 독립 검산했다. 선택safetensors를 다시 로딩해497개 Head출력과Validation지표를 재현했다. 원본·Phase2·기존Baseline·CLS·Backbone 가중치 등934개 보호파일 SHA는 전부 불변이다. 선택 가중치SHA는18549f53ec4de43eedf42f1f8df91458eaf2b9c9d2838fdf1af4d04c939754da다.
- Test 후보의 가중치·전처리·분할·평가규칙·threshold를 고정해 기술적 진입 준비를 마쳤으나, 사용자 지시에 따라 Test 추론/평가/특징추출은0으로 유지했다. GitHub상태는 조회했으며 Phase3복구와Phase4변경의 원격Push·새 외부백업업로드/readback은 하지 않았다. 기존Drive원본 접근은 가능하지만 새결과의 독립 백업은 미확인이다. 같은Cloud의 로컬checkpoint는 외부백업으로 기록하지 않는다.

[실제 학습 결과](docs/phase4_head_results_2026-11-05.md) · [실행/가중치 재로딩](docs/phase4_head_usage.md) · [오류 분석](docs/phase4_error_analysis_2026-11-05.md).
실제 실행은 `/workspace/carrier-runs/phase4-head-2026-11-05/study-v1`, 선택 가중치는 그 안의 `selected/head.safetensors`, 후보는 `/workspace/carrier-runs/phase4-head-2026-11-05/hard-negative-top30`이다. 작은설정·지표·해시·후보 사본은 `experiments/phase4-head-2026-11-05`에 보존하며, Head가중치/배열/검수사진은 Git밖의 실행폴더와 로컬checkpoint에 둔다. 다음Test는 별도지시 전 실행하지 않고, 선택모델·threshold의 독립백업확인도 남아 있다.

Phase 4 최종 보존 확인: 실측/코드 스냅샷 로컬커밋 b245c6f, 로컬 ZIP `/workspace/checkpoints/mycarrier-phase4-head-20261105.zip` 25,091,597bytes, SHA `55aa147a5139e75f844d2a2ceeda3cf2d68acf80ab8f6c9bafb80e25f9402c72`. Head가중치13개·기존CLS캐시3파일을 ZIP에서 readback해SHA일치를 확인했다. 별도 원격Head인수인계 문서브랜치 f15a653은 관찰했지만 이번학습 결과/가중치의 Push 또는 독립백업으로 간주하지 않는다. 외부백업검증은 계속false이며 Test는 보류한다.


## 2026-11-05 — Phase 3/4 작업 GitHub 반영 완료

사용자의 “지금 진행한 작업 git에 반영해” 요청으로 비공개 `wnsdn822/MyCarrier` 저장소의 `codex/phase4-head-20261105` 브랜치에 Phase3 복구/Baseline과 Phase4 Head 학습 코드·실험 설정·검수 및 지표 메타데이터·테스트·보고서를 Push했다. 최초 반영 HEAD `f8af60199b1a23f3ed4806c17a17351220e38e11`은 git ls-remote와 GitHub 연결 도구에서 모두 일치했다. 기존 브랜치·main을 덮어쓰거나 병합하지 않았다.

원본 이미지·DINOv2 및 Head 가중치·CLS 캐시·대형 ZIP은 Git 전송에 포함하지 않았다. 이 코드/메타데이터 Push 성공을 모델 가중치의 외부 백업 완료로 표시하지 않는다. 기존 상태 JSON은 각 기록 시점의 스냅샷으로 보존하고, 새 확인 결과는 experiments/phase4-head-2026-11-05/git-push-verification.json에 추가했다. Test 추론·평가는 계속 미실행이다.


## 2026-11-05 — 요청한 Head-only 브랜치로 Git 반영 정정 완료

사용자가 지정한 대상은 기존 `codex/head-only-finetuning-20261105`였고, 최초 Push한 `codex/phase4-head-20261105`에는 잘못 반영되어 있었다. 대상의 기존 f15a653 인수인계 이력과 실제 작업 260c10b를 merge commit `1ce069dbfe2646e4f24bfd848dee77357c7ab7f4`로 통합하고 해당 대상 브랜치의 원격 SHA 일치를 확인했다. 기존 AGENTS 지침, handoff 본문, 양쪽 projects.md 기록 및 Baseline 보고서를 보존했다. 통합문서 외 이전 작업379파일의 바이트·모드 동일성과 원본/가중치/캐시/기존결과934파일SHA 불변을 독립 확인했다.

대상 반영 검증 후 오반영한 `codex/phase4-head-20261105` 원격 브랜치를 예상 tip 260c10b 조건부 삭제했고 원격 부재를 확인했다. 같은 이름의 로컬 브랜치도 완전히 merge된 것을 확인한 뒤 정리했다. 작업 커밋은 요청한 대상 브랜치의 이력에 남아 있으며 main·원본·모델·실험 결과는 변경하지 않았다. 이후 작업은 `codex/head-only-finetuning-20261105`에서 이어간다. Test 미실행 및 가중치/CLS의 독립 외부 백업 미확인 상태는 그대로다. 자세한 확인은 experiments/phase4-head-2026-11-05/branch-retarget-verification.json에 남겼다.


## 2026-11-07 — Phase 5 고정 Head 최종 Test 완료

사용자의 최종 Test 요청으로 projects.md·Phase4 결과·test-candidate-lock.json을 먼저 확인했다. 선택 Head(Linear+SupCon, seed42, epoch55) 가중치·설정·Threshold, 후보 lock, Baseline Threshold의 5개 파일을 사용자 소유 비공유 Drive에 백업했다. ZIP 371,944bytes, Drive file `1aQeWvWlZ6l-mjNqlJNV6aJPt1w9g6Poz`, SHA `1bf2cb39027d59196e83f7861226b62bab8d21722db727deccc1adfe049281fd`. 실제 Drive raw fetch→별도 다운로드 후 ZIP SHA/CRC와 5파일 SHA readback 일치를 검증했다. 최초 복구 트리 전체 업로드는 자동 검토에서 범위/소유권 사유로 거절됐으며 업로드되지 않았다. 소유권/비공유를 확인하고 명시된 후보 파일만 포함한 백업으로 해결했다. 선택 후보 외부 백업과 모든 원본/Backbone/CLS/이미지 증거의 전체 외부 백업을 구분한다.

고정 Test24 ID·128장(Gallery19, known Query83, unknown5 ID·26)을 기존 전처리와 모델별 Validation Threshold로 **한 번** 평가했다. 기존 DINOv2 revision f9e44c8/weightSHA d73036b5, Head weightSHA18549f53, 기존 splitSHA358cbdb9, protocolSHA84c78077 및 공유6코드·기존CLS3파일·라이브러리/전처리 해시를 검증했다. CPU float32/4threads/배치8, 실제51.18초로 Test CLS128개를1회 추출해 두 모델이 공유했다. Backbone·Head 모두 동결, gradient0, 상태SHA불변. Head 재학습·Threshold 재조정·Test 모델 선택·augmentation·유료GPU는 수행하지 않았다.

- Baseline Test: Top-1 **38.55%(32/83)**, mAP **0.55120319**, Precision **40.74%**, Recall **26.51%**, F1 **0.32116788**, FPIR **57.69%(15/26)**, FNIR **73.49%(61/83)**. Threshold `0.656487264606105`.
- 선택 Head Test: Top-1 **79.52%(66/83)**, mAP **0.87389558**, Precision **68.49%**, Recall **60.24%**, F1 **0.64102564**, FPIR **50.00%(13/26)**, FNIR **39.76%(33/83)**. Threshold `0.3986330161015996`.
- Head known 정답 수락50·오식별 수락10·거절23, unknown오수락13·거절13. Head의 rank1정답66 중16개는 고정Threshold미달이다. Val→Test Top-1 78.95→79.52%, mAP0.8586→0.8739로 순위 개선은 유지됐지만 F1 0.7660→0.6410, FPIR20.83→50.00%로 수락/거절 일반화가 악화됐다. 현장 저오탐 운영 준비 완료로 해석하지 않는다.

실행 전 Python346개(새 고정Test 합성23개 포함) 통과. 별도 독립 검산에서 모델별 ranking109행·similarity2071행·지표와 잠긴Threshold·artifact18개·외부readback을 확인했고, 원본850·모델·기존실험·repo증거 **1,666개 파일 SHA가 전부 불변**이었다. 두 모델 중 어느 하나의 최종 오류85Query와 Gallery19장을 19시트(오류17+Gallery2)로 저장해 모두 시각 확인했다. 원본·라벨·분할·기존Phase4 lock/결과를 덮어쓰지 않았다.

결과는 `/workspace/carrier-runs/phase5-test-2026-11-07/test-v1`, 이미지 분석은 동폴더 `error-analysis-v1/index.html`, 가중치/NPZ/사진은 계속 Git밖에 있다. 코드·CSV·지표·해시·외부백업검증·독립검산·보존검증·onceledger의 작은사본은 `experiments/phase5-test-2026-11-07`에 저장했다. 원래 cache부모 `.locked-test-907c9757af4f280bfcbc5af8.json`과 완료marker를 보존하고 다음환경에도 복원한다. Test 배열/시각화의 별도 외부백업은 수행하지 않았다. 기존 사용자 미커밋 Phase4 문서변경은 손대지 않았다.

[최종 Test 보고서](docs/phase5_test_results_2026-11-07.md) · [이미지 오류 분석](docs/phase5_test_error_analysis_2026-11-07.md) · [복원/결과 재사용 절차](docs/phase5_test_usage.md). 다음은 다양한 unknown·같은 제품의 다른 실물·독립 촬영 자료로 별도 개발/평가를 설계하고, Train/Validation에서만 다중시점등록·전처리·거절규칙을 연구하는 것이다. Train Hard Negative30은 사용자 검증 전 후보 그대로다. 이번 Test를 보고 모델/Threshold를 바꾸거나 독립Test로 다시 보고하지 않는다. GitHub Push 확인은 후속 실제 원격SHA 기록을 따른다.

Phase 5 GitHub 반영 확인: 실험·보고서 commit `6664fbb057fe5974bd371ce7e310c2575f2addc2`를 기존 `codex/head-only-finetuning-20261105`에 Push했고, git ls-remote 및 GitHub connector의 branch SHA가 모두 일치했다. main은 변경하지 않았다. 원본/가중치/배열/사진은 Git에 추가하지 않았으며, 선택 후보 외부 백업은 별도 Drive readback 증빙을 따른다. 후속 상태 기록 커밋은 실측 결과를 바꾸지 않는다.


## 2026-11-18 — 확장 데이터셋 검수 시작 및 Drive 전수 목록 확인

이전 Cloud 디스크가 자동 공유되지 않는 새 실행 환경에서 기존 Head-only 브랜치를 fetch해 AGENTS.md·projects.md·Phase4/5 결과/코드를 확인했다. 기존 Git의 코드·프로토콜·실측 결과는 보존했고, 이전 원본/Backbone/CLS/로컬 체크포인트는 현재 디스크에 존재하지 않는다. 이 부재를 복원 완료로 표시하지 않는다. 이번 작업은 데이터 검수·v2 분할 제안·Mac 자원 점검 준비이며, 학습 코드/모델 가중치 변경·모델 추론·파인튜닝·유료 GPU 생성은 허용되지 않았다.

Drive 캐리어사진 루트의 C01~C517(C138 제외) 516개 폴더와 517개 세션 폴더, 총1033개 하위 목록을 직접 조회했다. 모든516ID가 비어 있지 않고 폴더별 목록이100개 제한에 도달한 경우는0이다. 실제 목록은 **2539장/780449685bytes**다. 기대할 신규 원본별 총파일 수가 별도로 제공되지 않았으므로, 모든 폴더 존재·현재 Drive 목록 전수 확인과 원래 업로드하려던 모든 사진의 완료는 구분한다.

기존850개는 DriveID/원래이름/크기/소속이 전부 metadata상 일치하고, 파일 추가1689개는 신규C176~517의342ID/1688장과 기존Test C37추가1장으로 구성된다. 기존ID폴더 사진은851장이다. 형식은JPG395/WebP1820/AVIF203/PNG89/HEIC32다. 전체바이트·디코딩·중복 검증을 위해 원본을 새 검수용 미러 `/workspace/datasets/carrier-audit-2026-11-18`로 다운로드 중이며, 이전850개SHA는 실제readback이 끝난 뒤에만 일치로 기록한다. 원본Drive는 수정하지 않았다.

기존Phase5 Test24개ID의 전체폴더를 예약한다. 평가128장/역사적폴더129장에 새C37파일을 더해 현재130장이고, C09/C10기존10장과 합쳐26ID/140장이 직접 예약된다. 실물예약의 기존기록은 C09/C10을 포함한총5개이고 나머지3개는미매핑촬영대기다. 이번사용자표현이총7개를뜻하는지는확인대기로남기며, 임의로새ID를연결하지않는다. v2는라벨승인·누출관계확인후별도안으로만제안하고 최종분할을생성하지않는다.

로컬Mac접속경로가없어 CPU/GPU/통합메모리/여유저장공간/MPS실측은아직미확인이다. `scripts/probe_local_mac.py`와자원이론비교문서를준비했고 Mac의실제Python실행JSON을요청했다. LinuxCloud검사를Mac검증으로대체하지않는다. 신규1689파일은모두승인대기이며, 시각검수에서도실물수·ID혼합을불확실하게보이는경우에는후보로만남긴다.

근거: `audits/2026-11-18/drive-files.json`, `direct-listings/`, `evaluation-reservation-denylist.json`, `new-file-review-required.csv`, [v2 분할안](docs/v2_split_proposal_2026-11-18.md), [로컬 자원 비교](docs/local_finetuning_feasibility_2026-11-18.md). 바이너리·시각검수완료시실제성공/실패/미검증수치를후속기록한다.

검수 중간 확인: 독립 사전 검토에서 예약139개 과거 hash pin/현재140장·26ID, 신규1689개 전부미승인·미분할, 기존개발97ID·497장 Train-only 제안, AVIF 단계별 호환성 및 LoRA/부분/전체학습 parameter·최소메모리 공식을 재검산했다. 기존코드/실험423파일SHA는모두불변이다. AVIF샘플은기존RGBreader디코딩에성공했지만 자동스캐너허용목록/고정Phase2구조게이트에는막혔다. 디코더실패로표시하지않고 기존코드는수정하지않았다. 실제Mac프로브는미수신이다. 현재기존스캐너커버리지는2336파일/2엔트리이상464ID, 예약제외후2196파일/438ID이나 이는메타데이터상한일뿐고유뷰·라벨검수를통과한학습규모가아니다.

사용자 후속 확인: 평가용 실제 캐리어는 **C09/C10 포함 총5개**로 확정했다. 총7개 가능성 확인대기는 해소했고 기존aux01~aux05 예약을 유지한다. 나머지3개에 대응하는 source ID/사진 매핑은 별도 근거가 없어 아직 미확인이다. 사용자는 현재Mac이 Mac Studio임을 확인했으나, Cloud에해당장비의SSH/VPN/portal/identity연결은없어 실제하드웨어·MPS측정은확인대기다.

Mac Studio 연결 설명 정정: 앱의 Codex Remote 호스트가 실제로 확인됐다. 앞선 Cloud SSH/VPN 부재 확인은 Codex Remote 미연결을 뜻하지 않는다. 현재Cloud에는 Remote 기록조회 도구만 있고 해당호스트로 새 명령을 보내거나 작업을 생성/이관하는 도구는 없어 Mac 실측을 아직실행하지못했다. Remote 작업에서 준비한 읽기전용프로브를 실행하는 경로를 문서화했다. 별도SSH설정을 새로요구하지 않는다.

사용자 후속 범위 변경: **7번 실제 Mac Studio 사양/MPS 점검은 이번 작업에서 제외**했다. 추가 연결·원격 실행 시도는 중단하고 8번 학습 방식별 자원 비교는 실측 없는 이론 추정으로 유지한다. Mac 실측 부재를 현재검수작업 미완료나 실패로 표시하지 않는다. 파인튜닝·학습코드/가중치변경 금지는계속유효하다.


## 2026-11-18 — 확장 데이터 전수 검수·v2 준비 결과

Drive목록2539장/516ID/780449685bytes를 모두별도읽기전용미러로수신했고52개배치readback에서누락/크기/복사실패0을확인했다. 실제전체2539장·모든프레임디코딩성공, 기존850장rawSHA850/850·pixelSHA850/850일치, 기존MPO22장frame0승인재사용, 검수전후원본SHA/mtime불변이다. raw/pixel완전중복은각각0이다. pHash≤6후보28쌍중cross-ID4쌍이며 기존C103/C98은정확한SHA에대한기존사용자판정confirmed_distinct/not_duplicate를유지했다. 신규cross후보C246/C268,C36/C381,C62/C432세쌍은실제이미지비교후에도미확정관계로남겼다.

신규1689개파일(신규342폴더1688+예약Test C37추가1)을모두frame0미리보기로시각검토하고일부확대사진을확인했다. 모든원본해상도검사나물리적동일성/AI미사용승인으로확대하지않는다. 다중가방배경C237/C179,콜라주,휴대폰UI,대상범위C331/C335등을검수표에기록했다. C491은단일캐리어두절반일수있어다중실물로확정하지않았다. C446/C447possible동일convertibleduffel및C291/C292제품/출처관계도확정하지않았다. AVIF203개는모두디코딩됐고, 제약은기존발견허용목록과고정Phase2계약이다. 기존코드는수정하지않았다.

평가예약은기존Test24ID전체130장과C09/C10 10장=26ID/140장이다. 사용자확인대로실물총5개예약을유지하고나머지3개sourceID매핑은미확인이다. 추가exact누출예약ID는0이다. 기존개발97ID·497사용이미지는SHA가일치하는Train-only재사용후보이며전체폴더509장을자동재채택하지않는다. 교차유사/출처/제품관계6성분은신규18ID·102장을검수대기로묶었다. 신규342ID·1688장에서이관계보류만뺀324ID·1586장도기술상한이지승인학습규모가아니다. 신규승인0/ID병합0/실제v2분할생성0이다. 이전eligibility-v1과실행소스를보존하고확장관계overlay를반영한eligibility-v2를최신으로썼다.

7번실제MacStudio점검은사용자지시로제외했다. 8번LoRA/마지막2·4block/전체학습비교는86.58MBackbone과98,432Head구조기반float32이론하한으로정리했다. 실제Macthroughput/peak-memory/MPS를측정한것으로기록하지않았다. 우선검토안은검수승인후작은rank4/8LoRA나마지막2block이며기존CLS로Backbone학습을대신할수없다. 실제파인튜닝·모델추론·학습코드변경·가중치업데이트·새Test평가·유료GPU생성은전부없다. 새검수/복사보호합성테스트13+4=17개가통과했고기존423파일SHA및projects원래prefix도불변이다.

결과: [검수/준비보고서](docs/dataset_audit_and_local_preparation_2026-11-18.md), [사용자검수CSV](audits/2026-11-18/user-review-queue.csv), [v2분할안](docs/v2_split_proposal_2026-11-18.md), [자원이론비교](docs/local_finetuning_feasibility_2026-11-18.md). 큰원본·516contactsheet·신규시각증거는Git밖의검수mirror/run폴더에있고작은증거/해시/CSV만Git에반영한다. 전체원본앨범의기대업로드파일명세는없어현재Drive목록전수확인과원래업로드의도완전성은구분한다. 다음은검수표의라벨·출처·관계와실물3개매핑확인후v2프로토콜을승인하는것이며, 실제학습은별도작업이다.

검수결과GitHub반영확인: payload commit `febf2b77cdc530a3b485e114c2a858fc6b83be16`를 기존 `codex/head-only-finetuning-20261105`에 Push했다. git ls-remote와GitHub connector branch조회SHA가모두일치했고main은d8f1ab5그대로다. 원본/가중치/배열/시트사진은Git에포함하지않았으며7번실측제외·실제학습미실행상태를보존했다. 후속상태기록커밋은과학적결과를변경하지않는다.


## 2026-11-18 — Proxy v2 데이터셋 확정·사용자 관계 정정

**상태: 별도 v2 고정 분할·로더·실제 미디어 검증 완료. 모델 학습·Threshold 튜닝·새 Test 추론 미실행. GitHub Push는 아래 후속 원격 검증 전까지 미확인이다.**

사용자 확인으로 C246/C268, C291/C292, C446/C447과 C36/C381, pastel7개 중앙 대상, TUMI5개 중앙 대상이 각각 서로 다른 실물임을 반영했다. 신규35쌍+과거C98/C103 1쌍이고 미해결 관계 질문0/기존32쌍 마스크해제다. 같은 배경 확인을 촬영자·판매자·원출처 독립성으로 확대하지 않았다. C435는 “흰색이없어 / 전부 같은 캐리어사진 / 케이스를 씌운것도 없어”라는 사용자 정정을 적용해 이전 흰색 별도 실물·커버 추정을 철회했다. 콜라주2장 제외는 유지하고7장만Train에복구했다. 기존시각검수원문은보존했다.

원본516ID·2539장에서 별도 Proxy v2 **416ID·1825장**을고정했다. **Train254ID·1254장 / Validation81ID·282장 / Test81ID·289장**이다. Train은기존개발97ID·497채택사진+신규157ID·757장이다. 두평가분할은모두신규ID이고 각각Known64/Unknown17이다. Validation G64/KQ158/UQ60, Test G64/KQ166/UQ59다. 기존Phase5Test24ID전체130장+C09/C10 10장=26ID·140장과그raw/pixel/source연결성분을v2전체에서차단했다. 실물총5개예약중나머지3개sourceID미매핑은그대로두었다.

기존A/B검수flag부재를전체대상뷰로간주한초안문제를추가시각검수에서발견해수정했다. 원래평가후보654장을전수실제열람·SHA검증해580적합/74부적합으로정리했다. 새검수명시적적합사진만평가에허용하고C190/C308반복뷰를보수적으로묶었다. 평가에2뷰가부족한C372/C413/C506,C392/C443/C490은ID전체제외했다. 원래배정·Known/Unknown상태는유지하고새평가사진으로재충원하지않았다. 최종평가571장모두실제검수true이며Gallery/Query는서로다른raw/pixel·viewgroup이다. 독립촬영세션이나전체인터넷원출처독립성을증명한것은아니다.

전체정산은1825사용+714미사용=2539다. 미사용은명시적제외381(예약140/과거미채택214/콜라주7/UI20),보류45(대상범위20/전경불명18/catalogue출처6/부품불명1),분할선택미사용288(평가뷰259/부족평가6ID21장/학습뷰부족5장/반복대표3장)이다. 추가검수탈락74장은이미포함되므로별도가산하지않는다. 원본은삭제/재인코딩하지않았다.

새v2_data는JPG/PNG/WebP/HEIC/AVIF를지원하며기존승인MPO frame0,raw/RGB SHA,예약/출처/ID/Unknown/실제GalleryQuery검수gate를확인한다. 기존학습·평가코드와전처리short256/center224를유지했다. Loader51+Builder19+Curation7=**77테스트passed**,선택1825장실제raw/대표RGB검증성공,전체원본2539SHA불변,다른경로Gitindex사본에서curation/builder동일lock재생성성공이다. 기존Phase4/5성능이나oldTestledger를새실험결과로재생성하지않았다.

CSV SHA `65a2b87652290a833deb242a6a386f98ec07ebb3328cab377c1d6bf9a159bf1c`, protocol `ca75f36df24e52e53bdb6dd1a4e69308602e302bc28de55d998d6d7d3b4d0a21`, **lock `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`**. [최종보고서](docs/v2_dataset_finalization_2026-11-18.md), [판정정정](docs/v2_dataset_review_remaining_2026-11-18.md), [고정manifest/증거](audits/2026-11-18/v2-finalization). 재개는보고서의명시적lockSHA로 `scripts/build_v2_dataset.py --verify`를실행한다. 기존lock은덮어쓰지않는다.

데이터준비후별도승인작업으로LoRA/부분Backbone구현에진입가능하다. 기존cachedCLS Head실행기는이미지기반Backbone학습runner가아니므로즉시실학습명령을실행할준비완료로표시하지않는다. 공식가중치복원/SHA·이미지sampler·gradient/동결검증·실행장치메모리점검이필요하다. 이번Mac실측은기존사용자제외범위를유지했고유료GPU생성/학습/Threshold/새Test모델추론은없다. Git은작은metadata보관이며새로운독립원본·모델백업완료를주장하지않는다.

후속 GitHub 반영 확인: payload commit `25b6b8c595bb51c10a9c8efa093b24dcb513d9b1`를 기존 `codex/head-only-finetuning-20261105`에 정상 Push했고 `git ls-remote`의 원격 SHA와 일치했다. main은 `d8f1ab535ed50ae4fccfb22a8b114756cf7f9bb4`로 불변이다. 원본·모델·시트는 업로드하지 않았다. `git-push-verification.json`과 completion의 실제 원격 상태를 후속 기록으로 보존하며, 데이터 lock·코드·분할은 그대로다.


## 2026-11-18 — Phase 7 Mac Studio 로컬 파인튜닝·v2 Validation 비교

**상태: v2 무결성·로컬 환경 점검, Head-only 재학습, 이미지 LoRA·마지막2개 블록 구현/실제 학습, 공통 Validation 비교와 로컬 모델 보존 완료. GitHub 원격 확인은 후속 영수증을 따른다.**

고정 Lock `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`와 모든 연결 근거를 확인했다. 별도 mirror의1,825장 raw 크기/SHA·대표RGB pixel SHA를 학습 전후 전수검증했다. Train254ID·1,254장 / Validation81ID·282장 / 새Test81ID·289장을 유지했다. 기존Phase5Test의 모든 ID·연결성분과 C09/C10은 제외했다. 새Test는 무결성만 검사했고 모델 추론·학습·선택에는 쓰지 않았다. 실물총5개 예약을 유지하되 나머지3개 source ID 미매핑을 임의로 해소하지 않았다. 원본·확정Lock·기존실험은 변경하지 않았다.

Mac Studio M1 Max·32GiB·macOS26.5.1에서 MPS 실제 forward/backward를 확인했다. 별도venv의 torch2.8.0/transformers4.57.1/Pillow12.3.0/pillow-heif1.8.1을 썼다. 공식base revision f9e44c8, weightSHA d73036b5를 확인해 재사용했다. 유료GPU는 사용하지 않았다. 작은cached Head는CPU, CLS추출/이미지학습은MPS다.

seed42·Linear128·maskedSupCon·P4K2·매epoch Train전수coverage·고정256/224전처리·증강없음을 사전고정했다. Head100epoch(lr1e-3) 후 그 선택Head에서 이미지LoRA QKV rank4/alpha4 5epoch(lr1e-4), 마지막2블록+최종norm 5epoch(lr1e-5)를 각각 시작했다. 마지막방식은 앞10블록no_grad이며 기존CLS로Backbone학습을 대신하지 않았다. 두이미지모델probe와본학습모두 관측swap증가0/자원중단0이다.

| 모델 | Top-1 | mAP | identity F1 | FPIR | FNIR | 실행(s) | 관측MPS driver(GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen |39.87%|0.5230|0.3360|96.67%|60.76%|69.31|1.417(종료snapshot)|
| Head-only |81.01%|0.8693|0.7197|41.67%|28.48%|39.76|CPU|
| LoRA |79.75%|0.8721|0.7233|45.00%|27.22%|592.31|2.449(학습표본최대)|
| Last2 |86.08%|0.9031|0.7926|38.33%|18.99%|473.41|1.451(학습표본최대)|

checkpoint와threshold는 같은Validation에서만 선택했다. Head epoch100, LoRA/Last2 epoch3가 선택됐다. 실행구간은 사전이미지검증 뒤 모델준비/학습/Validation/복원을 포함하며 순수epoch학습합은37.95/492.38/376.39초다. RSS와MPS driver를합산하지않는다. Last2가이번실험에서가장나았지만, FPIR≤5%에서FNIR48.73%가남는다. 단일seed·상이한예산·Validation선택·Proxy라벨의한계가있고 공항/독립Test/실물5개성능으로보고하지않는다.

자동테스트182개통과. 실제3모델을새인스턴스에복원해Validation218Query의예측ID·점수·고정threshold지표완전일치(score오차0)를확인했다. 고정Val282/218목록·전체벡터로Top1/mAP와수동TP/FP/FN/TN/F1/FPIR/FNIR·모든threshold를독립검산했다. 보존스크립트의상대경로오류는가중치변경없이수정하고회귀테스트후새preservation-v2에서검증했다.

모든epoch결과는 `carrier-runs/phase7-local-2026-11-18`에, 선택모델3개/base/cache/Val벡터/결과묶음은 `checkpoints/mycarrier-phase7-local-20261118-selected-v1.zip`에보존했다. ZIP493,299,331bytes, SHA `014d1d00cb71a4af6e97bc8343ad4227a63d97037df72b8446036349afeb3360`; CRC및366파일SHA readback일치다. 같은Mac내부SSD사본이며독립외부모델백업완료는아니다. Git에는코드·작은지표·hash만넣고원본/가중치/NPZ/ZIP은넣지않는다.

[최종보고서](docs/phase7_local_finetuning_2026-11-18.md) · [비교CSV](experiments/phase7-local-2026-11-18/comparison/comparison.csv) · [threshold곡선](experiments/phase7-local-2026-11-18/comparison/validation-tradeoff.svg) · [모델보존영수증](experiments/phase7-local-2026-11-18/preservation-v2/model-preservation.json). 다음은독립외부모델백업·실물3개매핑·다중seed/별도촬영검증이다. 새Test를별도승인없이실행하거나이번결과로수정하지않는다.

Phase 7 GitHub 반영 확인: 비공개 저장소의 기존 `codex/head-only-finetuning-20261105`에 payload commit `6fa47e4d736b60b1d9a978524842ef6bd9ae3355`를 Push했고 GitHub connector의 원격 branch SHA가 일치했다. main은 `d8f1ab535ed50ae4fccfb22a8b114756cf7f9bb4`로 불변이다. 최초 자동 검토 거절은 저장소 private/admin/push 권한 확인과 상세 복원 메타데이터68개 제외로 해소했다. 코드와 요약 증빙만 전송했고 원본·모델·NPZ·ZIP·상세 Drive 영수증은 전송하지 않았다. 독립 외부 모델 백업은 계속 미실행이다. 후속 영수증 커밋은 실측 결과를 바꾸지 않는다.

## 2026-11-18 — Phase 8 반복 학습·오탐 검증 착수 기록

착수 후 고정 Lock과 Phase 7 산출물477개 SHA, 현재 Train1,254장·Validation282장 raw/pixel을 확인했다. v2 Test 이미지와 실물 평가 자료는 열지 않았다. 사전 조건을 별도 JSON으로 고정하고, seed43/44마다 새 Head에서 Last2·LoRA를 시작하는 동일 2단계 반복을 진행한다. Head43/44 학습·fresh 복원이 끝났고 Last2 반복을 실행 중이다. 이미지 학습은 Mac Studio MPS, 작은 cached Head는 기존 CPU 조건을 유지한다. 구체 명령·완료 marker는 `experiments/phase8-local-2026-11-18`와 `carrier-runs/phase8-local-2026-11-18`에 남긴다. 결과·안정성·백업의 최종 상태는 아래 후속 완료 기록으로 구분한다.

### Phase 8 최종 결과 — 반복·오탐 분석·외부 모델 백업 완료

Head-only·LoRA·Last2 각각 seed42/43/44 총9개를 같은 v2 Validation282장(G64/KQ158/UQ60)에서 비교했다. 새6개는 대응 seed Head에서 시작하는 동일2단계 반복이며, 예산은 Head100 epoch, 이미지 모델5 epoch로 유지했다. Mac Studio M1 Max·32GiB에서 이미지 학습은MPS, 작은 CLS Head는기존CPU 조건이다. 유료GPU·두Test·실물평가 자료를 학습/선택에 사용하지 않았고 원본·고정Lock·기존모델/결과도 그대로다. 현재 Train/Validation1,536장의 학습 전후 raw/pixel·모든근거 hash와 Phase7 산출물477개SHA·기존ZIP 불변을 확인했다. 실물5개 예약 중3개source ID 미매핑 상태는 유지한다.

아래는 seed3개 평균±표본SD이며, F1/FPIR/FNIR은 mAP로 선택된 각모델의 Validation F1 최적 score threshold 값이다.

| 모델 | Top-1 | mAP | F1 | FPIR | FNIR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head-only |79.11±1.90%|0.8599±0.0103|0.7125±0.0100|33.89±6.74%|32.49±3.60%|
| LoRA |79.75±0.00%|0.8690±0.0053|0.7221±0.0021|33.33±17.40%|31.43±7.31%|
| Last2 |85.23±1.46%|0.9015±0.0070|0.7760±0.0186|40.00±10.93%|21.94±5.67%|

Last2의 순위 이득은 세 seed 모두 관찰됐다. 그러나 선택 epoch는3/4/5로 갈렸고 seed42/43의 마지막 epoch mAP는 최적점보다3.15/3.33%p 낮았다. 손실 감소만으로 안정성·수렴을 주장하지 않는다. LoRA도 Top-1은 같지만 F1 threshold의 FPIR 편차가 커 검색과 거절 안정성을 구분했다.

Last2의 full218 Query에서 FPIR5% 상한 FNIR 평균은 score47.89%→score+margin46.41%, 10%는44.73→42.62%였다. 하지만 source-group Query5fold OOF에서5% margin FNIR은 세 seed 모두 악화했고 평균 FPIR7.22%·FNIR50.84%였다(score5.56%·49.37%). 모델이 전체Validation에서 선택된 OOF는 독립Test가 아니며 안정적인margin개선은 확인하지 못했다.

2장Gallery는 query 중 rawSHA 순으로1장/ID를 등록에 추가하고 해당사진을 query에서 제외한 별도overlay다. 기존Lock/역할은 수정하지 않았다. 같은 Known94·Unknown60 코호트에서 single/mean2를 비교하면 Last2 score-only FNIR은5%상한49.29→39.01%,10%상한46.81→34.04%였고3/3seed에서좋아졌다. 실제FPIR이동일한것은아니며상한제약비교다. OOF도FNIR방향은같지만목표FPIR초과사례가남아독립평가/운영보장으로확대하지않는다. 원래Known158메인지표와직접비교하지않는다.

사전등록SHA `d6e6d6fd6d7aa704573d15c9b20c4a74c1c34ccfe9c3bc52d065be3f25efc676`의 평균FNIR@5%(margin)·동률규칙과medianseed기준으로 개발대표는 **기존Last2 seed42 epoch3**다. weightSHA `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`, 후보LockSHA `597f29a3ae1a09f0ae3f1c9538e4fbcc0fcec0a0cec6212e5ec5b3d8cafae3ad`. 개발OP5는score≥0.6435996740857666 AND gap≥0.1433929691866459, OP10은score≥0.6847915755461291 AND gap≥0.07091720533240287다. production_recommended=false이며이margin값을실사용추천으로보고하지않는다.

자동테스트281개통과, 새6모델fresh복원에서Val218 Query의ID/score/고정threshold지표일치. 전체9개 이력·budget·대응Head·checkpoint/NPZ SHA·canonical282·metric를교차검산했다. 새로운모델ZIP327,471,180bytes/SHA `112013340f8d70e57a1382dc7de1fd3ddb639254387ac485b059a5aca66c5f7b`, 내부95파일CRC/SHA검증완료다.

외부모델백업도완료했다. 사용자소유비공유Drive폴더 `1ViLHOuDy5tOtnw1_nau2XxQmDfI2jcGP`에기존Phase7 ZIP(493,299,331bytes/SHA014d1d00…3360)과새Phase8 ZIP을64MiB13조각+index2개로보존했다. 모두원격raw재다운로드·재조립SHA·CRC·내부461파일SHA일치, 원격15파일private/owner-only재확인이다. base/seed42는Phase7세트, 새6개와운영점·overlay는Phase8세트가함께필요하다. 원본이미지·인증정보·공유변경은없고원ZIP둘도불변이다. 전체원본/모든epoch의독립외부백업을주장하지않는다.

[최종보고서](docs/phase8_last2_validation_2026-11-18.md) · [seed통계](experiments/phase8-local-2026-11-18/stability-v1/family-statistics.csv) · [운영점비교](experiments/phase8-local-2026-11-18/operating-summary-v1/family-operating-summary.csv) · [개발후보Lock](experiments/phase8-local-2026-11-18/development-candidate-lock.json) · [전체외부모델백업](experiments/phase8-local-2026-11-18/external-backup/all-selected-models-external-backup-verified.json). 다음은margin채택보류·score-only대조군유지,별도등록2장/독립촬영/다양한Unknown평가설계와실물3개매핑이다. 두Test는계속별도승인전사용하지않는다. GitHub반영상태는후속실제원격SHA확인을따른다.

Phase 8 GitHub 반영 확인: payload commit `31d856fbf84b76cc6762705a6e010d2838506052`를 기존 비공개 `codex/head-only-finetuning-20261105`에 Push했고, GitHub connector의 branch SHA가 일치했다. main은 `d8f1ab535ed50ae4fccfb22a8b114756cf7f9bb4`로 불변이다. 코드·요약 결과·후보/백업 SHA만 Git에 반영했고 원본·모델 바이너리·NPZ·ZIP·조각은 전송하지 않았다. 선택9모델의 외부 Drive readback 검증은 별도 영수증을 따른다. 후속 영수증 커밋은 실측 결과를 변경하지 않는다.


## 2026-11-18 — Phase 9 다중 등록·미등록 거절 검증 및 독립 평가 준비

**고정 Last2 seed42·epoch3의 검증된 복원 Validation 임베딩으로 1장/2장 등록을 동일 Known94·Unknown60에서 재계산했다. 추가 학습·새 모델 추론·독립 Test는 실행하지 않았다.** 모델SHA `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`, NPZ SHA `18df68cf87a8d57f8aa8348588568fe6f752eb4baf5e096f93756f56eafdfeac`, 기존 v2 Lock `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`를 확인했다. 원본·기존 모델/결과·Lock은 보존하고 두 Test와 실물 예약5개는 사용하지 않았다. 실물3개 source ID 미매핑과 전체5개 제외 입증 한계는 유지한다. 유료 GPU는 사용하지 않았다.

Phase 8의 점수와 무관한 rawSHA 등록 overlay를 유지하고 promoted 사진·반복 view를 양쪽 Query에서 제외했다. ID64개, 등록사진64/128장, 같은 Query cohort SHA `cc392d2233636634442b1502a539140df905a0fafd288edb9c0a96bf80eac751`다. 남은 Known은50 ID이고14 Gallery ID는 잔여Known Query가 없다. 원래Known158 결과와 축소Known94 차이를 Gallery 효과로 해석하지 않는다.

| 등록 | Top-1 | mAP | FPIR5% F1 / FNIR | FPIR10% F1 / FNIR |
| --- | ---: | ---: | ---: | ---: |
| 1장 |85.11%|0.893662|0.662069 / 48.94%|0.675325 / 44.68%|
| 2장 평균 |87.23%|0.906669|0.756410 / 37.23%|0.760736 / 34.04%|

Score-only가 주 기준이다. 각Gallery에 같은 FPIR 제약/최소FNIR·동률규칙으로 별도threshold를 맞췄고 두 방식의 실제FPIR은5/10%로같다. 따라서2장등록의FNIR11.70/10.64%p 이득은 관찰됐지만 **미등록오수락감소는관찰되지않았다**. 기존 Phase8 seed42 결과와 일치한 동일Validation 재계산이며 새 독립 증거가 아니다.

Unknown은60장·17 Proxy ID·16 leakage group이다. cap5/10에서 양쪽수락은3/6건으로같지만 기존오수락1/2건을거절하는대신새1/2건이생겼다. Unknown25/60의Top1 Gallery ID가달라졌고 mean2오수락은C222에집중됐다(5%3/4장,10%4/4장). macro값·점수분포·sourcegroup별값을별도로보존했고실물/색/브랜드/촬영자다양성을검증했다고하지않는다.

같은 sourcegroup5fold QueryOOF에서score-only FPIR5%의실제FPIR은둘다6.67%,FNIR50.00→39.36%였다. 10%는FPIR8.33→10.00%,FNIR46.81→35.11%다. 전체Validation에서checkpoint를선택했으므로OOF도독립Test가아니다. mean2 Margin대조는개발FNIR을소폭낮췄지만OOF FPIR11.67/16.67%로목표를초과해채택하지않았다. singlethreshold를mean2에그대로이전하면FPIR8.33/15.00%여서threshold복사를금지했다.

다음독립검증후보는기존Last2seed42epoch3+2장normalizedmean+Score-only다. 개발threshold5% `0.7254211227258719`,10% `0.7070059653125683`; production_recommended=false/independent_test_completed=false다. 등록정책LockSHA `397a909a41d71bdf4c347f033d27a9b1796090a6a218c590d84480eed96499ba`, 후속분석계획SHA `9b9a3a9d733061510dc0a87ae628e56765c0bcc311045dc3c610571c622787db`에묶었다. Phase8 결과를알고작성한계획을새독립사전등록이라고하지않는다.

독립평가프로토콜·수집양식·metadata-only gate와알려진보호registry를구현했다. sourceID516/sourcecomponent524/raw·pixel각1965/view1943 제외목록과검증된전처리설정은준비했으나신규사진0장·실물3미매핑·physicalcoverage미완료로실제gate는blocked다. gate통과도추론승인이아니다. 독립촬영자료확보/실물매핑/새Calibration·sealedEvaluation설계가다음단계다.

자동테스트200개통과. 합성테스트외에실제벡터의cosine·ID순위·reciprocalrank mAP·이벤트수·Score-only전threshold선택을별도구현으로검산했고,Phase8의세Gallery모드저장값과재계산이일치했다. 이미지0/새추론0/학습0으로수행했으며실물·독립Test성능을검증한것으로표시하지않는다. 이전selectedmodel외부백업은그대로이며새모델백업을만들지않았다. GitHub반영은후속원격SHA확인기록을따른다.

[최종보고서](docs/phase9_multigallery_validation_2026-11-18.md) · [독립평가프로토콜](docs/phase9_independent_evaluation_protocol.md) · [운영점](experiments/phase9-multigallery-2026-11-18/results-v1/operating-points.csv) · [등록정책Lock](experiments/phase9-multigallery-2026-11-18/development-registration-policy-lock.json) · [준비상태](experiments/phase9-multigallery-2026-11-18/independent-preparation/operational-readiness.json). 재현명령은보고서와execution-commands.json을따르며,기존출력을덮어쓰지않고새경로를사용한다.

Phase9 보존 최종검증: 기존2,073파일SHA일치,AGENTS.md/projects.md/.gitignore원래본문prefix보존,보호파일누락/변경0건이다. raw이미지는이번에다시읽지않았으며과거raw/pixel검증과이번metadata/복원벡터검증을구분한다.

Phase 9 GitHub 반영 확인: payload `55284a9e80d54e510189965e9c20274c4676d5f4`를 기존 비공개 `codex/head-only-finetuning-20261105`에 Push하고 GitHub connector 원격 SHA 일치를 확인했다. main은 `d8f1ab535ed50ae4fccfb22a8b114756cf7f9bb4`로 불변이다. 코드·작은 결과·프로토콜47파일(기존 문서 포함1,040,371bytes)을 전송했고 원본·모델·NPZ·ZIP은 제외했다. 후속 영수증 커밋은 실험 수치를 변경하지 않는다.


## 2026-11-18 — Phase 10 v2 Test 최종 평가 사전 봉인

새 사용자 요청으로 고정Last2seed42epoch3의v2Test81ID289장최종추론1회를승인받았다. 기존Phase5Test/모델가중치/v2Lock을보존하며모델학습·Testthreshold재조정·Gallery정책사후변경은금지한다. 실제Test점수확인전JSON을고정했다. 최종protocolSHA `d9a3379413bd5b17f3689cf6aa49ddb0422d0c63fdbe7d915de4900bd959f54a`, modelSHA `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`, v2LockSHA `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`다.

원래Test G64/K166/U59에서점수와무관한같은minrawSHA overlay를구성했다. 주비교는동일K102/U59,Gallery64ID(64/128사진)이고잔여Known0인12ID는Gallery유지/지표제외사유기록이다. Validation Score-only threshold를1장5/10% `0.7094194513137506`/`0.6890006260622897`,2장 `0.7254211227258719`/`0.7070059653125683`로고정했다. Test에서목표를넘어도조정하지않는다.

최종자동테스트251개통과,Test289장raw/pixel검증성공이다. 동시이벤트생성회귀에서발견한오류는Test추론전에고쳤고구준비JSON도보존했다. Validation복원/고정수락판단검증후dualguard로각Test사진1회만추론한다. 실행중단시누락행재추론을금지하고전체저장벡터에한해SHA/coverage검증분석만허용한다. ProxyTest와독립실물/공항성능은구분하고실물3미매핑한계도유지한다. 아직Test결과완료를주장하지않으며아래후속기록을따른다.

[사전프로토콜](docs/phase10_v2_test_protocol_2026-11-18.md) · [최종봉인JSON](experiments/phase10-v2-test-2026-11-18/sealed-v2/evaluation-protocol.json) · [사전테스트](experiments/phase10-v2-test-2026-11-18/pretest-final-tests.xml)


### Phase 10 최종 결과 — v2 Proxy Test 1회 완료

봉인된protocol/모델/Validationthreshold로MacStudio MPS(batch8,float32)에서289장각1회추론했다. 37shard와전체289×128벡터를보존했고dualguard·완료marker를남겼다. 모델전후상태SHA `e36719f95d8ea80207e377f568510fe2ddf44a66bcbd824aa8c55897976430d0`일치,학습0/추가튜닝0/기존Phase5Test사용0/유료GPU0이다. 실행구간12.10초,관측MPSdriver최대1.424GiB/RSS최대.948GiB,관측swap증가0이다. 사전Validation282복원은벡터·두등록방식의고정수락판단이오차0으로일치했다.

동일Known102/Unknown59(G64ID)주비교결과:

| 등록 | Top-1 | mAP | 5%목표 F1 / 실제FPIR / FNIR | 10%목표 F1 / 실제FPIR / FNIR |
| --- | ---: | ---: | ---: | ---: |
| 1장 |77.45%|0.859252|0.602564 / 3.39% / 53.92%|0.634146 / 5.08% / 49.02%|
| 2장평균 |90.20%|0.948529|0.750000 / 3.39% / 38.24%|0.800000 / 3.39% / 31.37%|

두방식모두5/10%목표를충족했다. FNIR감소는15.69/17.65%p다. pairedKnown은5%20구제/4손실(순+16),10%24구제/6손실(순+18)이고Unknown은5%2→2,10%3→2(기존1거절/새오수락0)다. 2장등록이모든Query를개선한것은아니며오탐감소는10%운영점한건이다. Unknown59장17ProxyID/17알려진sourcegroup의관측수치이며미래FPIR/독립실물/공항성능보장이아니다. Test결과로10%운영점을사후선택하거나threshold를바꾸지않았다.

남는Unknown오수락은C262/C489,2장Known오인식은C390→C425다. C210의1장10%오수락이2장에서거절됐다. 2장Known거절38/31건중C503은5/4건이다. 사전정한sourceID/path순서의9사례/고유사진28장을표시용검토했으며추가모델호출0이다. 추가등록이정면/세운뷰를보완하는예와실패예를기록했고,C217의Query/추가등록구도·배경이매우유사해별도viewgroup만으로독립촬영을주장하지않았다. 임의제외/보충/라벨변경/원인성확정은없다.

원래Test는81ID289장이다. 두번째등록으로Known이남지않는12ID는Gallery에유지하고주Known지표에포함되지않는사유를기록했다.원래Known166 context와Known102차이를등록효과로계산하지않았다. v2Lock과그false필드는당시상태로보존했으며**현재v2Test는사용완료**다. guard/완료marker가현재상태이며재추론·정책변경·후속튜닝에사용하지않는다. 실물5개예약/3미매핑의기계적전체제외한계도유지했다.

최종자동테스트262개통과(추론전251개+사례검토회귀포함). 별도검증자가저장shard→전체NPZ완전일치,두guard,코드13pin·모델·Lock·결과SHA,별도cosine/수락mask/이벤트수와paired변화를검산했다. 기존2118파일SHA/원래문서3개본문prefix가보존됐고Test289rawSHA추론후일치다. rawpixel도사전검증했다. 새결과ZIP은1,301,305bytes/SHA `2f85c350284ac2f2205cdaa57789ff80c0e6c2e50f476f18221e0bfbaf3697d2`,CRC/내부94파일SHA일치(96entries)다. 새임시경로에풀고새프로세스에서저장벡터만으로전체결과일치도확인했다. 사진/모델은ZIP에포함하지않았고로컬보존이며새외부결과백업완료는아니다. 기존모델외부백업은그대로다.

다음은이미Phase9에서선정한2장등록+Score-only를로컬서비스prototype으로구현하고,등록품질/거절표현/모델·Gallery버전저장/검색API/batch1지연·동시요청·복원검증을진행하는것이다. 실물3개매핑과새독립촬영/Unknown평가를분리하고cosinescore를정답확률로표시하지않는다. 서비스운영점은Test결과에맞춰고르지않는다.

[최종보고서](docs/phase10_v2_test_results_2026-11-18.md) · [고정운영점](experiments/phase10-v2-test-2026-11-18/results-v1/metrics.csv) · [별도결과검산](experiments/phase10-v2-test-2026-11-18/independent-result-verification.json) · [완료marker](experiments/phase10-v2-test-2026-11-18/test-inference-completed.json) · [로컬보존](experiments/phase10-v2-test-2026-11-18/local-result-preservation.json). 이후검증은저장결과만읽는다. GitHub최종결과반영은후속실제원격SHA확인을따른다.

Phase10 GitHub 최종반영 확인: 사전봉인 `cdc9e49f5d6f51e206248cdc1908ec7ab6a8732e` 뒤 실제1회추론을실행했고, 결과payload `85de074f08b2dd7cce2e269ef1cb62a44b997883`를기존비공개브랜치에Push해connector원격SHA일치를확인했다. main은 `d8f1ab535ed50ae4fccfb22a8b114756cf7f9bb4`로불변이다. 코드/작은지표/프로토콜/guard/검증만반영했고사진·모델·NPZ·ZIP은제외했다. 후속영수증커밋은과학적조건/수치를바꾸지않는다.

## 2026-11-18 — Phase 11 캐리어 2장 등록·검색 로컬 서비스

사용자 지정 `hjune33/MyCarrier`의 실제 main `71b5cf1fe04af1a483339e57b42ef35b416b7ed2`를 확인했다. 기존 앱은 FastAPI·SQLite·단일 HTML이고 ResNet18 512차원 placeholder를 쓰고 있었다. 별도 `codex/phase11-carrier-service`에서 고정 Last2 128차원 모델로 연결했다. 연구 저장소는 기존 브랜치와 별도 `services/carrier_service`를 사용하고 기존 학습/평가 실행기를 수정하지 않았다. 원격 반영 완료는 아래 후속 실제 SHA 기록을 따른다.

구현은 사진 정확히2장·사용자 다른각도 확인·raw/pixel 중복/보호 검사→이미지별unit128→normalizedmean prototype 저장, cosine Top1 검색, 등록/목록/상세/개별삭제, 모델·전처리·Gallery revision/검색 판단 저장이다. 기존512차원 등록은 보존하되 검색에서 제외한다. 개발용 Score-only threshold는 fpir5 `0.7254211227258719`(기본), fpir10 `0.7070059653125683`으로고정했다. Margin/추가학습/Test결과튜닝은없다. cosine은확률이아니며원래Validation G64/K94/U60의목표FPIR을현재Gallery에보장하지않는다. 알림은수락+지정target일치+현재모델/Gallery유효할때만권장하며실제push는항상false다.

MacStudio M1Max32GiB·로컬MPS·float32·batch1로실행했다. `.venv-service`를분리해기존학습환경은변경하지않았다. 점수전고른Train C01/C03의서로다른사진각2장등록/각1장검색,Gallery상대미등록Train C04사진1장으로기능을확인했다. C01/C03은기대한ID와cosine0.843746/0.937838, C04는0.663925로거절됐다. **Train재사용기능확인일뿐새독립정확도검증이아니다.** 두Test·실물평가사진은사용하지않았고학습/유료GPU도0이다. 보호metadata raw/pixel각572해시를반려하며변형사진·실물3미매핑의한계는유지한다.

warm20회단일사진모델forward 중앙30.79ms/p95 32.08ms,전처리42.06/43.09ms,전체HTTP171.05/175.24ms였다. 동시4요청·총8건은8건모두유효,HTTP중앙354.11/p95 474.03ms/최대506.58ms였다. GPU구간은직렬화하며큰Gallery·영상·원격통신측정으로확대하지않는다. 실제서버종료/새프로세스에서모델metadata·prototypeSHA·Galleryversion과두검색판단이정확히복원됐고cosine오차0이다. 삭제후과거알림은stale/권장false,재등록은새ID/새Galleryversion이다. 사진1장·중복2장·각도미확인·손상사진·confidence위조는실제HTTP422로거절했다.

자동테스트208개통과/실패·skip0. 모델pin/이미지/판정/저장·migration·경합·checksum·모델변경후알림차단/API/UI로직을검사했다. 실제브라우저는화면/등록목록연결까지확인했고파일선택·재접속도구의장시간응답실패로화면제출전체흐름은미검증이다. 실제사진API흐름과분리해보고한다. 항공편실외부연동·인증/사용자권한격리·실제휴대폰QA·운영배포·실제push도미검증/미구현이다. 영상탐지·추적은확장하지않았다.

modelSHA `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`,modelstateSHA `e36719f95d8ea80207e377f568510fe2ddf44a66bcbd824aa8c55897976430d0`,v2Lock `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`,정책SHA `397a909a41d71bdf4c347f033d27a9b1796090a6a218c590d84480eed96499ba`를고정했다. 기존파일보존검증은preservation-verified.json,새코드·작은결과SHA는artifact-manifest.json을따른다. 원본·모델·DB·사진·prototype원문은Git밖에둔다. 기존모델외부백업은보존하고새모델/DB외부백업완료를주장하지않는다.

[상세보고서](docs/phase11_carrier_service_2026-11-18.md) · [실제MPS측정](experiments/phase11-service-2026-11-18/runtime-initial.json) · [재시작복원](experiments/phase11-service-2026-11-18/runtime-restart.json) · [최종테스트](experiments/phase11-service-2026-11-18/final-tests.xml). 실행명령은보고서와execution-commands.json을따른다. 다음은허용된새사진으로실제휴대폰UI확인,인증/사용자Gallery격리,새독립평가를진행한뒤영상탐지·추적별대표프레임을현재검색API에연결하고시간상중복/오탐을별도검증하는것이다.

Phase11 보존 확인: 기존2,208파일 중2,205개exactSHA일치,허용문서3개원래본문prefix보존,모델/base/v2Lock/Phase5·10guard등보호10SHA일치다. 앱기존원본11파일과이력을유지하고legacy3코드바이트동일을확인했다. 최종코드·영수증manifestSHA `860220ebdeaac8a88b20be6c14ad657b8455c5f252395ba302515532c75c0209`,앱payloadcommit `4a8742023c8ee4d5a1f78d8e257acbdb43dac557`이다. 마지막고정모델재시작에서도Gallery4/등록2개·두Query cosine오차0·서버검색ID기반알림판단을확인했다. 최종코드와측정receipt는manifest로연결하며사진/벡터원문은포함하지않는다.

Phase11 GitHub 반영 확인: 연구payload `e8caa39133ac8ddadd79b46dca71d66d320cd15b`(28파일349,131bytes),앱payload `4a8742023c8ee4d5a1f78d8e257acbdb43dac557`(12파일)을각비공개브랜치에Push하고실제branch SHA와commit이참조한tree SHA의로컬/원격일치를확인했다. 연구main `d8f1ab535ed50ae4fccfb22a8b114756cf7f9bb4`,앱main `71b5cf1fe04af1a483339e57b42ef35b416b7ed2`는불변이다. 앱[Draft PR #1](https://github.com/hjune33/MyCarrier/pull/1)을생성했고병합/배포는하지않았다. 모델/사진/DB/임베딩원문/인증정보업로드0이다. publication-verified.json이원격검증영수증이며후속영수증커밋은구현/측정조건을변경하지않는다.


## 2026-11-19 — Phase 12 영상 Re-ID 예비 기능 실제 실행

지정Drive영상4개를로컬MacStudio MPS에서YOLO11n suitcase탐지→IoU/Hungarian추적→관찰물체2개각2장등록→고정Last2후속검색으로실행했다. 10,461원본frame순차디코딩/5fps1,746처리frame/746box/125Track구간이며Track수는실물수나정답이아니다. API/UI·기존학습코드·모델/전처리/threshold·v2Lock불변,새학습/두보호Test추론/유료GPU/실제push0이다.

Last2seed42epoch3 SHA97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973,고정Score-only fpir5/10=0.7254211227258719/0.7070059653125683을사용했다. 초기3초gap으로충분한관찰뷰가없어Last2점수전1초/최소30원본frame으로봉인,raw/pixel/pHash/dHash등록Query중복0을검증했고v1도보존했다. 짧은동일영상통과실험이며독립촬영/공항정확도가아니다. TrackID대신연속영상의외형을assistant가검토한시각proxy정답을사용했다.

481모델호출/477Query/mean2창298개에서사전공통20창(K3/U17,2Known/9Unknown시각key)을비교했다. 두방법·두운영점모두Top1=3/3,mAP1,F1=1,FPIR0/17,FNIR0/3으로판정개선0이다. 별도사후fpir5수락시각검토는single19/multi14/합집합28오수락사건이다. single19중14는multi창N/A로19→14를개선으로세지않는다. 공통수락5유지/새multi수락9중1개는다른물체평균이었다. 새정확도분모/실물수로계산하거나사전cohort·threshold를바꾸지않았다.

탐지median20.30/p9538.59ms,Last2forward21.04/24.97ms,embedder43.25/48.68ms다. 탐지wall59.15초/crop28.36초/ReID34.00초,Last2 peakRSS0.986GiB/MPSdriver0.362GiB/swap증가0이다. 실시간서비스전체측정이아니다. 최종자동테스트197통과,저장벡터만1550판정재검산cosine오차최대2.22e-16/모델상태전후동일이다. 기존792SHA+문서2개prefix/보호10SHA/앱clean·기존패키지미커밋보존을확인했다.

[GitHub용요약](docs/phase12_video_reid_summary_2026-11-19.md)·[집계JSON](experiments/phase12-video-2026-11-19/aggregate-public-results.json)·[최종테스트](experiments/phase12-video-2026-11-19/final-tests.xml). 상세영상·전체JSON·시각증거·상세보고서는로컬에보존한다. 비공개영상프레임/크롭별상세기록전송은자동승인검토거절로GitHub브랜치에참조하지않고일반코드/집계만반영한다. 초기일부비참조Git객체는최종브랜치내용과구분해publication영수증에기록한다. 다음은ROI/추적ID전환/부분뷰를새사전프로토콜에서검증하고다른촬영세션·사람실물정답·미등록다양성을준비하는것이다.


Phase12 GitHub 집계 반영 확인: private codex/phase12-video-pilot에21파일405,326bytes, payload a98e326b05bcb265cfba8a22df7661719bc51cdf/tree63d9ff1f0fdea30ca428f466fcd1faa22d9fac23를생성하고모든blobSHA/원격집계JSON실제바이트일치를확인했다. [Draft PR #3](https://github.com/wnsdn822/MyCarrier/pull/3),main과기존연구브랜치불변이다. 자동승인검토가비공개프레임/크롭상세기록전송을거절해브랜치에는일반코드/집계만참조했다. 거절전초기15개비참조metadata객체가생성된사실은최종브랜치내용과구분하며삭제됐다고주장하지않는다. publication-verified.json을따른다. 후속영수증커밋은실험조건을바꾸지않는다.


## 2026-11-24 — 웹앱 소스 GitHub 인계 준비

기존 원격 연구 기록을 보존하고 아래 웹 기능 기록을 추가했다. 연구 저장소에서 제외되던 Flutter와 FastAPI 작업 사본을 일반 소스 폴더로 포함한다. 모델·원본/사용자 사진·영상·DB·접속 암호·SDK·빌드는 제외한다. 상세 로컬 증빙 경로 중 일부는 공유하지 않으며 최신 재개·검증 범위는 [웹 데모 인계 문서](docs/web_demo_handoff_2026-11-24.md)를 따른다. 아래 과거 commit/push 없음 문구는 각 작업 완료 당시 상태다. 이번 업로드 결과는 원격 검증 후 별도 영수증으로 기록한다.

## 2026-11-23 — ROI 등록·아이폰 실시간 Re-ID 데모 구현

사용자확정계획에따라현재앱(hjune33/MyCarrier,로컬Phase11 checkout)을확장했다. 고정Last2seed42epoch3·2장unit평균Prototype·기존Score-only기본0.7254211227258719/선택0.7070059653125683은유지했다. 새학습·Phase5/10Test평가·유료GPU·실제push·commit/push는0이다. 모델SHA97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973,baseSHA d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841,v2Lock519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3는보존했다.

구현은YOLOROI후보·수동그리기/이동/크기/키보드/확인→5%여백Crop·긴변224·흰256패딩→기존pinnedprocessor,원본SHA/ROI/Crop/입력SHAprovenance,기존fullframe/현재ROI/구형ROI의Gallery분리,기존사진검색모드보존이다. ROI정책SHA3a914f79729f4e3cd5da715105df92fb1a777de808cc9de481bc3211b880a62d는모델preprocessSHA와별도로관리한다. 원본이없는기존등록은썸네일로재임베딩하지않고원사진재업로드안내를한다.

영상은카메라1개·JPEG최대2fps/긴변1280/1MiB·singleinflight/최신대기1개·2초server ticket·segment/sequence·보수적IoU모호성보류·같은Track3관측/2초확인을구현했다. Query벡터단순평균을복사하지않았고,TrackID는정답으로쓰지않는다. WebSocket이벤트·재전달·stale·원자저장과세션당캐리어고유키로Gallery/Track/재접속변화에도중복을막는다. 공용암호·Secure/HttpOnly쿠키·CSRF/Origin·로그아웃/암호변경회수·로그인제한을추가했고인증된웹응답에임베딩원문을내보내지않는다. 로그인은팀공용데모권한이며개인별소유권시스템은아니다.

새.venv-live로기존학습/서비스환경을보존했다. 기존208개사전통과후최종자동테스트517개통과/실패·오류·skip0(기존httpxStarlette예고경고1)다. 실제MacMPS의승인된Train C01/C03사진ROI검색은기대ID1/2·cosine .893904/.914912였지만Train기능확인이지독립정확도가아니다. 사진HTTP10회중앙174.41/p95 181.59ms,동시4건중앙338.63/p95 413.43ms다.

YOLO는C01등록옆으로놓인사진0에서미탐했고C03Query에서는위쪽배경후보를냈다. 등록/새Last2점수전에중단·기록후assistant시각ROI를고정해계속했으며threshold를고치지않았다. 별도Query장면6프레임은3박스모호성으로모두보류/알림0인실패도보존했다. 전달기능만은등록사진의의도적재사용6프레임으로검증: YOLO→Last2→3관측→실제WebSocket알림1/중복0,약1.503초생성,frameHTTP중앙123.40/p95 197.97ms다. 실제아이폰·영상정확도로해석하지않는다.

15분실제MPS루프백연속부하900.07초/1,730프레임/1.922fps,오류0·복구0·해당세션알림1·중복0이다. HTTP중앙116.50/p95 122.29ms/최대1277.75ms,프로세스RSS최대497.06MiB(총MPS메모리와구분),모델state불변이다. 최종코드재시작후PrototypeSHA·Galleryrevision·로그인·이벤트복원과기존알림의실제재확인6프레임추가0을확인했다. DesktopChrome에서는합성모델/사진으로실제파일선택·ROI수정·등록·ROI/legacy검색을관찰했다. 실제iPhone0대/새영상0/독립실물평가0이며Known10/Unknown20등평가프로토콜은준비만했다.

외부HTTPS는미공개다. CloudflareQuickTunnel실행이자동승인검토에서구체적목적지/payload명시승인부족으로거절됐다. 우회·대체외부공개는하지않았다. 공식cloudflared2026.11.1assetSHA02fe4bcf08f2c09699cff30658228a739a0c47fb75f3653d1b8772a27ade4462와실행버전은검증했지만다운로드/지원코드와실제HTTPS검증은구분한다. 다음은새등록사진·아이폰JPEG·썸네일·판정의Cloudflare경유범위를명시승인받은후공개·실제Safari/외부망/새Unknown을검증하는것이다. 연구데이터/모델가중치/기존Test/embedding원문은제공하지않는다. 예약실물5개/3미매핑보호유지다.

기존5,877파일(6,102,641,841bytes)중허용앱/문서/ignore8개및projects원본문prefix외5,868파일SHA일치,기존staged/index/rootHEAD·앱HEAD보존이다. 기존Phase12/패키지/등록수/FNIR실험을수정하지않았다. 새소스/작은증거만Git대상이며원본·모델·DB·암호·쿠키·미리보기는Git밖이다.

[상세보고서](docs/live_camera_demo_2026-11-23.md) · [자동테스트](experiments/live-demo-2026-11-23/test-summary.json) · [실제HTTP](experiments/live-demo-2026-11-23/runtime-initial.json) · [실제웹이벤트](experiments/live-demo-2026-11-23/runtime-live-event.json) · [15분부하](experiments/live-demo-2026-11-23/runtime-soak-15min.json) · [최종복원](experiments/live-demo-2026-11-23/runtime-final-restart.json) · [복원후중복0](experiments/live-demo-2026-11-23/runtime-final-dedupe.json) · [Desktop합성UI](experiments/live-demo-2026-11-23/desktop-ui-verification.json) · [보존](experiments/live-demo-2026-11-23/preservation-verified.json) · [미실행iPhone평가준비](experiments/live-demo-2026-11-23/iphone-acceptance-protocol.json)

```sh
/Users/junu/MyCarrier/.venv-live/bin/python /Users/junu/MyCarrier/scripts/run_live_demo.py --port 8033
```

새DB/암호는service-data/live-demo-2026-11-23에보존하며암호내용은기록하지않는다. 기존Test/같은영상/Train반복을독립평가로재사용하지않고,성능목표미달은그대로기록한다. 다카메라·WebRTC/30fps·개인계정·native background·실제push는후속이다.


### 2026-11-23 후속 — 명시 승인 후 임시 HTTPS/WSS 공개 확인

앞선자동승인거절후사용자가Cloudflare목적지와새등록사진·촬영JPEG·로그인요청·썸네일·판정결과의중계범위를명시승인했다. 이후암호보호된[https://operated-routing-dark-clone.trycloudflare.com](https://operated-routing-dark-clone.trycloudflare.com)를실행하고HTTPS로그인·Secure/HttpOnly쿠키·미인증API/문서401·Origin공격403·WSS인증heartbeat·로그아웃회수를실제확인했다. 외부테스트는생성한빈JPEG1개/탐지0/Galleryempty/알림0이며HTTP약845.54ms다. 연구/Test사진·모델가중치·embedding원문은외부에보내지않았다. 실제iPhone촬영정확도검증은아직0이며이연결확인을대신하지않는다.

동일포트의기존다른서비스가실수로공개되지않도록실행기에독점소켓예약을추가했다. 이미사용중이면모델/상태파일/터널이시작되지않고중단하며,예약소켓의실제UvicornHTTP서빙도확인했다. 추가4테스트통과로현재합계521개(517+4)/실패·오류·skip0이다. 기존517영수증은보존했다. 별도모델/원본추가업로드나유료GPU·학습·Test평가·Gitcommit/push는없다.

[명시승인](experiments/live-demo-2026-11-23/external-approval.json) · [외부HTTPS/WSS검증](experiments/live-demo-2026-11-23/external-https-verification.json) · [공개완료](experiments/live-demo-2026-11-23/publication-verified.json) · [포트보호4테스트](experiments/live-demo-2026-11-23/launcher-tests-final.xml). 임시주소는Mac/프로세스종료시닫히며재실행때달라질수있다. 암호는로컬service-data/live-demo-2026-11-23/demo-password.txt에서만확인하고Git/보고서에기록하지않는다.


## 2026-11-23 — 기존 Flutter UI 유지·실시간 데모 통합

사용자 요청으로 인증된 Safari에서 `hjune33/MyCarrier`의 main·jeongju/mobile-app·jeongju/video-track-search를 Code/Download ZIP으로 확보했다. 최신 모바일 브랜치의 Flutter 원본 화면을 별도 `apps/mycarrier-flutter`에 복사해 홈/등록/항공편/알림/확인의 5개 탭, 남색 헤더·카드·배경을 유지했다. 다운로드 원본과 이전 HTML 앱을 보존했으며 관찰 commit과 파일별 SHA는 source-acquisition.json에 있다. 브라우저 로그인 정보를 추출하거나 권한을 변경하지 않았다.

사진2장 선택→서버 자동 ROI 후보→사용자 수정·명시확인→다른각도 체크→기존 Last2 normalized mean 등록, 동일 ROI 사진검색, 기존 확인 탭의 실시간 카메라, 기존 알림 탭의 카메라/대상 선택·WSS·history·중복 방지와 앱 내부 발견 배너를 연결했다. 카메라/추적/투표는 앞선 실시간 서비스와 JS를 재사용했다. 유사도는 % 정답 확률로 표시하지 않는다. 기존 EC2 배포/DB는 수정하지 않았고 항공편 목록·상세만 제한된 읽기 relay로 재사용해30편/상세success를 확인했다. 사진·Gallery·임베딩은 EC2로 보내지 않는다.

Python 전체531통과+Flutter7통과=중복없는538테스트다. 마지막 카메라 UI23개 재통과는 추가 집계하지 않는다. Flutter3.50.1/Dart3.14.0 전용 SDK로 release 빌드 성공, 분석error/warning0·기존Material 사용중단 안내4개다. 기존 시스템 SDK는 바꾸지 않았다. DesktopChrome에서 실제 파일선택·합성사진 ROI높이 수정저장·2장등록·별도Query검색, 권한거부 안내를 확인했다. 합성6 JPEG→이벤트1/중복0→Flutter WebSocket 카드·전역배너 수신도 관찰했다. cosine1.0은가짜모델결과다. 최종 배너는 앱폭 안·메뉴 위·자동닫힘을 widget test로 확인했다.

실제 Last2/MPS는 이전에 승인된Train C01/C03 사진6장·사전고정ROI만 새격리DB에서 재사용했고 모두loopback으로만 보냈다. 검색ID1/2·cosine .8939042164/.9149124793, HTTP10회중앙173.07/p95 177.30ms, 동시4건중앙331.11/p95 402.17ms다. 반복 Query전체장면6프레임은모호탐지로알림0인실패도보존했다. 새프로세스에서 Prototype SHA·Galleryrevision·로그인·세션·모델불변복원을확인했다. 학습0/Test추론0/threshold튜닝0/유료GPU0/실제push0이다. 모델SHA97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973와기존개발threshold .7254211227258719를유지했다. 독립정확도/아이폰속도/영상FPIR검증이아니다.

기존공용DB·암호·기록을 로컬비공개 before-flutter 백업 후 같은8033서비스에 최종Flutter web-v2를 적용했다. 현재 [최종HTTPS데모](https://everything-producer-three-tumor.trycloudflare.com)다. 이전 operated-routing-dark-clone 주소는종료했다. 사용자기승인Cloudflare목적지/payload범위와동일하며 암호도유지했다. compiled JS SHA f65fd89af1c0511a1728592a9da1a5dbfbb5cab9e01431c37b28fe9f240156c4가외부HTTPS다운로드와일치, 미인증API401·쿠키·CSRF·Origin공격403·로그아웃회수·실제WSS heartbeat를확인했다. 이공개검증의사진/프레임전송0, 기존카메라세션변경0이다. Chrome에서새HTTPS의최종로그인화면도관찰했다. 모델/연구/Test파일/embedding원문은공개하지않는다.

DesktopSafari26.5는 새앱과 변경하지않은기존EC2앱 모두빈화면으로관찰됐다. 소프트웨어CanvasKit대조도동일했고CUA noWindowsAvailable도있어원인은확정하지못했다. 진단파일은제거했고renderer변경은적용하지않았다. Safari표시성공/실제iPhone촬영/새Unknown거절/네이티브빌드검증완료를주장하지않는다. 다음은실제iPhone Safari에서화면표시→2장등록→전경카메라→다른기기알림·잠금/재접속·Unknown을점검하는것이다. 현재임계값이나사용완료Test로원인튜닝하지않는다.

기존모델/데이터/캐시/Testguard/실험의5,877파일6,102,641,841bytes를과거보존manifest와다시비교해허용된서비스/문서/ignore외5,868SHA일치다. 이번작업전991파일도허용된3소스와projects추가외987SHA일치, GitHEAD/stageddiff보존이다. `projects.md`는기존본문뒤에추가한다. commit/push/외부소스백업없다. 작은소스snapshot은로컬보존하며외부백업완료로표시하지않는다.

[상세보고서](docs/flutter_live_demo_2026-11-23.md) · [최종검증](experiments/flutter-live-2026-11-23/final-verification.json) · [원본소스](experiments/flutter-live-2026-11-23/source-acquisition.json) · [실제MPS](experiments/flutter-live-2026-11-23/runtime-mps-initial.json) · [복원](experiments/flutter-live-2026-11-23/runtime-mps-restart.json) · [HTTPS/WSS](experiments/flutter-live-2026-11-23/https-release-verification.json) · [Safari한계](experiments/flutter-live-2026-11-23/safari-display-limitation.json) · [확장보존검증](experiments/flutter-live-2026-11-23/extended-preservation-verified.json).

재개명령:

```sh
/Users/junu/MyCarrier/.venv-live/bin/python /Users/junu/MyCarrier/scripts/run_live_demo.py --port 8033 --frontend /Users/junu/MyCarrier/carrier-runs/flutter-live-2026-11-23/web-v2 --flight-api-base http://16.178.148.78:8000 --tunnel
```

Flutter 소스 인계 보존: `carrier-runs/flutter-live-2026-11-23/mycarrier-flutter-live-source-20261123.zip`에176개 소스 파일474,394bytes를 보존했고, SHA `a8d28b244b7af60b1b3c1a03243202a6ff13660a63c238575be4d551dce2fff6`와CRC/member SHA전수일치다. 모델·사진·DB·암호·SDK는제외하며로컬snapshot일뿐외부백업이아니다. [검증](experiments/flutter-live-2026-11-23/source-snapshot-verified.json).


## 2026-11-24 — 임시 HTTPS 접속 복구

사용자의 접속 불가 신고 후 127.0.0.1:8033 연결거절·이전 everything-producer-three-tumor 주소의 DNS실패·서버/터널 프로세스부재를 확인했다. 이전 실행 세션도 남아있지 않아 종료 원인은 확정하지 못했다. 기존 기승인Cloudflare범위·web-v2·DB·암호·고정MPS모델로 다시 실행했다. 새 프로세스는 start_new_session으로 실행창과 분리했고 parent PID1/독립processgroup을 확인했다. 로그인·WSS·compiledFlutter SHA·모델상태불변·암호불변·Gallery수량0유지를 실제 확인했다. 사진/프레임전송0·학습/Test0·앱소스수정0이며 부팅자동실행/고정URL배포는 구성하지 않았다. 현재 [복구HTTPS주소](https://forwarding-examine-elliott-elimination.trycloudflare.com)를 사용한다. 기존 임시 주소의 지속성을 보장하지 않으며 Mac/프로세스 종료시 다시 끊길 수 있다. [복구 영수증](experiments/demo-recovery-2026-11-24/recovery-verified.json) · [실제 HTTPS 검증](experiments/demo-recovery-2026-11-24/https-verification.json).


## 2026-11-24 — 아이폰 Chrome 확인 탭 카메라 수정·웹 재빌드

사용자 환경은 아이폰 Chrome이다. 카메라 시작 코드의 무한 대기 가능성을 확인해 권한20초/미리보기8초 timeout·실패 후 재시도·늦은 stream 정리를 구현했다. 아이폰의 확인 → 실시간 카메라 → 카메라 연결은 같은 HTTPS의 직접 촬영 화면을 열며 기존 영상 처리/Last2/판정/알림을 재사용한다. 세션 접속 실패 재확인과 명확한 Chrome 권한 안내를 추가했다. 실제 기기의 권한 상태나 iframe이 직접 원인이었는지는 미확정이다.

실제 UI 검증에서 확인 탭 복귀가 홈으로 가는 문제를 추가 발견해 원래 탭을 로그인 확인 전에 보존하도록 수정했다. 별도 loopback 합성 서버의 Desktop Chrome에서 최종 복귀를 확인했다. Python 앱 회귀161개/Flutter9개 통과, Flutter 웹 release 성공, 분석 error/warning0·기존 info4다. 앞선 부분/중간 테스트는 중복 합산하지 않는다. 실제 iPhone 카메라·실물 검색 성공은 미검증이며 native iOS/Android 설치 파일 생성과도 구분한다.

최종 웹 빌드 `/Users/junu/MyCarrier/carrier-runs/camera-fix-2026-11-24/web-v4`의 compiled JS SHA는 `1b8218d924e136556536016946ad8667fafb19cfd4e9d18c57dc7ba28aec8c1c`다. 기존 web-v2와 중간 v3를 보존했다. 승인된 [새 HTTPS 데모](https://hopes-costs-fare-nice.trycloudflare.com)에 반영하고 기존 암호/DB를 유지했다. HTTPS compiled/static SHA·보안 로그인·WSS heartbeat·고정 MPS 모델 확인의 실제 영수증을 아래 상세 보고서에 연결한다. 검증 사진0/프레임0이며 실제 기기 결과를 대신하지 않는다. 모델/데이터/기존 결과5,452개·6,089,124,166bytes SHA 일치, v2 Lock/두Test/양쪽Git HEAD/staged 변경 보존을 확인했다. 학습·Test추론·threshold조정·유료GPU·실제push·commit/push는 없다.

[상세 결과와 실행 명령](docs/flutter_live_demo_2026-11-23.md) · [최종 테스트](experiments/camera-fix-2026-11-24/app-regression-tests-final.xml) · [보존](experiments/camera-fix-2026-11-24/preservation-verified.json). 다음은 사용자의 아이폰 Chrome에서 HTTPS 접속 후 카메라 권한 허용·미리보기·재개·잠금/네트워크 중단을 확인하는 것이다. 실제 영상 정확도와 native 카메라/인증 연결은 별도로 검증한다. 실행 프로세스/Mac 종료 시 임시 HTTPS도 종료되고 재시작 때 주소가 바뀔 수 있다.


## 2026-11-24 — 등록 탭 5방향 자동 촬영·사진 보존 구현

사용자가 영상 파일 저장 대신 정면/측면/후면/상단/하단 사진5장을 **조건 충족 시 자동 촬영**하도록 확정했다. 기존 확인 탭의 카메라 연결을 제거하고 사진 검색·알림을 유지했다. 사진2장 등록/ROI 확인은 보존하고 등록 탭에 ‘영상 등록 · 5방향 자동 촬영’을 추가했다. 카메라는 별도 페이지/iframe이 아닌 기존 Flutter 웹의 촬영 화면에서 실제 버튼 동작에 연결된다. 품질/box/화면 여유·연속3관측/900ms 안정성·장면 전환/2초 대기·오래된 응답 차단을 적용하고 부족하면 재촬영/재연결을 안내한다. 상단/하단 미탐에는 기존 수동 ROI 편집기를 재사용한다. **시점/실물 동일성은 사용자 확인이며 자동 각도 판별은 아니다.** 품질40/밝기40~220 등은 기존 개발 기준 재사용이고 실제 iPhone 검증 전이다.

새 `guided-five-v1` 정책은 각 사진 unit128 임베딩을 평균 후 정규화한다. Last2seed42epoch3/기존2장 경로/ROI 전처리/Score-only0.7254211227258719는 유지했다. SQLite schema3의 별도 사진 테이블에 JPEG5장·시점·SHA를 원자적으로 저장하고 원본 조회·재시작 검증·삭제 cascade를 구현했다. 등록2장은 재작성하지 않는다. production 갱신 전 online backup/integrity check,0건/schema2→0건/schema3와 암호 보존을 확인했다. 로컬 백업이며 외부 백업과 구분한다.

Python353개+Flutter17개=**370개 통과**, 분석error/warning0·info4, 최종 web release 성공이다. 자동5단계·반려·최종 확인 후1회5장 저장은 합성 카메라 widget test다. 실제 MPS/고정 모델은 생성한 JPEG5장과 수동 ROI/격리 DB/loopback으로 등록501.36ms·검색56.83ms·사진5장 SHA·재시작 Prototype 복원까지 확인했다. 실제 실물·각도·iPhone 촬영·독립 정확도 근거는 아니다. Desktop Chrome390×844에서 등록 선택/정면 안내/권한 timeout·재연결/복귀/카메라 제거를 관찰했고 실제 카메라 권한 허용/프레임 전송은0이다.

현재 [등록 웹](https://guardian-are-utility-bind.trycloudflare.com)은 기존 암호를 사용한다. 빌드 `/Users/junu/MyCarrier/carrier-runs/guided-registration-2026-11-24/web-v2`, compiled JS SHA `81f2f4b3cda0ec3eabb1d3016d7ccdf43ea389cfdc5136bf0b232b70c1a6f43e`다. 외부 HTTPS 로그인·CSRF/Origin·WSS·새 등록/사진 API 보호·compiled SHA를 실제 확인했고 외부 사진/프레임은0이다. 보호 파일5,452개·6,089,124,166bytes SHA 일치. 모델/원본/v2 Lock/두Test/기존실험은 보존했으며 학습·Test 추론·threshold 튜닝·유료GPU·실제push·commit/push는 없다.

[상세 구현·실행·한계](docs/flutter_live_demo_2026-11-23.md) · [테스트](experiments/guided-registration-2026-11-24/backend-tests-release.xml) · [실제 MPS 합성 기능 검증](experiments/guided-registration-2026-11-24/real-mps-synthetic-smoke.json) · [불변성](experiments/guided-registration-2026-11-24/preservation-verified.json). 다음은 사용자 아이폰 Chrome의 실제5방향 촬영/재촬영/저장/복구 확인, 별도 자료의 품질 오반려와5장 Gallery 검증이다. 품질 gate나 현재 threshold가 실물 방향/FPIR을 보장한다고 주장하지 않는다. native 설치 빌드/실제push는 이번 범위가 아니다. 임시 HTTPS는 Mac/프로세스 종료 시 닫히며 재시작 시 주소가 바뀔 수 있다.


## 2026-11-24 — 사진 등록 5방향 선택·안내 변경 / 캐리어 개수는 조회만

웹 사진 등록을 정면·측면·후면·상단·하단의 **정확히5장**으로 변경했다. 방향별 선택/교체 칸, 일괄5장 선택, 방향별 ROI 확인 제목과5/5 썸네일, 최종5방향 확인 문구를 적용했다. 기존 영상 자동 촬영5장은 유지한다. 서버는 `photo-five-v1`로 source-bound ROI/중복 검증→고정 Last2 unit128 평균/정규화→원본5장 저장을 지원하며 기존2장 API·기존 기록은 보존했다. PNG 원본 byte 동일성과 JPEG 미리보기, 불완전/중복/잘못된 순서의 저장 차단을 검증했다.

Python359개+Flutter18개=377개 통과, 웹 release 빌드 성공, 분석error/warning0·info6다. 기존 body 제한 테스트가 발견한 custom 한도 덮어쓰기를 고쳐 기준을 유지했다. Desktop Chrome390×844/loopback 합성 모델·PNG5장에서 선택→각5방향 ROI확인→최종확인→등록완료/사진5장을 실제 확인했다. 실제 iPhone 파일 선택·실물 정확도는 미검증이며 이번 수정에서 실제 모델 사진 추론/학습/Test/threshold 튜닝을 새로 하지 않았다. 최종 HTTPS 인증/compiled SHA/WSS/고정MPS 상태를 확인했으며 외부검증 사진0/프레임0이다.

등록 개수는 사용자 지시에 따라 **변경 없이 조회**했다. 코드상1개 제한이 없으며 여러 개 등록 가능하다. 현재 공용 데모 목록/개인계정별 분리 없음/Query당Top-1이다. 변경 전 조회0개였고, 등록·목록·개수 관련5개DB함수의 소스가 작업 전과 동일한 것을 검증했다. 기존 DB를 지우지 않고 online backup 후 유지했으며 보호파일5,452개 SHA도 일치했다. 원본·모델·v2 Lock·두Test·기존실험과 staged 변경을 유지하고 commit/push/유료GPU/실제push는 없다.

현재 [수정한 웹](https://excellent-late-flu-herbs.trycloudflare.com), 기존 암호 그대로다. public빌드 `carrier-runs/photo-five-2026-11-24/web-v1`, JS SHA `0fed2fdba1c1fb6e1a2e13543e86bd4e5871238b633474c2593c7d151b3d83ca`. [상세·한계](docs/flutter_live_demo_2026-11-23.md) · [테스트](experiments/photo-five-2026-11-24/backend-tests-final.xml) · [등록개수 읽기검증](experiments/photo-five-2026-11-24/carrier-count-status.json) · [HTTPS](experiments/photo-five-2026-11-24/https-verification.json). 다음은 실제 iPhone에서5방향 선택/개별교체/저장·조회와 기존 안내 촬영의 회귀를 확인하는 것이다. 임시 주소는 Mac/프로세스 종료 시 닫힌다.


## 2026-11-24 — 웹앱·5방향 등록 소스 GitHub 업로드 검증

사용자가 지정한 비공개 `wnsdn822/MyCarrier`에 `codex/five-view-registration-20261124` 브랜치와 [Draft PR #4](https://github.com/wnsdn822/MyCarrier/pull/4)를 생성했다. 기존 Phase12 브랜치를 기반으로 Flutter·FastAPI 작업 사본을 일반 소스 폴더로 포함했다. 사진5장 선택/안내 자동 촬영·ROI 검색·웹 알림·자동 테스트·인계 문서를 함께 보존했다. 모델·원본/사용자 사진·영상·임베딩·DB·접속 암호·SDK·완성 빌드·개별 프레임 시각기록은 제외했다. 기존 원격 연구 기록을 보존하고 현재 웹 기능 기록만 추가했으며, 로컬 원본 `projects.md`의 다른 실험 이력은 유지했다.

실제 payload commit `1f4c1f9aa5fe00ef61042f2acb4ef257c541ad82`, 전체 tree `7dd56b1978f581ac49b39b1aadd43afe9358c533`다. 244개 파일/1,611,192bytes의 원격 blob SHA 전수 일치, 선택 파일 실제 readback 바이트 일치, 기존787파일 SHA와 main/Phase12 브랜치 불변을 확인했다. 원격 전체 tree를 로컬 예상 tree와 비교했다. 기존 연구/서버 HEAD와 staged 변경은 유지하며 원본 작업 사본을 업로드 사본으로 덮어쓰지 않았다.

업로드용 격리 사본에서 서버/공용 서비스359개·로컬 실행기4개·Flutter18개, 총381개 검사 통과와 웹 release 빌드 성공을 확인했다. 최초 실행기4개는 실행 환경의 로컬 포트 권한 부족으로 실패했고 같은 코드를 적절한 실행 권한으로 재검증해 통과했다. 실제 iPhone 촬영/5장 실물 정확도/native 설치 빌드 검증은 미완료다. 이번 업로드를 위해 모델 추론·학습·Test 재평가·threshold 조정·유료GPU·실제 푸시를 실행하지 않았다. PR 병합이나 새 배포 완료를 뜻하지 않는다.

[원격 검증 영수증](experiments/web-source-publication-2026-11-24/publication-verified.json) · [소스 manifest](experiments/web-source-publication-2026-11-24/payload-manifest.json) · [실행·한계·다음 확인](docs/web_demo_handoff_2026-11-24.md). 다음은 실제 아이폰의5방향 등록/재촬영/저장/복구를 확인하고 PR을 검토하는 것이다.


## 2026-12-01 — Last2 등록 사진 수와 Multi-View Matching

12월 1일 선정한 Last2 `epoch-004.pt`(SHA `33bb8f5b8f478f1305f935c8f7ed624db1b925c9ba4dff938eb23e497719e87d`)를 동결했다. 기존 전처리로 v2 Validation 282장과 이미 본 Proxy 109장의 개별 unit128을 Mac Studio MPS에서 한 번 계산했다. 고정 v2 Lock과 두 Last2 모델의 SHA, 원래 연구 결과와 Git 인덱스를 확인했다. 학습·기존 Test·공항 영상 추론 0회다.

2장 기준의 Validation G64/K94/U60과 Proxy G16/K41/U36에서 기존 Mean의 수치를 재현했다. Validation Mean은 Top-1 92.55%, mAP 0.940757, FPIR 5.00%, FNIR 27.66%, 임계값 0.7319944576447217이다. 봉인한 값으로 Proxy Top-1 100%, mAP 1.0, FPIR 0/36, FNIR 11/41(26.83%)을 확인했다. Proxy의 각 방식 FPIR/FNIR은 Max 2.78%/29.27%, Top-2 Mean 0%/39.02%, Mean+Max 0%/26.83%였다. Val 검색 p50은 Mean 3.71 µs, Max 6.71 µs, Top-2 Mean 10.42 µs, Mean+Max 11.21 µs였다. Mean을 개발 기준으로 사용한다. 출처 그룹 5-fold에서는 기준 2장 모두 FPIR 5%를 넘었다.

동일 ID/Query의 2·3장 비교에서 Mean의 Val Top-1은 95.45%→100%, FNIR은 15.91%→20.45%였다. Proxy는 FPIR 2/36→0/36, FNIR 2/25→6/25였다. 2·3·4장 공통의 작은 집합에서는 Mean 4장이 Val FNIR 0/11, FPIR 2/60이었고 이미 본 Proxy에서 3장과 4장은 동일하게 0/11·0/36이었다. 방향을 지정한 A~E 공통에는 모델 평가 전 기준으로 ID당 7개 등록 뷰와 분리 Query가 필요하다. Val/Proxy 모두 가능한 ID가 0이고 하단 D/E 비교도 Val에서 0이다. 새 독립 사진 수는 0장이다. 실제 방향을 기록한 새 실물의 분리 촬영 Query와 Unknown으로 3장·하단 효과를 검증한 뒤 앱·운영 적용을 판단한다.

[최종 보고서](docs/last2_multiview_study_2026-12-01.md) · [방식별 결과](experiments/last2-multiview-2026-12-01/metrics.csv) · [검산·해시](experiments/last2-multiview-2026-12-01/summary.json). `scripts/last2_multiview_study.py`의 `prepare` → `embed` → `analyze`로 실행했다. 로컬 `carrier-runs/last2-multiview-2026-12-01/run-v1`의 protocol SHA는 `07393cc171949dbe58580ec8a1361a688349d1cbc84accdd814a7f4317f8aa47`이다. pytest 107개와 별도 산식의 성능 48행·전체/그룹 threshold 24/120개·오류 전환 213행을 검증했다.


## 2026-12-01 — 쌍별 촬영 방향 비교와 독립 실물 검증 준비

기존 실험의 전체 공통 ID 조건을 세 비교별 공통 ID·Query로 바꿨다. Validation 33 ID·143장과 이미 본 Proxy 14 ID·67장을 SHA 대조 및 육안 검수했다. 임베딩은 기존 epoch 3·epoch 4 캐시를 사용했고 새 학습·추론·기존 Test 실행은 0회다.

Validation G2/K2/U60에서 후보 epoch 4의 정면·후면 → 좌우 상단 사선 2장은 FNIR 0/2를 유지하고 FPIR 3/60→0/60이었다. 다른 G5/K6/U60의 정면·후면 → 상단 사선 추가 3장은 후보 FPIR 1/60→0/60, FNIR 2/6→1/6으로 정답 1위 거절 1건을 회복했다. 같은 3장 조건에서 두 모델은 FNIR 1/6·FPIR 0/60으로 같았다. 모두 Top-1 100%·mAP 1.0인 소규모 Validation이며 정책 선택 근거는 제한적이다. 후보의 3장 fit threshold는 0.6859582658994591이다. 개발 기준 2장 Mean Pooling의 기존 값 0.7319944576447217은 해당 기존 Gallery 기준으로 기록한다.

4장 ↔ 하단 포함 5장은 기존 Proxy G2/K2/U36에서 epoch 4의 Top-1이 둘 다 2/2, mAP 1.0이었다. 같은 방향으로 임계값을 보정할 Validation ID가 0이어서 이 쌍의 FPIR·FNIR은 미산출이다. 새 독립 자료는 0개이며 실제 환경 모델 비교와 하단 정책 판단은 보류한다. 별도 촬영 세션의 미사용 실물·유사 미등록품과 통과 시작·종료 주석이 다음 입력이다. 통과 단위 계산과 촬영 편의성 항목을 문서에 정의했다.

[방향 비교·촬영 목록](docs/last2_physical_validation_2026-12-01.md) · [성능 및 임계값](experiments/last2-physical-validation-2026-12-01/metrics.csv) · [검증 집계](experiments/last2-physical-validation-2026-12-01/summary.json). `scripts/last2_directional_study.py prepare` → `analyze`로 실행했다. 봉인 SHA `ddbe5de8b090dfffa81f247b18d78a9c574077aaa9da047ced4e73261c6ba64e`. 24개 파일 SHA, 성능 10행 및 임계값 8개를 검산했다. `scripts/last2_passage_metrics.py`의 누락 통과·프레임 집계와 Validation 전용 보정 경계를 포함한 pytest 101개가 통과했다.


## 2026-12-07 — 5개 고정 모델 동일 Proxy 비교

12/01 봉인 Validation 282장과 개발 Proxy 109장에서 Frozen·Head-only·LoRA·Last2·추가 학습 epoch 4를 같은 전처리로 MPS 추론했다. 최대 등록 장수의 뷰를 Query에서 제외해 주(1–3장) Proxy G14/K25/U36, 보조(1–4장) G8/K11/U36, 민감도(1–5장) G3/K3/U36에서 각각 공평하게 비교했다. 임계값 60개는 Validation Unknown 60장의 FPIR 5% 기준으로 봉인했다.

주 Validation은 epoch 4·2장(FNIR 7/44)을 선택했다. 주 Proxy의 2장은 Top-1 25/25, FNIR 2/25, FPIR 3/36이고 같은 Query의 3장은 Top-1 25/25, FNIR 2/25, FPIR 0/36이다. 3장은 독립 평가 후속 후보이며 5장 결과는 소표본이다. 알려진 Train 누출 검증, 성능 120행과 판정 2,830건의 별도 검산을 통과했다. 모델과 봉인 자료는 보존했다.

[보고서](docs/model_family_proxy_comparison_2026-12-07.md) · [성능표](experiments/model-family-proxy-2026-12-07/metrics.csv) · [발표용 요약](experiments/model-family-proxy-2026-12-07/presentation-summary.md)
