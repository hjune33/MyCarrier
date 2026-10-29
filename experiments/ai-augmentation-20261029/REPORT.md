# 실사 Gallery vs 실사+AI Gallery — 데이터 준비 및 실행 차단 보고서

작업 기준일: 2026-10-29 (Asia/Seoul).

**새 AI 이미지 4장 생성·실사 데이터 복원·누출 검사·비교 코드 구현은 완료했다. 실제 DINOv2 비교 추론은 모델 다운로드의 네트워크 정책 차단(403)으로 실행하지 못했다. AI 증강의 성능 개선 여부는 미판정이다.**

## 비교 구성과 현재 결과

| 실험 | Gallery | 후보 실물 ID | 공통 실사 Query | Top-1 / Top-3 | 정답/최상위 오답 cosine·margin |
|---|---|---:|---:|---|---|
| A | 실사 4장, ID당 1장 | 4 | 5 | 미측정 | 미측정 |
| B | A + 신규 AI 4장, ID당 1장 추가 | 4 | 5 | 미측정 | 미측정 |
| C | A + 추가 실사 4장, ID당 1장 추가 | 4 | 5 | 미측정 | 미측정 |

위 수치는 **구성 수량**이다. 정확도 0%를 뜻하지 않는다. [comparison-status.csv](comparison-status.csv)의 성능 필드는 공란이다. [query-inventory.csv](query-inventory.csv)는 입력 목록이며 검색 결과가 아니다. 실제 검색이 없으므로 예측·cosine을 담은 Query별 결과 CSV나 성능 그래프를 만들지 않았다.

![등록·신규 AI·실사 통제군·Query의 고정 입력 미리보기](dataset-preview.webp)

이 그림은 데이터 구성 시각화다. 성능 개선·악화 사례를 나타내지 않는다.

## 사전 조사와 기존 결과의 범위

- 깨끗한 초기 checkout `bd3a875`를 최신 `origin/main` `d8f1ab5`까지 fast-forward하고, AI 재생성·파인튜닝 판단·CO3D 브랜치를 조사했다. 기존 결과는 수정하지 않았다.
- 초기 `/workspace`에는 실제 데이터 이미지·영상이 없었다. 기존 회전 영상 manifest의 30개 등록/40개 Query 파일 70개 모두 누락됐다. 데이터는 최초 Git 가져오기에서 제외된 상태였다.
- AI 브랜치 `2b300952fa74d6a78505c7298cd818ccd59cab64`의 이전 실험은 **실사 원본 15장 Gallery → 그 원본에서 만든 AI 45장 Query**다. 저장된 cosine 675개를 재계산해 Top-1 44/45, Top-3 45/45를 확인했다. 새 추론이나 독립 실사 증강 효과가 아니다.
- 그 15개 그룹 중 물리적 동일성 확인은 4개, 나머지 11개는 잠정 ID였다. 원본 PNG·임베딩·가중치는 Mac 로컬 경로에만 기록됐고 현재 Git·Drive에서 원본 AI 45장을 찾지 못했다.
- `3ec1893791f9fbcebf57c6b057d1987ea7db3932`의 후속 기록은 **과거 test4/test5가 같은 실물**임을 확인한다. 과거 명목 10개 라벨의 40/40 결과를 서로 다른 실물 10개 검증으로 인용하면 안 된다.
- 별도 촬영 test6-1 Query 5장(총 493,035 bytes)은 기록상 존재하며 test6/MC_016/AI S12와 연결된다. 현재 해당 바이트가 없어 사용하지 않았다. 새로 생성한 이미지를 실사 Query로 대체하지 않았다.

감사 증빙: [Git 조사·기존 점수 재검산](evidence/git-audit.json), [Drive 조사](evidence/drive-audit.json). 초기 [preflight](preflight/data_audit.json)는 데이터 복원 전의 실패 기록이다. 이후 준비 상태와 구분한다.

## 실사 복원·ID·Query 선정

연결된 [캐리어사진 Drive](https://drive.google.com/drive/folders/1ahliT3jK5Zlo6y09JAUC4pXM9VfGnPoW)의 27개 폴더에서 이미지 107개(JPEG 75, HEIC 32), 루트 MOV 4개를 메타데이터로 확인했다. 이전 AI 원본 15개 Drive ID는 모두 남아 있다. 새 HEIC 캐리어들은 이전 AI와 대응하지 않는다. 폴더 숫자만으로 ID를 추정하지 않았다.

새 실험은 과거 사용자 확인 근거가 있는 `MC_005_GRAY_SMALL`, `MC_005_GRAY_LARGE`, `MC_005_NAVY_SMALL`, `MC_005_NAVY_LARGE`만 사용한다. 회색/네이비의 큰·작은 실물은 각각 별개다. 현재 사용한 동일성 근거는 manifest에 보존했다. 새 사람 검수·물리적 재확인을 수행했다는 뜻은 아니다.

Drive JPEG 원본 9개를 실제 내려받아 이전 기록의 SHA-256과 **9/9 일치**를 확인했다. EXIF 보정 후 ROI 16개를 검토한 뒤 다음 3개를 Query에서 제외했다.

1. 회색 Query 2개는 전체 원본 `10Y7…`가 과거 AI S02 레퍼런스로 사용됐으므로, 다른 개체 ROI까지 함께 제외했다. 과거 AI 45장을 이번 B에 넣지 않더라도 보수적으로 제외했다.
2. 네이비 큰 캐리어 상단 `1rvn…:large`는 약 4초 뒤의 `1y7…:large`와 시각적으로 거의 같은 시점이어서 제외했다. dHash가 놓친 후보를 Codex 시각 검토로 제거했으며 사람 승인으로 기록하지 않았다.

최종 활성 입력은 **실사 13개 + AI 4개 = 17개**다. 실사 13개는 원본 사진 7개에서 나왔고, Query 5개는 원본 사진 **3개**에서 나온 상관된 관측이다. Query 수는 회색 각 1개, 네이비 큰 1개·작은 2개이므로 전체 정확도와 개체별 macro 정확도를 함께 출력하도록 했다.

### 누출·중복 검사

- Query 원본 사진과 Gallery·통제군·신규 생성 레퍼런스 원본의 교집합 0.
- Query 원본과 과거 15개 생성 레퍼런스 전체의 교집합 0.
- 신규 AI의 레퍼런스는 해당 ID의 **A 등록 ROI 한 장만** 사용했다. A에 없는 별도 실사를 생성에 사용해 추가 실사 정보가 혼입되는 것을 차단했다.
- 내려받은 원본 9개는 파일 SHA·EXIF 보정 RGB 해시가 고유했다. 최종 입력 17개는 파일·RGB 해시·경로 중복이 없고, SHA를 재확인했다. 자동 dHash 후보는 0개이며 이것만으로 모든 근접중복 부재를 증명하지 않는다.
- 중복 검사·출처·제외 사유는 [preparation-audit.json](preparation-audit.json), [input-provenance.json](input-provenance.json), [query-exclusions.json](query-exclusions.json)에 기록했다.

**독립성 한계:** 원본 EXIF의 촬영 시각은 모두 `2026-10-14 10:37:39–10:39:38` 범위다(카메라 시간대 미확인). 같은 짧은 세션으로 보이며 별도 촬영 세션이 아니다. 이번 `source_disjoint_exploratory`는 등록·생성 참조와 다른 원본 실사를 쓰는 탐색 프로토콜이다. 이미 이전 연구에서 본 개발 사진이므로 untouched final test도 아니다. 독립 세션·공항 일반화 검증은 미완료다. 기본 `independent_capture` 모드에서는 같은 capture ID를 거부한다.

## 신규 AI 생성과 고정 평가 방법

기존 AI 원본이 없으면 새로 만들어 진행해도 된다는 사용자 지시에 따라, ID당 1장씩 **4개 결과를 새로 생성**했다. 정확한 단일 등록 crop만 레퍼런스로 제공하고 공항 배경·조명 및 약 20도 수평 시점 변화를 지시했다. 실제 각도를 측정하거나 정밀 부품·문자·3D 일관성을 보증하지 않는다. 배경 제거·새 부위 표현도 함께 포함된다.

잘못된 옛 파일 별칭을 가리킨 최초 호출 묶음은 경로 오류로 결과를 반환하지 못했다. 최종 경로로 성공한 생성은 4개이며 모두 보존·포함했다. DINO 점수에 따른 재생성·선별은 없다. [최종 프롬프트](generation-plan-v2.json), [호출 경로](generation-receipts.json), [생성 SHA·크기·ROI·프롬프트 SHA 검증](generation-verification.json)에 근거를 남겼다. 원본 생성 PNG는 `/workspace/generated_images/`에 그대로 두고 데이터 폴더에 복사했다.

모든 군에 같은 입력 규칙을 적용한다: EXIF 보정 RGB → 고정 객체 ROI → 최대 변이 80%를 차지하도록 회색128 정사각 패딩 → 기존 `main.py`의 BICUBIC 짧은 변256·center224·ImageNet 정규화. 패딩은 이전 AI 실험의 방법을 재사용했고, 기존 모델 processor는 수정하지 않았다. ROI·선정·제외는 모델 점수 없이 고정했다. 마스크 분리는 하지 않아 이웃 캐리어 일부·매장 배경·바퀴 잘림이 남는다.

모델은 `facebook/dinov2-base`, revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`다. 실행 시 전체 파라미터 동결·eval·inference_mode를 확인하도록 했다. 이미지별 CLS 임베딩 L2 정규화 → ID별 산술평균 → 재정규화 → cosine으로 검색한다. B는 실사와 AI를 같은 비중으로 평균한다. ID별 이미지 max 검색으로 바꾸지 않았다. 동점은 ID 오름차순으로 고정한다.

코드는 Top-1/Top-3, 정답 순위·정답 cosine·최상위 오답 ID/점수·margin, 모든 후보 점수, A→B/C 변화, 개체별 지표와 그래프를 출력한다. threshold는 선택하지 않는다. 검색 오답과 검증된 운영 threshold의 오탐·미탐은 다르므로, 이전 test에서 고른 0.79를 재사용하지 않는다.

## 실행·검증 결과

- Python 3.12.14, PyTorch 2.8.0+cpu, Transformers 4.57.1 설치·import 완료. 초기 미설치 문제는 해결했다.
- 최종 입력 감사 통과: 17개 파일 SHA, ID·레퍼런스 매핑, 출처 분리, C의 ID당 추가 장수 일치.
- 계산·누출 차단·paired 평가·실행 상태 기록에 대한 **22개 단위 테스트 통과**, Python 구문 검사 통과. fixture 벡터·무작위 PNG는 코드 검증에만 썼고 실제 결과로 보고하지 않았다.
- 실제 CLI를 최종 manifest로 실행했으나 Hugging Face `config.json` 요청이 프록시에서 **403 Forbidden**으로 차단됐다. 추가 네트워크 권한으로도 동일했고, 이 세션에는 환경 허용 목록을 수정하는 도구가 없다. 정책을 우회하지 않았다.
- [model-attempt/execution.json](model-attempt/execution.json)에 실패 상태와 `model_forward_executed=false`, `inference_complete=false`를 기록했다. [로그](model-attempt.log)의 모델 로드 실패는 추론 실행이나 성능 측정을 뜻하지 않는다.

## 실효성·원인·파인튜닝 판단

**현재 AI 증강이 유효하거나 무효하다고 결론 낼 수 없다.** A/B/C의 새 cosine·순위가 없으므로 개선·악화 사례, 캐리어별 성능 변화 및 오탐·미탐의 정량 원인 분석은 미실행이다. 이전 44/45를 이번 효과로 대체하지 않는다.

시각 검토로 확인한 설계 한계는 다음과 같다. 회색 등록은 측면, Query는 앞면이고 네이비 등록은 앞면, Query는 상단이라 시점 차이가 크다. 새 생성의 실제 각도 변화는 작거나 불명확하며 원본에서 안 보인 부위는 추정이다. 미세 문자·바퀴·비율의 재표현이 개체 특징을 훼손할 가능성이 있다. 정규화된 crop은 실제 크기 단서를 줄여 같은 디자인의 큰/작은 실물 구별을 어렵게 할 수 있다. 이들은 **관찰·가설**이며 실패 원인으로 실증된 결과가 아니다.

C는 ID별 추가 이미지 수를 맞춰 단순 장수 증가를 비교할 수 있다. 다만 C와 AI의 시점·배경 분포가 완전히 같지는 않아 생성 방식 하나의 순수 인과 효과로 해석할 수 없다. 4실물/3 Query 원본 사진의 작은 동일 세션 개발 표본이라, 추후 수치가 나오더라도 통계적 일반화 주장은 제한해야 한다.

Gallery 보충의 효과가 확인돼도 파인튜닝 효과를 증명하지 않는다. 다음에는 별도 세션·다른 실물의 train/validation/test를 확보하고, 실사만 학습·실사+AI 학습·같은 장수의 추가 실사 학습을 동일 독립 실사 test에서 비교해야 한다. 생성물은 train ID의 train 원본만 참조하고 validation/test 촬영본을 참조하지 않아야 한다. 현재 자료만으로 파인튜닝 필요성·개선 가능성을 확정하지 않는다.

## 재실행과 보존

비교 코드는 `dinov2-carrier-baseline/compare_augmentation.py`에 있다. 모델 네트워크가 허용된 뒤 저장소 루트에서 실행한다. 기존 결과 폴더는 덮어쓰지 않는다.

```bash
.venv/bin/python dinov2-carrier-baseline/compare_augmentation.py \
  --manifest experiments/ai-augmentation-20261029/manifest.json \
  --output-dir experiments/ai-augmentation-20261029/run-01
python -m unittest discover -s dinov2-carrier-baseline/tests -v
```

또는 기존 모델 snapshot 폴더를 `--model-dir /접근가능한/snapshot`으로 지정한다. 로컬 safetensors SHA는 이전 기록의 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`과 일치해야 한다. 환경 허용 목록 변경은 현재 도구로 실행할 수 없어 사용자 환경 설정 또는 모델 복원이 남아 있다.

실사·AI 원본·prepared PNG는 `/workspace/MyCarrier/datasets/ai-augmentation-20261029/`에 보존하고 Git에는 넣지 않는다. 코드·프롬프트·SHA·매핑·입력 감사·미리보기·실패 증거·본 보고서는 Git으로 보존한다. 미디어 백업 `MEDIA_BACKUP.zip`(206,191,605 bytes)에는 원본 JPEG·신규 AI PNG·모델 입력·crop·준비 메타데이터와 생성 도구 원본을 함께 담았다. 압축 안 48개 파일의 SHA를 재검증했다. [백업 해시·복원 안내](media-backup.json)를 참고한다. 현재 `/workspace/MyCarrier` 절대 경로를 전제로 하므로 다른 호스트에서는 경로를 재연결해야 한다. 모델 가중치는 백업에 없다.

완료하지 못한 항목은 실제 DINOv2 A/B/C 추론, 실제 Query별 검색 CSV·성능 그래프·정량 원인 분석, 독립 촬영 세션 검증이다. 입력 준비·테스트 통과를 이 항목들의 완료로 표시하지 않는다.
