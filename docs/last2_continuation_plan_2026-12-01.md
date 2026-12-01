# Last2 추가 파인튜닝 구현 계획 — 2026-12-01

목표는 **같은 Gallery와 Query에서 기존 Last2보다 Top-1과 mAP를 높이고, Validation에서 정한 운영점으로 새 Test의 FPIR 5% 이하를 지키면서 FNIR을 낮추는 것**이다. 기존 Last2 seed42·epoch3의 체크포인트 SHA-256은 `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`이다. v2 Lock SHA-256은 `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`이다. 연구용 후보를 별도 버전으로 만들고 독립 검증을 통과한 경우에만 채택한다.

## 사전검증 결과

**현재 단계는 데이터 감사, 기준 모델 복원과 ROI 예비 검증까지다.** 새 실물 Test에 쓸 등록·Query 쌍과 Unknown 출처를 확인하지 못했고, 자동 ROI의 낮은 검출률과 잘림 사례가 확인됐다. 새 Train에 채택된 사진은 0장이고 새 체크포인트·Threshold·성능 비교 결과는 아직 없다.

| 확인 항목 | 2026-12-01 실측 |
| --- | --- |
| Drive 폴더 전체 | C138을 제외한 620 ID 폴더, 세션 621개, 이미지 3,046장 및 MOV 4개. 전체 4,291개 항목을 이전 목록과 대조해 추가·삭제·메타데이터 변경 0건 |
| v2·기존 모델 | v2 1,825장과 Drive ID·원본 SHA 기록 연결. Train 1,254장 raw/RGB SHA와 승인된 프레임 정책 재검증. Last2/base/설정 pin 일치 및 MPS 복원 후 Train crop 1장 unit128 출력 검사 |
| 중복 | 바이트·RGB 픽셀 동일 그룹 각각 0개. 이전 pHash 후보 30쌍 재계산, 기존 변형 중복 2쌍(C28/C31)과 의심 1쌍(C94) 기록 재사용. 확인된 C28/C31 쌍은 양쪽 모두 v2 미채택, C94는 한 쪽만 v2 Train |
| 신규 라벨 | 신규 104개 ID 폴더·507장 원본 SHA를 재검사하고 13개 시트를 육안 검수. C523/C584/C616의 동일 실물 가능성, C534의 다른 배경, 부분 뷰·출처 등 33개 폴더를 우선 확인 대상으로 기록. 잘못된 ID나 신규 실물 수를 확정하지 못함 |
| 평가 보호 | v2 Validation/Test·과거 예약 및 원래 평가 배정과 연결된 알려진 194개 ID 폴더의 1,001장을 신규 Train에서 격리. 신규 사진과 그 목록의 exact 또는 pHash 거리 ≤6 연결 0건. 새 폴더의 물리적/출처 분리는 별도 확인 필요 |
| ROI 예비 실행 | 서로 다른 v2 Train ID 40개에서 1장씩 선택. 자동 통과 10/40, 미탐 23, 여러 후보 7. 자동 통과 중 C136은 손잡이만 잡혔고 C361/C393의 잘림도 관찰. 검출률은 이 표본의 값 |
| Mac Studio | M1 Max 32GiB, macOS 26.5.1, torch 2.8.0, 합성 MPS 역전파 성공. ROI probe 동안 관측 driver 최고 1.15GiB, swap 증가 0. 145개 기존 관련 자동 테스트 통과 |

Drive는 이전에 다운로드해 검증한 3,050개 파일의 해시를 사용했다. 현재는 목록과 기존 기록의 ID·이름·부모·크기·수정시각이 일치하는 것을 확인했다. C21의 동일 이름·다른 바이트 두 파일은 Drive ID가 붙은 기존 v2 로컬 별칭으로 각각 검증했다. 507장에는 실제 실물 정답·원촬영/상품 출처가 연결되지 않았다. 10개 추가 유사 뷰 쌍에서 확인한 C518 및 C621의 근접 뷰는 distinct positive로 세지 않는다. pHash나 썸네일 검토만으로 모든 변형 중복이나 오라벨을 배제할 수 없다.

기존 실물 예약 5개 중 C09/C10만 source ID가 확인됐다. 나머지 3개와 새 실물 Known/Unknown 자료가 필요하다. iCloud에서 확인한 기존 교차 촬영 기록은 test6 예비 실험의 결과와 이미 연결돼 있다. Drive의 공항 영상 4개는 Phase 12 원본과 SHA가 일치한다. 네 영상의 보존 프레임을 확인하고 10,461프레임의 기존 탐지·추적 기록을 재사용했다. 영상별 실물 ID나 새로운 평가 성능은 생성하지 않았다.

역사적 기준에서 2장 평균의 v2 Validation은 Top-1 87.23%, mAP 0.906669, FPIR 5.00%, FNIR 37.23%였다. 같은 모델의 source-group 분리 검증은 실제 FPIR 6.67%, FNIR 39.36%였다. 따라서 새 ROI 조건에서 과거 임계값을 고정해서 쓰지 않는다. 독립 평가가 잠기기 전에는 동일 프로토콜을 비교할 새 결과가 없다. [Phase 9 결과](phase9_multigallery_validation_2026-11-18.md)

## 1. 입력 감사와 분할

- Drive `캐리어사진`과 11월 25일의 검수·원격 readback 영수증을 파일 ID·부모·이름·크기·수정시각으로 대조한다. 변경 파일만 재다운로드한다. 기존 v2의 416 ID·1,825장은 Train 254 ID·1,254장, Validation 81 ID·282장, 사용 완료 Test 81 ID·289장이다. 신규 C518–C621의 104개 폴더·507장은 업로드 검수까지 완료된 후보로 취급한다.
- `audits/2026-11-18/v2-finalization/`의 라벨·관계 판정을 재사용한다. 신규 후보는 같은 폴더의 대상·부분 뷰·콜라주·다중 캐리어와 폴더 간 출처/형상 재사용을 검토한다. raw·RGB pixel hash 일치는 같은 자료로 묶는다. 근접 pHash, 본체 구조, 파일명과 출처 증거로 검수 순서를 정한다. 변형 중복은 학습 대표 한 장만 허용하고 원본은 보존한다. 불확실한 ID 관계는 확인자가 근거를 남길 때까지 보류하거나 loss에서 마스킹한다.
- v2 Train을 기존 학습 풀로 가져오고, 승인된 신규 자료만 추가한다. 과거 Phase 5/v2 Test 전체 source ID, 알려진 실물 예약 5개, 재사용 사진·뷰·출처 성분·동일 영상/실물을 제외 목록으로 관리한다. 새 Train/Validation/Test에 동일 실물, 원본/정규화·ROI 픽셀, 반복 뷰, 촬영 세션/영상, 알려진 게시물·제품 성분이 걸치면 보류한다. 승인을 받지 못한 별도 실물 3개의 매핑은 빈 항목으로 남긴다. 원본과 v2 Lock을 수정하지 않는다.
- v2 Validation의 2장 Gallery overlay를 개발 비교에 유지한다. 새 환경 운영점은 필요에 따라 별도 Validation 실물/출처 집합에서 고정하고, 신규 Test는 기존 연구에 쓰지 않은 실물·촬영 세션·출처로 봉인한다. `scripts/phase9_independent.py`의 준비 검사를 재사용한다. 상품 사진 폴더에서 고른 Proxy 테스트는 현장 실물 Test와 구분한다. 동일 검수 표준으로 Known 등록 2장과 별도 세션 Query를 확보하고 Unknown을 여러 실물·조건에서 구성한다. 가능한 기존 미사용 자료를 먼저 찾고, 부족한 분모나 조건만 추가 확보한다.

## 2. 공항 영상 사용 결정

`IMG_4182/4183/4366/4367.mov` 및 Phase 12의 보존 탐지·추적·크롭 기록을 확인한다. 같은 영상에서 단시간 관찰한 구간과 점수 기반 사후 오탐이 이미 기록돼 있다. Track 전환, 두 캐리어가 섞인 박스, 본체 잘림을 확인한 구간은 양성 라벨에서 제외한다. 기존 4개는 저장 결과를 활용할 수 있는 **현장 회귀 자료**로 고정한다. 실물이 검증되지 않은 tracklet 및 그 인접 프레임을 학습에 편입하지 않는다. 새 영상이 확보되면 파일을 자르기 전에 촬영 세션과 실물 단위로 분할한다. 동일 영상의 조각은 한 split에만 속한다.

## 3. ROI와 학습 구현

| 순서 | 작업 | 재사용과 예상 변경 |
| --- | --- | --- |
| 1 | 보호 registry, 검수 manifest, split별 자료와 거절 사유 고정 | v2 loader·Phase 9 gate 재사용. 새 `last2_continuation_data.py`에 추가 manifest 검사 및 ROI 기록 생성 |
| 2 | 승인된 Train에서 YOLO 박스 → 전체 본체 확인 → 서비스와 같은 입력 생성 | `services/carrier_service/auto_roi.py`, `roi.py`, `dinov2_features.Dinov2ImageProcessor` 재사용. 원본 SHA·box·crop 및 input pixel SHA·정책/검출기 SHA 저장 |
| 3 | Train에서만 고정 Last2 ROI 임베딩 생성, Hard Positive/Negative 검수 큐 구성 | 기존 `ImageTrainingModel`과 `head_training.py`의 관계 mask·SupCon 재사용. Train manifest SHA에 후보/승인 목록 연결 |
| 4 | 기존 체크포인트 복원 후 MPS 소규모 probe와 5 epoch 본학습 | 새 `local_last2_continuation.py`에서 기존 `load_checkpoint`, v2 sampler·gradient·동결·메모리 guard를 호출. 기존 결과와 서비스에서 pin한 실행기는 보존 |
| 5 | 같은 ROI로 Baseline/후보 평가·보정 및 독립 Test 1회 | `phase8_open_set.py`, `retrieval_metrics.py`, Phase 10 봉인/ledger 패턴 재사용. 새 평가 entry point가 사용 섹션과 pin 검사 |
| 6 | 가중치 복원, 배포용 패키징, 결과 공유 | `scripts/build_carrier_model_package.py`의 독립 로더와 SHA/CRC 검증 방식 재사용. 새 후보 분리 보관, GitHub에는 코드·집계·작은 검증 영수증 반영 |

ROI는 EXIF 보정 RGB를 기준으로 처리한다. v2의 다중 프레임 파일은 검증된 frame 0 규칙을 유지한다. 현재 서비스의 5% 여백과 256 흰색 canvas를 사용한 뒤 기존 DINOv2 224 center crop·ImageNet 정규화를 적용한다. 기존 자동 정책은 정면 캐리어도 놓쳤고 일부만 검출한 경우가 있었다. 전체 본체·바퀴가 충분히 보이는 사진에서만 승인하고, 부적절한 자동 박스는 Train에서 연구용 검수 좌표로 교정한다. 원본 자체가 부분 뷰이거나 대상이 불명확하면 해당 사유로 제외한다. 모든 승인 경로가 동일한 `prepare_roi` 함수를 거치며 ID별 서로 다른 뷰 두 장 이상과 제외 전후 분포를 확인한다. 고정된 Test에서 발생한 검출 실패는 분모에 포함해 end-to-end 성능을 보고하고, 두 모델에 공통으로 ROI가 있는 부분집합은 분리된 진단 지표로 남긴다.

Hard Positive는 승인된 같은 ID의 서로 다른 뷰 중 cosine이 낮은 후보, Hard Negative는 유효한 다른 ID 중 cosine이 높은 후보다. 낮은 점수의 오라벨·잘못된 crop, 높은 점수의 동일품·중복을 먼저 검토한다. 실물 관계가 미확정인 어려운 쌍은 positive·negative와 SupCon 분모에서 빼고, 승인된 어려운 쌍만 일반 P4×K2 배치에 섞는다. 학습 이미지 전수 coverage와 기존/신규 비율, 유효 anchor·제외 쌍을 기록한다. 임베딩 캐시는 후보 정렬에 쓰고, 파인튜닝은 실제 이미지 그래프를 통과시킨다.

Last2 epoch3의 마지막 두 블록·최종 LayerNorm·128차원 Head를 전부 복원한다. 기존 optimizer 상태는 이어받지 않고 AdamW를 새로 시작한다. 초기 LR `1e-5`, weight decay `1e-4`, SupCon temperature `0.07`, seed 42, 배치 P4×K2, 5 epoch를 시작 조건으로 둔다. 앵커 부족으로 비는 step의 optimizer 갱신을 차단한다. 학습 전·중·후 frozen SHA, 각 trainable 그룹의 finite gradient, 학습 시간과 MPS driver/RSS/swap을 기록한다. 본학습 전에 실제 배치에서 복원·역전파와 메모리를 확인한다. 유료 GPU는 사용하지 않는다.

## 4. 비교와 채택 기준

1. 2장 normalized-mean Prototype과 score-only를 주 비교로 사전 고정한다. 새 ROI 조건이 다른 과거 원본 입력 임베딩은 이 비교의 기준 점수로 재사용하지 않는다. 같은 ROI·Gallery ID·등록 사진·Known/Unknown Query를 두 모델에 모두 적용한다. 기존 저장 결과는 역사적 기준과 input 변경의 효과를 구분하는 데 쓴다.
2. 각 epoch·Baseline의 threshold는 **Validation에서만** `unknown_accepted <= floor(0.05 × N_unknown)`으로 제한하고 FNIR 최소 → F1 최대 → 실제 FPIR 최소 → threshold 높은 순으로 고른다. checkpoint는 해당 운영점의 FNIR → mAP → Top-1 → 빠른 epoch 순으로 고른다. source-group 분리 검증으로 운영점 편차를 확인한다. 같은 Validation에 맞춘 수치와 보정에 쓰이지 않은 Query의 결과를 구분한다.
3. 두 체크포인트·각 threshold·ROI 정책·Gallery/Query·manifest SHA를 봉인한 뒤 새 Test에서 한 번 비교한다. Top-1, mAP, FPIR, FNIR의 분자/분모와 paired 차이를 보고한다. Known의 거절과 오인식, Unknown 오수락, 검출 실패를 기록하고 실물/출처 그룹을 재표본 단위로 사용한다. 예를 들어 독립 Unknown 60회에서 오수락 한 건이 1.67%p이므로 같은 실물의 연속 사진을 늘려 표본 수를 채우지 않는다. FPIR이 5%를 넘으면 threshold 재조정 없이 미충족으로 남긴다. 표본 수와 불확실성 때문에 비교를 단정하기 어려우면 기존 모델을 유지한다.
4. 후보가 동일 조건의 신규 Test에서 **관측 FPIR ≤5%, 낮은 FNIR, Top-1과 mAP 개선**을 함께 보이고 기존 평가 및 DB가 보존된 경우에 채택한다. 가중치·base·설정·입력 정책·복원/수치 일치와 SHA를 팀원용 ZIP에서 검증한다. 기존 데모 교체는 이 검증 결과를 별도로 확인할 수 있게 한다.

진입 기준은 신규 Train 라벨·출처 근거 검수, 알려진 평가 보호 registry와 분할 검사 통과, 새 Test에 필요한 독립 자료 확인이다. 데이터 부족 시 후보·보류 사유와 준비 결과를 기록한다. 새 성능 수치나 채택 모델은 실제 학습 및 봉인 평가 후에만 기입한다.

현재 감사 코드는 `scripts/last2_continuation_audit.py`, ROI 예비 실행은 `scripts/last2_continuation_roi_probe.py`다. [사전검증 집계](../experiments/last2-continuation-2026-12-01/preflight.json)에 입력 및 코드 SHA를 넣었다. Mac의 별도 연구 환경에서 아래 명령을 사용한다. 이미 작성한 영수증이 있는 경우 출력만 새 경로로 지정한다.

```sh
.venv-phase7/bin/python scripts/last2_continuation_audit.py \
  --prior-drive-audit carrier-runs/image-upload-2026-11-25 \
  --current-drive-listing carrier-runs/last2-continuation-2026-12-01/drive-current.json \
  --v2-source-root datasets/phase7-v2-source \
  --output carrier-runs/last2-continuation-2026-12-01/intake-audit.json
.venv-live/bin/python scripts/last2_continuation_roi_probe.py \
  --source-root datasets/phase7-v2-source --count 40 \
  --output carrier-runs/last2-continuation-2026-12-01/roi-probe
```
