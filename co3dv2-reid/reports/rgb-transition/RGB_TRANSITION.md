# Phase 2-A — RGB 기본 평가 전환

2026-10-15 · **구현·오프라인 검증 완료, 사람 검수/평가 데이터셋 미완료.** 기존 Draft PR #1과 `phase2/co3dv2-reid-dataset` 사용. DINOv2·YOLO·학습·성능 측정은 실행하지 않았다.

## 결정과 코드 분석

기존 `cli.py pair_quality`는 RGB와 mask를 함께 검증하고 mask bbox·전경 합성 Crop으로 품질 점수/dHash를 계산한다. `review_ready`도 mask pass를 요구한다. `prepare_evaluation.py`의 두 모달리티 역할 선정은 서로 독립적이어서 같은 이미지/역할 비교를 보장하지 않았다. 기존 기능과 결과는 보존한다.

신규 `crop_evaluation.py`는 Evaluation A에서 RGB만 CRC32/SHA-256/디코딩·공식 annotation/중앙 목록과 대조하고, RGB 원본에서 지정한 사각형만 사용한다. mask bbox·전경 점수·전경 dHash를 A에 사용하지 않는다. RGB Crop의 선명도/dHash도 mask와 독립적이며 자동 점수는 사람 품질 판정이 아니다.

Evaluation B는 A의 역할을 고정한 후 mask가 좋은 공통 부분집합을 **한 번만** 투영한다. RGB subset과 Mask subset의 이미지 ID·원본 SHA·실물 ID·역할·split·미등록 여부·ROI·모델·전처리가 다르면 오류다. 전체 A와 작은 B를 직접 비교하지 않는다. 부분집합의 G3/Q8–12가 부족한 그룹은 진단용이며, 완전한 그룹과 Validation/Test의 등록·미등록 구성이 확보되지 않으면 `performance_evaluation_ready=false`다. 이 플래그는 모델 실행/성능 승인과 별개다.

`cli.py build_splits`에는 명시적인 readiness 인자를 추가했다. 기존 호출의 RGB+mask 기본 조건은 그대로이며, 새 A 경로만 mask를 제외한 **사람** RGB/ROI/형태/시점/중복/실물 검수를 사용한다. mask를 가짜 pass로 바꾸지 않는다. 최소 10개 완전 검수 실물 그룹, 미확인 실물 관계·의심 연결 차단, G3/Q8–12, 그룹 split, 미등록 Query 전용, Validation에서만 threshold 결정을 유지한다.

## 적용한 스키마 및 마이그레이션

1. 원본 `approved-inspection/frame-review.csv`, `identity-review.csv`, 이전 AI/ChatGPT 제안 및 `final-preparation/`는 덮어쓰지 않는다.
2. `frame-review.v2.csv` 182행을 **추가**한다. 기존 frame 판정은 `legacy_review_json`에 원문으로 보존한다. 과거 combined reject/accept만으로 새 RGB/Mask 판정을 추론하지 않는다. 새 상태는 전부 pending이고 실물 그룹은 빈칸이다.
3. `sequence-review.v2.csv`는 기존 30개 운영 기록 중 이번 14개를 필드 그대로 복사한 검수 사본이다. 기존 accept는 후보 형태 승인 수준이며 최종 실물 승인으로 바꾸지 않았다. mask_quality의 원래 의미도 보존했다. Hard Negative·물리/중복 그룹을 자동 지정하지 않았다.
4. 각 이미지에 `rgb_status`, `mask_status`, `roi_status`, `view_status`, `travel_status`, `duplicate_status`, `identity_status` 및 항목별 evidence/source·검수자·날짜를 독립적으로 관리한다. 확정 판정은 출처 human과 실제 근거가 있어야 한다. 역할과 실물 그룹도 사람이 입력한다.
5. CSV는 정확한 전체 ID/원본 경로/크기/SHA를 검사한다. 빠진 행·중복·경로 변경·legacy 원문 변경은 차단한다. CLI 반복 실행은 사람 편집 CSV를 보존한다. 페이지 Export/JSON 복원은 별도 입력 사본이며 자동 import하지 않는다.

변경된 검수 CSV는 `--review-csv <새 사본>`으로 읽는다. 최종 export에는 14개 시퀀스 사본과 사람 관계 CSV도 명시해야 한다. 관계는 `identity_status=reviewed`, `human_relation=same/different`, 근거·검수자·날짜가 필요하며 실제 physical_group과 일치해야 한다. pending/uncertain은 확정 대상에서 보류한다. 현재 자료로 최종 export하면 실패한다.

## ROI·전처리·재현성

- RGB 원본 픽셀의 정수 half-open xyxy 사각형, 긴 변 5% 올림 여백(최소 1px), 경계에서 제한, 원본 Crop 종횡비 유지, 회전/리사이즈 없음. RGB/Mask 출력은 무손실 PNG이며 SHA·크기·디코딩을 재검증한다. 원본 RGB/mask는 수정하지 않는다.
- 14개 RGB-only Overview 182장을 확인해 사각형 ROI **AI 제안**을 별도 `roi-proposals.v2.csv`에 기록했다. mask/bbox는 좌표 생성에 사용하지 않았다. 축소 개요의 제안이므로 손잡이·바퀴·태그·경계·배경 비율은 사람 원본 확대 검수가 필요하다. 제안 ROI에 자동 pass를 붙이지 않는다.
- 제안이 없으면 전체 원본은 진단 preview만 제공한다. 전체 원본 ROI는 최종 승인을 차단한다. 사용자는 독립적인 HTML canvas에서 ROI를 그리거나 좌표로 수정할 수 있다. 잘린 원본의 손잡이·본체를 ROI로 복원할 수는 없다.
- B는 같은 ROI에서 mask 임계값 128로 회색 RGB(128,128,128) 배경 제거만 추가한다. mask 누락·손상·빈 전경·크기 오류는 B 진단에 남기며 A Crop은 그대로 생성된다.
- 원본/이전 검수/공식 입력 해시를 고정하고, 계약+검수 CSV+ROI 제안 해시로 파생 버전 폴더를 구분한다. 같은 입력의 출력은 동일하며 다른 검수 입력은 기존 Crop을 덮어쓰지 않는다.
- `dinov2-carrier-baseline/main.py`는 보존했다. 기존 resize256/center224는 길쭉한 Crop의 식별 특징을 다시 자를 수 있다. 계약에는 **Phase 3 공통 letterbox224 제안**을 기록했고 두 비교 경로에서 동일하게 적용하도록 제한했다. 모델 어댑터·추론은 미구현/미실행이며 Phase 3에서 검증할 일이다. 현재 Crop PNG는 원본 ROI 해상도 그대로다.

## 실제 재분석 결과

무결성 재검증 RGB 182 / mask 182, 독립 ROI 제안 RGB Crop 182 / 같은 ROI Mask 진단 182, RGB-only Overview 14개, 원본 개요/RGB Crop/Mask Crop Contact Sheet 42페이지. 픽셀 무결성 통과와 사람 의미 품질 승인은 구분한다.

이전 **RGB 64장·RGB+Mask 33장도 AI 잠정 후보**였다. 새 경로는 182장 RGB 개요 및 독립 ROI·점수/해시를 다시 계산하고, 이전 113개 원본 주요 부위 AI 관찰과 미확인/제외 근거를 보존해 **64장 / 공통 비교 33장**을 유지했다. 새 개요를 봤다는 이유로 미확인 69장을 원본 해상도 합격으로 승격하지 않았다. AI 후보와 실제 사람 승인 수는 다르다.

| 시퀀스 | RGB A 잠정 | 동일 역할 Mask 비교 잠정 | 제안 G/Q | RGB 수량 부족 하한 |
|---|---:|---:|---|---:|
| 188_20330_37693 | 10 | 5 | 3/7 | 1 |
| 188_20349_38443 | 11 | 11 | 3/8 | 0 |
| 247_26504_52260 | 10 | 5 | 3/7 | 1 |
| 31_1262_4177 | 3 | 2 | 3/0 | 8 |
| 402_52476_102859 | 2 | 1 | 2/0 | 9 |
| 403_52904_103279 | 5 | 1 | 3/2 | 6 |
| 407_54893_105739 | 3 | 1 | 3/0 | 8 |
| 420_58281_112667 | 1 | 0 | 1/0 | 10 |
| 422_58640_113583 | 9 | 0 | 3/6 | 2 |
| 428_60218_117493 | 1 | 1 | 1/0 | 10 |
| 480_68481_133013 | 1 | 1 | 1/0 | 10 |
| 48_2727_7938 | 2 | 1 | 2/0 | 9 |
| 501_72095_140314 | 1 | 0 | 1/0 | 10 |
| 50_2955_8874 | 5 | 4 | 3/2 | 6 |

- RGB 수량·면 제안을 동시에 만족: **1개**, `188_20349_38443`. 실제 검수 승인 시퀀스/실물 그룹: **0개**.
- 여러 면 제안 5개(188 두 개, 247, 422, 50_2955). 사람의 시점 다양성 최종 승인 0개. 403은 새 역할 제안의 면 라벨이 앞/뒤뿐이므로 제3면을 다시 확인해야 한다.
- 현재 수량 부족 후보 13개. 이들을 모두 추가 다운로드하겠다는 뜻이 아니다. 407/420/501 **3개 교체 우선 권고**를 유지하며 운영 판정은 변경하지 않는다. 다른 낮은 수량/흐림 후보도 원본 검수 후 교체를 판단한다.
- 데이터 활용성: A는 mask 실패에도 31장(64−33)의 추가 RGB 후보를 유지할 수 있다. 이는 **이번에 새로 늘어난 31장**이 아니다. 이전 AI 분석도 RGB 후보를 따로 집계했고 최종 gate만 mask를 요구했다. 변경 전후 AI 수량 차이 0, 사람 승인 증가 0이다. 실제 활용 증가는 사람 ROI·품질·실물 검수 후 확인한다.
- identity 182프레임/91관계 모두 pending, physical_group/HN 임의 지정 없음. 실제 최종 Gallery/Query/split/manifest 미생성, Phase 2-A 평가 데이터셋 미완료.

## 수집 계획 재검토와 최소 사람 검수

기존 대체 16쌍 계획은 그대로 남겼다. 새 `additional-frame-reassessment.v2.csv`는 먼저 188_20330 **1장**, 247 **1장**, 422 **2장**, 합계 **4장만 사람 RGB 검수 이후 검토**한다. 나머지 기존 12장은 보류한다. 새 4장도 미확인 metadata 계획일 뿐 수신/품질 승인이 아니다. 403은 최소 6장과 제3면이 부족해 기존 계획의 4장만으로 해결된다고 가정하지 않는다. 현재 실제 추가 다운로드 0장·모델 실행 0회다.

첫 검수는 `focused-human-queue.v2.csv`의 **11장**이다. `188_20349_38443` Gallery 제안 **122/73/24**, Query 제안 **1/43/94/111/134/155/173/185**. 역할은 실제 시점·품질 확인 전 미확정이다. 원본 확대에서 ROI/본체/손잡이/바퀴/태그·흐림/노출/가림·배경 비율·연속 중복을 확인하고, B로 쓸 경우만 mask 의미 품질을 추가 확인한다. 13은 1의 유사 대체, 54는 경계 때문에 보류 상태를 유지한다.

그다음 기존 `datasets/co3dv2-approved-inspection/final-preparation/identity-focus/`의 어두운 소프트형 핵심 **3쌍**을 확인한다. 이는 전체 관계 검증 완료가 아니다. 최종 대상으로 선택한 시퀀스 사이의 모든 미확인 실물 관계는 해결하거나 대상 보류로 통제해야 한다. 10개 완전 검수 실물 그룹을 만들기 전 final export·Phase 3 진입을 강행하지 않는다.

## 실제 테스트와 한계

- Python 3.12.14 **47/47**(기존 34+신규 13), Node 22.22.3 **9/9** 통과. 마스크 누락/손상/빈 전경 독립성, ROI 범위·좌표 대응·결정적 PNG, 의미 판정 분리·원문/사람 편집 보존, 미검수/전체 원본 ROI 차단, 동일 비교 집합/역할/실물/split/모델/전처리, 시간/SHA/dHash 중복·실물 누출·미등록 Query 및 최소 그룹 gate를 검증한다. 합성 사람 판정 fixture는 실제 사람 승인을 뜻하지 않는다.
- `tests/verify_rgb_data.py`: 실제 **182 RGB+182 mask** 원본부터 Crop까지 재계산하고 PNG SHA·크기·픽셀을 대조했다. 실제 RGB 한 장의 **임시 사본**에서 mask 누락/손상을 만들어도 RGB Crop bytes/SHA가 일치했다. 원본은 손상시키지 않았다. 공통 비교 33장의 ID/ROI/역할/split 대응과 실제 pending final 차단을 확인했다.
- 기존 원본·검수·파생 자료·Phase 1·DINOv2 베이스라인 **3,054개 파일 SHA 변경 0**. 반복 실행 출력 612개의 결과는 `validation-results.v2.json`에 기록한다.
- 실제 브라우저에서 ROI 좌표 편집, 프레임 왕복 시 입력 보존, CSV 182행 Export/파서 재검증, 진행 JSON 저장→페이지 재시작→복원을 확인했다. 모두 pending인 별도 smoke-test 파일이며 운영 CSV에는 반영하지 않았다. 검수자/날짜·실물 그룹은 자동 입력하지 않았다. GUI console error 0(요청 없는 favicon 404 제외), 포인터 드래그/모바일 입력의 실제 자동 검증은 이번에 수행하지 않았다.
- 실제 사람 ROI/품질/시점/실물 승인, 최종 실제 split 누출 검증, 모델 어댑터·임베딩/검색/성능/threshold, 공항 환경 일반화는 미검증이다.

## 보존·복원

환경은 **로컬 macOS**, 약 9.1GiB 여유 공간 확인. 클라우드 세션 지속성을 확인한 결과로 표현하지 않는다. 원본·마스크·Crop·Contact Sheet·검수 HTML·cache는 Git 제외 `datasets/`에 남긴다. 현재 파생 버전은 `readiness.v2.json`의 `crop_directory`이며 동일 CSV/제안/원본으로 다시 생성할 수 있다. **Git만으로 원본은 복원되지 않는다.**

기존 `cli.py --data-root <원본 루트> --config co3dv2-reid/config-inspection.json export --destination <새 영속 경로>`는 데이터 루트 전체와 SHA inventory를 복사한다. 복사본의 `restore-inventory.json`을 검증한 뒤 복원 경로를 새 `--data-root`로 사용하고 새 report 버전에서 재검증한다. 별도 장치/백업 경로 확보 전 대량 수집은 하지 않는다. Crop·CSV는 Git/원본 SHA와 함께 보존해야 한다. 백업이 없으면 기존 공식 metadata/cache와 고정 `inspection/proposed-frames.json`의 멤버 목록을 Range worker로 다시 확보하고 SHA가 같은지 검사해야 하며 공식 서버의 장기 가용성은 보장하지 않는다. 이번에는 새 원격 다운로드·새 전체 백업 복사는 수행하지 않았다.

Phase 2-B 50개는 확대 목표이며 충분한 최종 평가 표본이라고 보지 않는다. Validation/Test 미등록·Hard Negative 부족, 동일 촬영 배경 편향, 실물 동일성, 장면·카메라 다양성은 Phase 3 전에 다시 판단한다. 기존 기록과 대규모 원본 보존 원칙, main 비수정·Draft 유지·자동 Merge 금지는 유지한다.
