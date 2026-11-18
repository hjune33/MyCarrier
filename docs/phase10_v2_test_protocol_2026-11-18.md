# Phase 10 — 고정 v2 Test 최종 평가 프로토콜

2026-11-18 (Asia/Seoul). 이번 사용자 요청은 **고정 Last2의 v2 Test 추론1회**를 승인한다.
기존 Phase 5 Test 재실행·추가 학습·모델/threshold/Gallery 정책의 사후 변경은 포함하지 않는다.
결과를 확인하기 전에 아래 조건과 기계 판독 JSON의 SHA를 고정한다.

## 데이터와 비교

- v2 Lock: `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`.
- 원래 Test81 ID·289장: Gallery64·Known Query166·Unknown59.
- 별도 overlay는 Phase 8/9와 같은 최소 raw SHA Known Query1장/ID를 두 번째 등록으로 선택한다.
  선택 사진·같은 반복 view group을 양쪽 Query에서 제외한다. 원래 Lock/라벨/역할은 수정하지 않는다.
- 주 비교: 1장64사진 vs2장128사진, 모두64 ID prototype, 동일 Known102·Unknown59 Query.
- 정규화된 각 사진 임베딩의 평균을 다시 정규화한다. 사진 수를 검색 ID 수로 늘리지 않는다.
- 12 ID(C180,C224,C343,C374,C414,C415,C425,C427,C429,C462,C507,C510)는 등록 후 남은 Known Query가 없다.
  Gallery distractor는 유지하고, Known 지표에 포함되지 않는 사유를 기록한다. 임의 사진 보충은 없다.
- 원래 Known166 결과는 context-only다. Known102와의 차이를 다중 등록의 효과라고 하지 않는다.
- Known/Unknown 및 Train/Validation/Test의 알려진 ID·출처 연결·raw/pixel·반복 view 누출을 검사한다.
  같은 ID의 등록/Query는 같은 실물 후보를 의도한 것이므로 그 source label 공유 자체를 금지하지 않는다.

## 모델과 고정 운영점

모델은 기존 Last2 seed42·epoch3이며 checkpoint SHA는
`97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`다.
고정된 공식 base·기존 config·전처리·학습 코드 SHA를 확인하고 모든 parameter를 동결한다.
Validation282의 새 복원 예측과 고정 threshold의 수락 여부를 기존 결과와 비교한 뒤 Test를 시작한다.
이 복원 확인에서 threshold를 다시 맞추거나 checkpoint를 고르지 않는다.

| 등록 | Validation FPIR 목표 | 고정 score threshold |
| --- | ---: | ---: |
| 1장 | 5% | 0.7094194513137506 |
| 1장 | 10% | 0.6890006260622897 |
| 2장 평균 | 5% | 0.7254211227258719 |
| 2장 평균 | 10% | 0.7070059653125683 |

Score-only의 `top1 cosine >= threshold`를 적용한다. Test sweep·재보정·Margin 대조·등록 정책 재선택은 없다.
Test Unknown은59장이므로 실제5%/10% 충족은 최대2/5건 수락이다. 기존 threshold에서3/6건이면
5.08%/10.17%로 목표를 초과한 것으로 그대로 보고한다.

## 실행과 1회 보호

Mac Studio 로컬 MPS·float32·batch8을 사용한다. 유료 GPU·숨은 CPU fallback·watermark 해제는 금지한다.
MPS driver10GiB 또는 시작 대비 swap1GiB 증가 시 중단한다. 모델 상태는 추론 전후 SHA로 확인한다.

v2 Test289장 각각을 모델에 한 번 전달해 저장하고, 두 등록 방식과 두 threshold는 같은 벡터를 공유한다.
batch마다 독점적 NPZ를 fsync하고, 2개의 안정된 guard를 생성한 이후에는 새 출력 경로에서도 재추론하지 않는다.
부분 실행도 guard를 삭제하거나 초기화하지 않는다. 모든289행이 저장돼 있다면 해시가 연결된 이벤트와
NPZ의 SHA·행 순서·128차원·정규화를 확인해 저장 벡터만 복구/분석한다. 누락 행을 다시 추론하지 않는다.

첫 준비 JSON은 동시 기록 회귀 테스트에서 발견한 문제를 수정하기 전의 기록으로 보존한다.
실제 실행에 사용할 최종 JSON/SHA와 자동 테스트 결과는 별도 준비 영수증으로 연결한다.
Test 모델 추론이 시작되기 전의 코드 수정만 허용한 것이며, 결과를 보고 조건을 바꾼 것이 아니다.

## 결과와 주장 범위

Top-1/mAP는 Known Query만 집계한다. ID당 prototype 하나이므로 AP는 정답 ID 순위의 역수다.
identity F1은 잘못 수락한 Known을 FP와 FN 양쪽에 포함한다. FPIR은 Unknown 수락 비율,
FNIR은 Known의 거절·오인식 비율이다. 고정 threshold별 실제 FPIR 목표 충족 여부도 함께 보고한다.
양쪽 Query의 정답 수락 개선/악화, 기존 오수락 해소/새 오수락을 paired로 분리한다.

오탐·미탐 분석은 저장 결과와 사전 고정 운영점에서 수행한다. 이후 사진 검토는 원인 후보를 설명할 수 있지만,
정책·threshold·라벨·평가 목록을 바꾸거나 시각적 원인성을 확정하는 근거로 쓰지 않는다.

이번 Test는 개발에 사용하지 않았던 **고정 Proxy Test**다. 새 실물·독립 세션·모든 촬영자/인터넷 원출처의
독립성이 입증된 자료는 아니다. C09/C10과 식별된 실물 예약은 보호하고, 나머지3개 source ID 미매핑의 한계를
유지한다. 실제 공항·사용자 실물5개 성능이나 서비스 배포 품질을 이번 수치만으로 주장하지 않는다.
