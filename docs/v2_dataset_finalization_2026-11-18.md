# MyCarrier v2 데이터셋 확정

2026-11-18 (Asia/Seoul). **별도 Proxy v2를 416 ID·1,825장으로 고정했다.**
모델 학습·Threshold 튜닝·새 Test 모델 추론은 실행하지 않았다.
기존 AGENTS/projects, 11월18일 전수 검수, Phase4/5 결과와 코드·고정 계약을
확인하고 별도 loader/curation/split 버전을 추가했다. 기존 결과와 원본은 보존한다.
GitHub 반영 여부는 후속 Push 검증 기록과 구분한다.

## 실제 분할과 사용 규모

| 분할 | Proxy ID | 이미지 | Known / Unknown ID | Gallery | Known Query | Unknown Query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | **254** | **1,254** | 학습 전용 | — | — | — |
| Validation | 81 | 282 | 64 / 17 | 64 | 158 | 60 |
| **새 Test** | **81** | **289** | **64 / 17** | **64** | **166** | **59** |
| 전체 | **416** | **1,825** | | | | |

Train은 기존 개발97 ID의 **기존 채택497장**과 신규157 ID·757장이다.
이전 Train73/378과 Validation24/119를 새 버전의 Train으로만 재사용한다.
과거 폴더의 미채택·제외·반복 사진을 복구 승인으로 간주하지 않는다.
Validation/Test는 모두 신규 ID이고, Unknown은 각각 신규17 ID로 Gallery에 없다.
ID는 폴더 기반 Proxy 라벨 수이며 전체가 검증된 물리적 실물 수라는 뜻은 아니다.

선택 확장자는 JPG255 / PNG42 / WebP1,366 / HEIC11 / AVIF151장이다.
선택된1,825장 모두 실제 새 loader의 원본·RGB pixel 검증을 통과했다.
분할은 원본을 복사·이동하지 않는 고정 manifest 방식이다.

[최종 이미지·역할 CSV](../audits/2026-11-18/v2-finalization/dataset.csv) ·
[분할 집계](../audits/2026-11-18/v2-finalization/split-summary.json)

## 사용자 판정과 출처 관계

C246/C268, C291/C292, C446/C447의 서로 다른 실물 판정을 반영했다.
후속 답변으로 C36/C381, pastel7개 ID, TUMI5개 ID도 각각 서로 다른 중앙 대상임을
확인했다. 신규35쌍과 과거 C98/C103 1쌍을 보존하며, 기존 미확정32쌍의 마스크는
해제했다. 현재 필수 실물 관계 확인 대기는0건이다.

**C435는 전부 같은 캐리어이며 커버 착탈도 없다는 사용자 정정을 적용했다.**
기존 시각 검수의 흰색 별도 실물·커버 추정은 철회했다. 콜라주2장을 제외한
7장은 Train에 복구했다. 과거 시각 검수 원문은 당시 기록으로 보존하고 새 판정에
원문 답변·현재 사진 SHA를 연결했다.

공통 배경 확인과 촬영자·판매자·인터넷 원출처의 독립성은 구분한다. 알려진
파일명·제품·배경·중복 후보 및 역사적 연결 성분은 동일 분할에 묶었다.
출처 성분은 Positive나 실물 ID 병합을 만들지 않는다. 서로 다른 실물임이 확인된
쌍은 허용 Negative이며, 향후 미확정 관계가 생기면 SupCon Positive/분모와
Triplet mining 전에 제외하는 계약을 유지한다.

[사용자 확인 상세](v2_dataset_review_remaining_2026-11-18.md) ·
[현재 원본에 결속한 판정](../audits/2026-11-18/v2-finalization/physical-confirmations.json) ·
[관계 계약](../audits/2026-11-18/v2-finalization/negative-contract.json)

## 평가 보호와 Gallery/Query 검수

기존 Phase5 Test24 ID의 **전체 현재130장**과 C09/C10 10장, 합계26 ID·140장을
v2 전체에서 제외했다. C37 추가 사진도 포함한다. 라벨·raw/pixel SHA·연결 출처
성분으로 차단한다. C09/C10 포함 실물 총5개 예약을 유지하며, 나머지3개의
source ID는 미매핑 상태다. 임의의 새 ID를 연결하지 않았다.

원래 분할 초안의 평가 후보654장을 추가로 **전수 시각 검수**했다. 일부 확대 확인을
더했으나 모든 사진의 원본 해상도 전수 검수라는 뜻은 아니다. 580장은 전체 대상
몸체가 충분히 보이고, 74장은 부품·상하단 단면·과도한 부분뷰라 평가에서 제외했다.
기존 검수에 flag가 없다는 이유만으로 전체 대상 뷰로 채택하지 않는다.

원래 평가 배정·Known/Unknown 상태는 유지하고, 실제 검수된 사진 중에서만
Gallery를 바꿨다. C190/C308의 반복 뷰 후보는 보수적으로 묶었다.
2개 이상의 서로 다른 유효 뷰가 부족한 C372/C413/C506과 C392/C443/C490은
평가 ID 전체를 제외했다. 새 사진으로 빈자리를 채우거나 평가 ID를 재배정하지 않았다.
Train 추가는 사용자 확인된 C435만 허용했다. 따라서 최종 비율은 ID 기준
약61.1/19.5/19.5이며 비율을 맞추기 위해 검수 조건을 완화하지 않았다.

선택된 평가571장 전부가 명시적 실제 시각 검수 적합 목록에 있다. 같은 ID의
Gallery/Query는 서로 다른 raw/pixel·보수적 view group이다. 독립 촬영 세션이나
모든 원출처를 증명한 것은 아니며 유사 각도도 남는다. Unknown의 새로움과
출처 차단도 현재 검수·연결망 범위의 Proxy 계약이다.

[654장 검수 근거](../audits/2026-11-18/v2-finalization/curation-view-review.json) ·
[고정 배정 근거](../audits/2026-11-18/v2-finalization/split-assignment-plan.json)

## 전체 원본과 제외 사유 정산

현재 수집 snapshot은516 ID·2,539장이다. 기존 ID 폴더851장 중497장,
신규 ID 폴더1,688장 중1,328장을 사용한다. **1,825 사용 +714 미사용 =2,539**다.

| 단계 | 이미지 | 사유 |
| --- | ---: | --- |
| 명시적 제외 | 381 | 평가 예약140, 기존 미채택214, 콜라주7, UI/큰 여백20 |
| 보류 | 45 | 대상 범위20, 단일 전경 대상 불명18, catalogue 실사/출처 불명6, 모호한 부품1 |
| 분할 선택 미사용 | 288 | 평가 부적합·미확인 뷰259, 유효 평가 뷰 부족6 ID의21장, 학습 Positive 뷰 부족5장, 반복 대표 미선택3장 |

추가 시각 검수 탈락74장은 위259장 등에 이미 포함되므로 별도로 더하지 않는다.
학습 뷰가 부족한 C328/C350/C357도 최종 사용에서 제외했다. 대상 범위 보류
C331/C335/C481/C483은 라벨 오류 확정이 아니다. 현재 분할에 넣지 않으므로
필수 관계 질문을 다시 요구하지 않는다. 모든 제외·보류 원본을 그대로 보존한다.

[전체2539장 판정](../audits/2026-11-18/v2-finalization/curation.csv) ·
[제외/보류](../audits/2026-11-18/v2-finalization/exclusions.csv) ·
[분할 선택 미사용](../audits/2026-11-18/v2-finalization/split-selection-exclusions.csv)

## 구현·검증과 재개

새 `v2_data.py`는 JPG/PNG/WebP/HEIC/AVIF를 읽는다. EXIF·RGB·흰색 alpha 합성과
raw/pixel SHA를 검증하며 MPO는 기존 승인 SHA의 frame0만 허용한다.
역사적 loader·전처리·Phase4/5 코드는 바꾸지 않았다. 전처리는 기존
짧은 변256 bicubic → 중앙224 crop → ImageNet 정규화로 별도 고정했다.
새 crop 효과나 성능을 측정한 것은 아니다. 전처리 변경은 별도 버전과 Baseline
Validation 재측정이 필요하며 이번에는 실행하지 않았다.

데이터 계약 자동 테스트 **77개(Loader51 + Builder19 + Curation7)**가 통과했다.
실제 선택1,825장의 raw/대표RGB를 새 loader로 전수 확인했고, 전체 원본2,539장
SHA도 불변이다. 라벨·분할·출처·예약·Unknown·실제 뷰 검수·변조 거부를 검사했다.
다른 경로의 Git index 사본에서도 curation과 builder를 재실행해 동일 lock을
재생성했다. 대형 원본이나 모델이 그 사본에 있는 것으로 간주하지 않았다.

- Dataset CSV SHA: `65a2b87652290a833deb242a6a386f98ec07ebb3328cab377c1d6bf9a159bf1c`
- Protocol SHA: `ca75f36df24e52e53bdb6dd1a4e69308602e302bc28de55d998d6d7d3b4d0a21`
- **Lock SHA: `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`**

검증된 Git checkout과 원래 경로 매핑으로 복원한 raw mirror에서 실행한다.
현재 미러는 `/workspace/datasets/carrier-audit-2026-11-18`이며 원본을 재인코딩하지 않는다.
독립적인 신뢰 근거인 위 lock SHA를 사용한다. 바뀐 lock에서 digest를 자동 산출해
신뢰값으로 대체하지 않는다.

```bash
python -m pip install -r dinov2-carrier-baseline/requirements-v2-media.txt
python scripts/curate_v2_dataset.py
python scripts/build_v2_dataset.py
python scripts/build_v2_dataset.py --verify \
  --source-root /workspace/datasets/carrier-audit-2026-11-18 \
  --expected-lock-sha256 519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3
```

앞의 두 생성 명령은 동일 바이트일 때만 재사용하고 기존 lock 덮어쓰기를 거부한다.
[실제 미디어 검증](../audits/2026-11-18/v2-finalization/media-verification.json),
[테스트 XML](../audits/2026-11-18/v2-finalization/tests.xml),
[다른 경로 재생성](../audits/2026-11-18/v2-finalization/portable-replay.json),
[환경](../audits/2026-11-18/v2-finalization/media-environment.json)을 보존했다.

## LoRA·부분 Backbone 진입 판단과 보관

**데이터 준비는 완료했으며 승인 후 다음 구현 작업에 진입할 수 있다. 즉시 실제
LoRA 학습 명령을 실행할 상태는 아니다.** 기존 실행기는 cached CLS 기반 Head 전용이다.
다음 작업에는 이미지 단위 LoRA/부분 Backbone runner, sampler·관계 마스킹,
gradient/동결 검증, 검증된 공식 가중치 복원·SHA 확인이 필요하다. Backbone 학습을
기존 CLS 캐시로 대신하지 않는다. 실제 장치의 batch·메모리·throughput 검증도
학습 작업에서 해야 하며 이번에는 사용자가 제외한 Mac 사양/MPS 실측을 수행하지 않았다.

이 v2는 주로 웹 사진의 Proxy 평가다. 모든 ID의 물리적 동일성, AI 미사용,
인터넷 원출처 독립성이나 공항 현장 일반화를 검증하지 않았다. Phase5의 Head
Top-1 개선과 FPIR50% 결과도 기존 이력으로 보존하며 새 v2 성능으로 옮기지 않는다.
새 Test는 모델 선택 전에 잠갔고 결과·특징을 만들지 않았다.

Git에는 코드·라벨·분할·작은 검증 증거만 넣는다. 원본·시트·가중치는 넣지 않는다.
원본은 기존 Drive와 Cloud 읽기 전용 미러에 있으며 새로운 독립 원본/모델 백업의
완료를 주장하지 않는다. GitHub Push는 실제 원격 SHA 확인 후 projects와
`git-push-verification.json`에 후속 기록한다.


후속 GitHub 확인: 코드·데이터 판정·고정 분할 payload commit `25b6b8c595bb51c10a9c8efa093b24dcb513d9b1`를
`codex/head-only-finetuning-20261105`에 Push했고 원격 ref SHA가 일치했다.
main은 `d8f1ab5`로 유지했다. [Push 검증 영수증](../audits/2026-11-18/v2-finalization/git-push-verification.json)을
후속 기록으로 보존한다. 원본·모델 업로드나 전체 외부 백업 완료로 확대하지 않는다.
