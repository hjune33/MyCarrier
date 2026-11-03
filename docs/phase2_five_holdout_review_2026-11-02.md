# Phase 2 — Holdout 5개 예약 및 전체 시각 검수 결과

2026-11-02. 기존 코드·`projects.md`·Phase 2 결과·사용법을 확인하고 기존 CSV/Contact Sheet/정적 HTML을 재사용했다. 별도 검수 시스템은 만들지 않았다.

**실제 상태: 검증 실물 0장, Proxy 채택 0장, 제외 9장, 검토 필요 841장. Holdout 5개 예약은 완료했으나 현재 Baseline에 진입할 수 없다.** 사용자가 판매·상품 사진의 출처와 AI 미사용 여부에 대해 “확인 불가: 이번에는 검수 초안만 작성”이라고 답했으므로 초안을 자동 채택하지 않았다.

## 실행과 보존

- 원본 경로: `/workspace/datasets/carrier-source`. 실제 174개 ID·850개 파일이 존재한다. Phase 1에서 모두 정상 디코딩됐으며 이번에는 850개 SHA를 대조했다. 전체 재디코딩을 다시 수행했다고 기록하지 않는다.
- Phase 1: `/workspace/carrier-runs/phase1-audit-2026-11-02`의 191개 산출물 SHA 불변.
- 이전 Phase 2 검수 입력 32개 파일 SHA 불변. 이전 결과 디렉터리도 덮어쓰지 않았다.
- Audit 3개 모듈·기존 41개 테스트의 2개 파일·Baseline/영상 코드/기존 requirements SHA 불변. 새 학습 의존성은 추가하지 않았다.
- 새 입력: `/workspace/carrier-runs/phase2-five-inputs-2026-11-02`.
- 새 결과: `/workspace/carrier-runs/phase2-five-results-2026-11-02`.
- 초안 원본: `/workspace/carrier-runs/phase2-visual-review-2026-11-02`; 최신 정리본은 새 결과의 `visual_drafts/`에 복사했다.

`review_dataset.py prepare`와 `compile`을 실제 원본/Phase 1에 실행했다. `compile`의 정상 종료는 승인이나 학습 준비 완료를 의미하지 않는다. 원본·Phase 1을 재검증하고 실제 사용자 판정 및 미판정 자료로 manifest/protocol/차단 보고서를 생성했다.

## Holdout 5개

| 예약 ID | 기존 자료 | 이미지 수 | 상태 |
| --- | --- | ---: | --- |
| aux01 | C09 | 7 | 예약 완료, 독립 추가 촬영 대기 |
| aux02 | C10 | 3 | 예약 완료, 독립 추가 촬영 대기 |
| aux03 | 없음 | 0 | 별도 실물 ID 예약, 사진 대기 |
| aux04 | 없음 | 0 | 별도 실물 ID 예약, 사진 대기 |
| aux05 | 없음 | 0 | 별도 실물 ID 예약, 사진 대기 |

현재 `reservation_complete=true`, `reserved_auxiliary_count=5`, `awaiting_photo_auxiliary_count=3`다. C09/C10의 원본 10장은 Proxy Train/Validation/Test 대상에서 예약 제외된다. 미촬영 실물은 `source_state=awaiting_photos`·빈 `source_labels`·`capture_status=pending`으로 등록했으며 가상 원본 폴더나 표본을 만들지 않았다. 다섯 실물의 추가 촬영 완료는 Proxy 준비 조건이 아니다.

예약 registry는 원본 전체를 기준으로 10장을 기록한다. 채택 데이터만 담는 현재 분할은 비어 있어 프로토콜의 `reserved_images`는 0이다. 이 두 수량의 집계 범위는 다르다. 영상·다른 ID와의 연결은 확인된 관계만 추가하며 아직 제공되지 않은 연결을 추정해 채우지 않았다.

## 실제 반영한 사용자 확인

| 대상 | 사용자 답변 | 실제 적용 |
| --- | --- | --- |
| C05/C06 | “다중 대상 9장 제외, 단독 3장 후보 유지” | C05 셀 1~5 및 C06 전체 4장 제외. C05 셀 6~8은 검토 후보 유지 |
| C15 | “같은 물리적 캐리어” | session01/test4–session02/test5 연결에 `confirmed_same`. 출처 승인/독립 세션/verified_physical로 승격하지 않음 |
| C170/C171 | “같은제조사의 같은모델인데 실사용자가 달라.” | 같은 모델·서로 다른 실물 관계 기록. `confirmed_distinct` + `product_relation=same`, 후속 채택 시 Hard Negative 유지 |
| 판매·상품 사진 출처 | “확인 불가: 이번에는 검수 초안만 작성” | 출처 유형·AI 미사용·Proxy/실물 승인을 채우지 않음 |

모든 반영은 실제 경로·SHA 및 ID 소속 hash에 연결된다. 원래 제외 2장을 포함한 총 9장이며 2+9=11장이 아니다. 사용자 답변 원문은 입력의 `user_confirmations.json`과 결과의 `review_inputs/user_confirmations.json`에 보존했다. 검수자·근거를 임의 생성하지 않았다.

## 실제 육안 검토와 남은 판단

174개 Contact Sheet의 850셀을 모두 육안 검토했다. 우선 C05/C06/C15/C21 4개·24셀과 나머지 170개·826셀을 **17개 ID씩 10묶음**으로 정리했다. 시트는 재생성하지 않았으며 PNG 안의 Phase 1 상태와 현재 CSV 상태를 구분한다. 현재 판정은 새 HTML의 표와 CSV를 따른다.

| AI 초안 제안 | ID 수 | 해석 |
| --- | ---: | --- |
| provisional_listing 후보 | 121 | 시각적으로 묶음이 비교적 일관됨. 실제 채택 0 |
| review_required | 46 | 범위·대상·다중 객체·뷰 수 등 추가 확인 |
| excluded 제안 | 5 | C06만 사용자 확인으로 적용. C20/C57/C68/C130은 미적용 |
| reserved | 2 | C09/C10. 별도 미촬영 3개는 원본 ID 174개에 포함하지 않음 |

초안의 출처/제품군 제안은 실제 `source_type`/제품·누출 그룹 판정이 아니다. 전체 이미지의 라벨 신뢰도 집계는 `unreviewed=850`이며, 제외 사유의 확인과 라벨 신뢰도는 별개다. `folder_reviewed`나 `source_verified` 채택은 0이다.

우선 사람 확인 사항:

1. 판매/상품/개인 촬영 폴더의 출처와 AI 미사용 근거. 확인 불가인 자료는 계속 보류한다. URL이 없더라도 실제 검수 근거가 있으면 저신뢰 Proxy 경로를 사용할 수 있으나 이번에는 사용자 요청대로 적용하지 않았다.
2. C20/C57/C68/C130의 미니 가방·비캐리어 제외 제안, C96/C101/C104의 대상 범위 결정. 같은 제품처럼 보이는 다른 ID의 실물 동일성은 추가 근거가 필요하다.
3. pHash 12쌍의 초안 확정. 시각적 제안은 **다른 시점 8쌍·사실상 반복 후보 3쌍(C28/C31/C94)·비중복 1쌍(C98/C103)**이다. 아직 12쌍 모두 실제 판정은 미완료다. pHash나 초안만으로 삭제/대표화하지 않았다. C31은 반복 판정 후 1장만 남을 수 있다.
4. MPO 22개 비교 PNG의 44개 프레임 썸네일을 검토했다. RGB 주프레임과 같은 구도의 회색 보조 프레임으로 관찰돼 frame 0을 제안했지만 대표 프레임 승인은 **0/22**다. 보조 프레임의 기술적 용도·출처는 확정하지 않았고 별도 사진으로 세지 않았다. 이 중 C06의 4개는 제외, C09/C10의 4개는 Holdout이다.
5. 불확실 동일성·게시물·제품 관계와 모델 점수 확인 전 평가 대표/보류 선택. 같은 색상/플랫폼만으로 그룹화하지 않는다. C170/C171은 사용자 확인으로 서로 다른 실물 관계를 유지한다.

입력 방법은 [기존 검수 CSV 사용법](phase2_review_usage.md)에 있다. 초안의 제안 상태를 일괄 승인하지 않고 확인한 항목에만 실제 검수자·날짜·근거를 입력해 새 결과 버전으로 컴파일한다.

## manifest·분할·관계·readiness

| 실제 판정 | 이미지 수 |
| --- | ---: |
| verified_physical | 0 |
| provisional_listing | 0 |
| excluded | 9 |
| review_required | 841 |

검토 필요는 173개 원본 ID에 걸쳐 있으며, C09/C10 Holdout 10장을 빼면 Proxy 검토 후보는 171개 ID·831장이다. 후보 수는 채택 수가 아니다. 원본은 174 ID·850장 그대로 유지한다.

- Train/Validation/Test 및 Gallery/Query/known/unknown 실제 채택은 모두 **0**. 분할별 채택 출처·신뢰도 집계도 빈 상태이며 신뢰도가 높은 것으로 해석하지 않는다.
- 원본 소속 및 확인된 관계를 반영한 누출 그룹 **173개**, 그룹 크기 **2~10장**. C170/C171의 같은 제품 관계로 두 ID의 누출 그룹을 연결했지만 Negative mask로 바꾸지 않았다. 나머지 그룹이 실제 서로 다른 실물이라는 증거는 아니다.
- 사용자 검수 실물 관계는 **confirmed_same 1행 / confirmed_distinct 1행**, 같은 제품 관계 1행. 미판정 pHash 후보 12쌍.
- 채택된 target 사이/학습 배열의 `same_target`, `confirmed_distinct`, `proxy_assumed_distinct`, `uncertain_excluded`, `hard_negative`, `valid_negative`는 각각 **0**이다. C170/C171 관계가 사라진 것이 아니라 아직 두 target을 채택하지 않았기 때문이다.
- 학습 정렬 ID·mask·hash 계약의 형식/연결 검증은 `valid=true`, `identity_count=0`. 잠재 anchor도 0이며 loss/gradient/실제 batch 검증은 미실행이다.

| 상태 | 결과 | 차단 사유 |
| --- | --- | --- |
| reservation_complete | true | 5개 예약 충족. 촬영 대기는 Proxy 차단 사유 아님 |
| proxy_ready | false | 채택 target·유효 학습 쌍 없음, Validation/Test 각각 known≥5·unknown≥5 미충족 |
| physical_reid_ready | false | 엄격한 실물 채택·학습/평가 수량 없음 |
| physical_aux_ready | false | 독립 신규 촬영/등록/Query 검증 manifest 없음 |
| 기존 Phase 1 next_stage_ready | false | 기존 엄격 경로 그대로 보존 |

현재는 검수 입력과 차단 상태를 담은 manifest/protocol을 생성한 상태다. 학습용 분할을 최종 확정한 것으로 기록하지 않는다. 유효한 채택 데이터를 확보하고 기존 60/20/20·seed 42/43/44·누출/평가 후보/대표 뷰/유효 쌍 검증을 통과하면 Proxy Baseline 준비로 넘어갈 수 있다. 물리적 Re-ID 및 공항 정확도 주장과는 별개다.

## 변경 파일과 검증

- `review_dataset.py`: 5개 자리 표시자·`source_state` 입력, 구형 CSV를 수정하지 않고 읽는 호환 경로, 실제/미촬영 예약 검증.
- `split_dataset.py`: 예약 수 5개, 미촬영 예약·기존 자료 연결 그룹·registry/count 저장. 사진 대기와 Proxy readiness 분리.
- `tests/test_holdout_five.py`: 2existing+3awaiting, C09/C10 모든 Proxy fold 제외, 구형 header/3개 입력, 잘못된 매핑/촬영 상태, 기본 미승인 양식 회귀 검증.
- 기존 Phase 2 테스트 fixture의 예약 구성을 새 정책에 맞췄다. 기존 41개 테스트·엄격한 라벨/출처/프레임 승인 조건은 완화하지 않았다.
- 사용법·README·이 보고서와 `projects.md`를 갱신했다.

실행 명령:

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
/workspace/scratch/carrier-audit-venv/bin/python review_dataset.py prepare \
  --audit-dir /workspace/carrier-runs/phase1-audit-2026-11-02 \
  --data-root /workspace/datasets/carrier-source \
  --output-dir /workspace/carrier-runs/phase2-five-inputs-2026-11-02
# 이후 실제 사용자 확인과 명시적 미승인 AI 초안을 CSV에 기록했다.
/workspace/scratch/carrier-audit-venv/bin/python review_dataset.py compile \
  --audit-dir /workspace/carrier-runs/phase1-audit-2026-11-02 \
  --data-root /workspace/datasets/carrier-source \
  --reviews-dir /workspace/carrier-runs/phase2-five-inputs-2026-11-02 \
  --output-dir /workspace/carrier-runs/phase2-five-results-2026-11-02
/workspace/scratch/carrier-audit-venv/bin/python -m pytest tests -q \
  --junitxml=/workspace/scratch/phase2-five-tests.xml
```

JUnit 실측 **94 passed, 0 failures, 0 errors, 0 skipped**. 기존 41 + 종전 Phase 2 45 + 신규 8 검증이다. 실제 빈 training contract 형식/hash 검증과 원본·Phase 1·이전 입력 SHA 보존도 확인했다. 정상 디코딩이나 빈 계약 통과를 라벨 검수·학습 성공으로 간주하지 않는다.

주요 hash:

- `protocol.json`: `c562aedb63d01d0bc868e556dad0fdfb7b11a30e2f828658476210ff4e99f006`
- `training_contract.json`: `c8c530f22a8da63ef38955e6aba3a02d3ed84600e11b8b8aad53235b9bbc7239`
- 입력 CSV/구성 hash 전체는 실제 `summary.json`의 `input_hashes`, 실행/보존/초안 hash는 `execution_record.json` 참조.

DINOv2 추론·Head 학습·최종 Test·실제 loss/gradient·RunPod·macOS/MPS 실행·신규 촬영은 수행하지 않았다. 데이터/시각화/대형 산출물은 Git 밖에 두었다. 로컬 묶음이나 SHA 검증은 외부 장기 백업 완료가 아니며, 외부 복사본은 확인하지 않았다.
