# Phase 2 관계 검수·manifest·분할 구현 결과

실행일: 2026-11-02 (Asia/Seoul)  
상태: **도구 구현·테스트·실제 미판정 자료 컴파일 완료. 사람 검수 대기. 세 readiness 모두 false.**

## 구현한 파일과 유지한 경로

- `dinov2-carrier-baseline/review_dataset.py`: prepare/compile CLI, 6종 CSV·구성 해시, 사람 판정 검증, 이미지별 제외/라벨 분리, MPO 대표 프레임, 입력 snapshot, 기존 시트를 재사용하는 정적 HTML.
- `dinov2-carrier-baseline/split_dataset.py`: 실물/제품/누출 그래프 분리, 비전이적 불확실 관계, 대표/보류 평가 후보, 예약, 결정적 분할, 관계 배열·계약·readiness 검증.
- 테스트 4개 파일 추가: review, protocol, safety, regressions. 기존 41개 테스트 파일은 바이트가 같다.
- [검수 입력/실행 안내](phase2_review_usage.md)와 [후속 학습 계약](phase2_training_contract.md)을 추가했다.

별도 웹앱·새 의존성·모델을 추가하지 않았다. 원본 850개, Phase 1 산출물 191개, 기존 Audit/Baseline 코드와 기존 테스트의 SHA-256을 작업 전 snapshot과 대조해 불변을 확인했다. 기존 엄격한 `approved`/승인 manifest/`next_stage_ready`를 변경하지 않았다.

## 실제 입력과 산출물

입력은 기존 `/workspace/datasets/carrier-source`와 `/workspace/carrier-runs/phase1-audit-2026-11-02`다. 모든 원본 SHA·구조·Phase 1 구성과 검수 context를 확인한 뒤 실제 prepare와 compile을 실행했다.

| 항목 | 실제 결과 |
| --- | ---: |
| 원본 ID / 이미지 | 174 / 850 |
| 검증 실물 채택 | 0 |
| 잠정 Proxy 채택 | 0 |
| 기존 제외 | 2 |
| 검수 필요 | 848 |
| 사람이 작성한 새 판정 | 0 |
| 미판정 pHash 후보 | 12쌍 |
| 미판정 MPO 대표 프레임 | 22개 |
| 예약 양식 | 3개, 실제 매핑 미입력 |
| Train / Validation / Test 채택 | 모두 0 |
| 채택 집합의 유효 Negative / Hard Negative / 불확실 쌍 | 모두 0 |
| 원본/Phase 1 보존 | 확인 |

Negative 수 0은 채택된 라벨이 없기 때문이다. 모든 원본 ID가 서로 다른 실물이라는 의미가 아니다. 실제 판정된 실물·제품 관계도 없으므로 이를 생성해 채우지 않았다.

누출 안전상 원본 ID 묶음은 174개이며 크기 최소 2개, 최대 10개다. 이는 **원본 폴더 소속 관계**이며 174개 실물/제품을 검증한 결과가 아니다.

| 그룹당 이미지 수 | 그룹 수 |
| ---: | ---: |
| 2 | 9 |
| 3 | 28 |
| 4 | 44 |
| 5 | 38 |
| 6 | 26 |
| 7 | 17 |
| 8 | 5 |
| 9 | 3 |
| 10 | 4 |

라벨 신뢰도는 850개 모두 미확정(제외 2개 포함)이다. 채택된 `folder_reviewed`/`source_verified`는 0개이며 분할별 신뢰도·출처 구성도 빈 집합으로 보고했다.

## readiness와 차단 사유

| 상태 | 실제 값 | 차단 사유 |
| --- | --- | --- |
| `proxy_ready` | false | 채택 라벨·유효 학습 쌍 없음, 3개 캐리어 예약 매핑 미입력, Validation/Test의 known/unknown 최소 수량 미충족 |
| `physical_reid_ready` | false | 엄격한 실물 승인·평가 데이터 없음, 예약·분할 조건 미충족 |
| `physical_aux_ready` | false | 검증된 독립 촬영 manifest 없음 |
| 기존 Phase 1 `next_stage_ready` | false, 원래 값 유지 | 기존 엄격한 승인 기준 유지 |

분할은 현재 확정할 수 없다. 빈 manifest와 0×0 관계 배열은 차단 상태를 재현하는 산출물이며 학습 가능 표시가 아니다. `validate_training_contract`의 형식/의미 검증 성공만으로 readiness를 대체하지 않는다.

예약을 완료한 뒤 새 사진 촬영이 대기 중이어도 Proxy 준비를 막지 않는 경로는 합성 fixture로 검증했다. 실제 캐리어의 신규 촬영 수집/검증은 아직 수행하지 않았으며, 현재 CLI가 촬영 완료 checkbox만으로 auxiliary readiness를 통과시키지는 않는다.

## 관계·평가·중복 보완

- 제품·누출 그룹이 같다는 이유로 Negative를 제외하지 않는다. 같은 제품의 확인된 다른 실물은 Hard Negative이며 SKU 필드가 비어도 명시적 제품 관계 판정을 반영한다.
- 직접 불확실 쌍과 확인된 동일 실물 alias 전파만 mask에 사용한다. 불확실 chain 자체를 전이하지 않는다.
- 확인된 동일 실물과 상이 실물 판정이 충돌하면 거부한다.
- 모델 점수 이전의 평가 선택을 별도 입력으로 고정한다. 불확실 라벨은 기본 평가 보류이며 대표/보류 입력 후에도 불확실 경쟁 정답·known/unknown이 남으면 실패한다.
- pHash는 자동 중복 판정이 아니다. 반복 뷰로 검수한 경우만 대표화하고 다른 시점은 유지한다. Gallery/Query의 반복 뷰 교차를 차단한다.
- pHash 후보에 제품 판정만 넣어 사진 검수가 끝난 것으로 처리할 수 없다. 채택된 다른 target 간 직접 비교의 실물 관계도 미판정이면 readiness를 차단한다.
- 검증 실물 평가 그룹과 보조 평가 예약 그룹은 Proxy의 모든 분할에서 예약해 프로토콜 간 누출을 막는다.
- SupCon 분모 제외, Triplet mining 전 차단, 무효 anchor/batch 처리는 계약으로 저장했다. 실제 loss/gradient 적용은 검증하지 않았다.

## 테스트 결과

실행 명령:

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
/workspace/scratch/carrier-audit-venv/bin/python -m pytest tests -q --junitxml=/workspace/scratch/phase2-tests-final.xml
```

**86 passed, 0 skipped, 0 failures/errors**. 기존 41개 + Phase 2 45개다. AnyIO pytest 플러그인의 deprecation 경고 1개가 있었다.

검증 범위: 원본/Phase 1 보존, blank 검수 무승인, SHA·ID 구성·경로 라벨 일치, 저신뢰 Proxy/AI 확인/실물 승인 분리, 이미지 제외 우선, MPO primary 명시 승인·보조 프레임 거부, 관계 모순·비전이성·Hard Negative, 평가 모호성, 예약/촬영 상태 독립성, 분할 재현성·부족 수량 차단, 계약의 해시/ID 순서/배열 의미, 필수 Hard Negative 삭제 탐지, 프로토콜 간 누출 차단, 명시적 독립 세션 게이트, 무효 anchor 정적 집계다.

미실행: 실제 PK batch sampling, 실제 SupCon/Triplet loss와 gradient, optimizer/scheduler, DINOv2 추론, Head 학습, 최종 Test, Mac 실행, 실제 캐리어 신규 촬영. 합성 테스트의 검수자·근거는 테스트 전용이며 실제 자료에 반영하지 않았다.

## 사람이 입력할 순서

1. `holdouts.csv`: 실제 3개 캐리어의 기존 C-ID·영상·제품/출처 연결과 예약 근거.
2. `id_reviews.csv`/`image_reviews.csv`: C05/C06/C15/C21 우선 검수 후 나머지 ID의 묶음·출처·라벨 신뢰도. 원본 수정/이동 없이 제외·세부 라벨을 입력.
3. `pair_reviews.csv`: 후보 12쌍과 추가 실물·제품·출처 관계. 모르면 미판정을 유지하거나 동일 실물 가능성을 명시.
4. `frame_reviews.csv`: 22개 MPO 주/보조 프레임 비교 후 대표 프레임 승인 여부.
5. `evaluation_reviews.csv`: 불확실 관계의 대표/보류를 모델 점수 확인 전에 결정.

검수자·날짜·근거는 실제 사람이 입력해야 한다. 원 게시물 URL이 없어도 `folder_reviewed`와 일관성 근거를 갖춘 저신뢰 Proxy로 검수할 수 있으나 `verified_real`/`verified_physical` 자동 승격은 없다.

## 결과 위치와 다음 단계

- [검수 입력 HTML](/workspace/carrier-runs/phase2-review-inputs-2026-11-02/index.html)
- [Phase 1 시트·Phase 2 입력/결과 묶음 ZIP (약 75.67 MiB)](/workspace/carrier-runs/phase2-review-package-2026-11-02.zip)
- [ZIP SHA-256](/workspace/carrier-runs/phase2-review-package-2026-11-02.zip.sha256)
- [ID별 검수 CSV](/workspace/carrier-runs/phase2-review-inputs-2026-11-02/id_reviews.csv)
- [최신 차단 보고서](/workspace/carrier-runs/phase2-review-results-2026-11-02-v2/report.md)
- [최신 summary](/workspace/carrier-runs/phase2-review-results-2026-11-02-v2/summary.json)
- [전체 판정](/workspace/carrier-runs/phase2-review-results-2026-11-02-v2/review_inventory.csv)
- [원본 소속/관계 그룹](/workspace/carrier-runs/phase2-review-results-2026-11-02-v2/graph_groups.json)
- [입력 snapshot](/workspace/carrier-runs/phase2-review-results-2026-11-02-v2/review_inputs)
- [실행·보존·테스트 기록](/workspace/carrier-runs/phase2-review-results-2026-11-02-v2/execution_record.json)

기존 첫 컴파일 결과는 개발 중 preflight 기록이며, 현재 코드와 연결된 최종 산출물은 위 **v2**다. 검수 입력을 채운 후 새 출력 디렉터리로 재컴파일하고 `proxy_ready=true` 및 전체 누출/계약 검증을 확인해야 Baseline 준비로 넘어갈 수 있다.

로컬 검수 묶음은 제공하지만 외부 장기 저장소의 복사본을 확인하지 않았으므로 **외부 백업 완료가 아니다**. 원본 이미지·전체 경로 manifest·시각화·배열은 Git 밖에 보관한다.
