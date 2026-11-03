# Phase 2 — Proxy 데이터 확정 결과

2026-11-02. **`proxy_ready=true`**. 사용자 확인과 사진 기술 판정을 기존 CSV에 반영하고 실제 원본·Phase 1을 이용해 manifest, 분할, 관계 배열, 학습 계약을 검증했다. DINOv2 추론·Head 학습·최종 Test·RunPod는 실행하지 않았다.

## 실제 수량

원본은 C138을 제외한 **174 ID·850개 파일** 그대로다. Phase 1에서 전부 정상 디코딩됐고, 이번에는 원본 SHA 불변을 확인했다. 전체 850장을 다시 디코딩했다고 기록하지 않는다. 승인한 MPO 22개는 실제 프레임 구조와 RGB 대표 프레임/pixel SHA를 재검증했다.

| 상태 | 이미지 | 원본 ID |
| --- | ---: | ---: |
| 저신뢰 Proxy 채택 | 632 | 121 |
| 제외 | 10 | 3 |
| 검토 필요 | 208 | 52 |
| 엄격한 verified_physical | 0 | 0 |

C05/C142는 채택·제외 양쪽에 포함되므로 상태별 ID 수는 단순 합산하지 않는다. 사용자 라벨 승인 범위는 품질 제외 전 121 ID·633장이며, 이후 C142 7번 1장을 제외해 채택 632장이 됐다.

채택 사진 중 **반복 대표 미사용 7장**을 빼면 실제 학습·평가 분할에 사용하는 사진은 **625장**이다. 대표 미사용은 `split_manifest.csv`의 `split=unused`, `role=repeated_view_representative_not_selected`로 기록하며 원본 삭제나 라벨 제외와 구분한다.

## 적용한 사용자 확인

- 850장 모두 실제 촬영 사진이며 AI 생성 이미지는 없다는 확인을 원본 inventory SHA에 연결했다. AI 여부를 재승인 조건으로 요구하지 않았다.
- 7묶음의 후보 121 ID를 사용자 확인으로 승인했다. 마지막 “나머지 다 혼합없고, 프록시 승인 진행해”는 남은 준비된 5~7묶음 52 ID·317장에 반영했다. 후보 밖 53 ID는 기존 상태를 유지했다(C06 전체 제외, 나머지 52 ID 보류).
- `source_type=unknown`, `evidence_tier=folder_reviewed`, `provenance=reviewed_photo`를 사용했다. URL/게시물/촬영 경로/제품 그룹/실물 ID를 만들어 채우지 않았으며 `verified_real`/`verified_physical`로 승격하지 않았다.
- 기존 C05 5장·C06 4장 제외를 유지하고, “권고안 전체 적용”에 따라 본체 전체가 보관 덮개에 가려진 C142 7번을 추가 제외했다.
- MPO 22개는 “22개 모두 frame 0 승인”을 반영해 RGB frame 0만 대표로 사용한다. 회색 보조 프레임은 추가 표본이 아니다. 원본 SHA·대표 pixel SHA·정책 `reviewed-mpo-primary-rgb-v1`을 저장했다.
- 사진 관계 19쌍을 승인했다: 반복 10쌍, 다른 시점 8쌍, 비중복 1쌍. 반복은 8개 연결 그룹이며 C28/C31은 미채택 그대로다. 채택된 6개 그룹에서 총 7장이 대표 미사용 처리됐다. 대표는 기존 코드의 경로 사전순 첫 사진으로 고정했다.
- C145의 근접 본체/손잡이 전체 뷰와 다른 의미 있는 시점·가림·표현 차이는 유지했다. pHash 값만으로 사진을 제거하지 않았다.
- C15 두 세션은 기존 사용자 확인 동일 실물 관계를 유지한다. C170/C171은 같은 모델·다른 실물 관계를 유지하지만 아직 미채택이다.
- C98/C103은 “서로 다른 실물로 확인”을 반영했다. 사진 비중복 판정과 실물 관계 판정을 분리하고 제품 모델/출처 신뢰도를 자동 확정하지 않았다.

검수 근거·응답 원문·범위·소속 hash는 최종 입력의 `user_confirmations.json`, `batch_review_requests.json`, 경로/SHA가 포함된 CSV에 연결돼 있다. 사진 기술 권고안 원본 SHA는 `2df26fccb9708d9d91c001c20ae29a5288188657a4e3767984295ca00c9cd684`이며 실제 적용 상태는 `technical_review/status.json`으로 구분한다.

## 고정 분할

| 분할 | ID | 사용 이미지 | Known / Unknown | 역할별 이미지 |
| --- | ---: | ---: | --- | --- |
| Train | 73 | 378 | 해당 없음 | 학습 378 |
| Validation | 24 | 119 | 19 / 5 | Gallery 19·Query 76·미등록 Query 24 |
| Test | 24 | 128 | 19 / 5 | Gallery 19·Query 83·미등록 Query 26 |

기존 그룹 단위 60/20/20·seed 42/43/44 정책을 유지했다. 확인된 누출 그룹이 상위 분할을 가로지른 경우 0, 반복 뷰의 Gallery/Query 교차 0, known/unknown 정답 ID 중첩 0이다. 각 반복 그룹은 실제 분할에서 대표 사진 1개만 사용한다. 평가 최소 known≥5·unknown≥5를 완화하지 않았다.

사진/그룹/후보/분할은 모델 점수를 보기 전에 고정했다. 이후 변경은 새 protocol 버전으로 취급한다. 검사는 확인된 그룹과 판정 범위에 한하며, 모든 Proxy가 실제 서로 다른 물리적 실물임을 증명하지 않는다.

## Holdout과 readiness

| 예약 ID | 매핑 | 원본 이미지 | 상태 |
| --- | --- | ---: | --- |
| aux01 | C09 | 7 | 예약 완료·독립 추가 촬영 대기 |
| aux02 | C10 | 3 | 예약 완료·독립 추가 촬영 대기 |
| aux03 | 미촬영 별도 실물 | 0 | 예약 완료·사진 대기 |
| aux04 | 미촬영 별도 실물 | 0 | 예약 완료·사진 대기 |
| aux05 | 미촬영 별도 실물 | 0 | 예약 완료·사진 대기 |

C09/C10의 10장은 모든 Proxy Train/Validation/Test에서 빠졌다. 나머지 3개는 예약 ID만 등록했으며 가상 원본 폴더/사진을 만들지 않았다. 원본 registry의 예약 10장과 채택 pool 내부의 `reserved_images=0`은 집계 범위가 다르다. 추가 촬영 완료는 Proxy 선행조건이 아니다.

| 상태 | 결과 | 사유 |
| --- | --- | --- |
| reservation_complete | true | 5개 예약 완료 |
| proxy_ready | true | 검수·사진 관계·예약·분할·평가 수량·유효 쌍 조건 충족 |
| physical_reid_ready | false | 엄격한 실물 승인 데이터/정식 평가 프로토콜 미확보 |
| physical_aux_ready | false | 독립 신규 촬영·등록/Query 검증 manifest 없음 |
| 기존 Phase 1 next_stage_ready | false | 엄격한 승인 경로를 그대로 보존 |

## 관계·학습 계약

- 전체 채택 121 target의 유효 Negative **7,260쌍**: 확인된 다른 실물 1쌍(C98/C103), 탐색용 Proxy 가정 7,259쌍.
- Train 73 target의 유효 Negative **2,628쌍**은 모두 Proxy 가정이다. 학습 Hard Negative/불확실 쌍은 0이다. 같은 모델의 다른 실물 C170/C171은 미채택 상태라 학습 배열에 들어가지 않았다.
- 제품·실물/Proxy·누출 그룹은 분리돼 있다. 제품이 같다는 이유로 Negative를 제외하지 않았고 같은 색상/플랫폼만으로 그룹을 만들지 않았다.
- 안정적인 ID 순서·관계 배열·manifest/protocol hash 계약 검증은 `valid=true`, identity_count=73이다. 정적 잠재 유효 anchor 378개, Positive/Negative 부재 anchor 0개다. 실제 batch·loss·gradient·optimizer 검증은 실행하지 않았다.
- 후속 SupCon의 불확실 쌍 분모 제외, Triplet mining 전 제외, 무효 anchor/batch 처리는 기존 [학습 계약](phase2_training_contract.md)을 따른다. 현재 불확실 쌍 0이라는 사실이 미검수 전체 실물의 상이성을 뜻하지 않는다.

## 실행·검증·보존

최종 입력은 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r08`, 결과는 `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r08`이다. 사용자 응답 순서대로 r06=대표 프레임, r07=사진 관계/개별 제외, r08=C98/C103 실물 관계를 적용했으며 이전 산출물은 덮어쓰지 않았다.

최종 실제 실행:

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
/workspace/scratch/carrier-audit-venv/bin/python review_dataset.py compile \
  --audit-dir /workspace/carrier-runs/phase1-audit-2026-11-02 \
  --data-root /workspace/datasets/carrier-source \
  --reviews-dir /workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r08 \
  --output-dir /workspace/carrier-runs/phase2-proxy-results-2026-11-02-r08
```

- 자동 테스트는 동일 구현에 실행한 **106 passed, 0 failed/error/skipped** 결과를 유지한다(기존 41 + Phase 2 45 + Holdout 8 + 출처 근거 12). 최종 단계는 CSV 판정 변경이며 전체 pytest를 반복하지 않았다. JUnit 원본/시각과 동일 코드 hash를 결과에 보존했다.
- 최종 실제 데이터에서 승인 구성·19개 사진 관계·22개 프레임·제외 경로·ID 순서·hash·분할·반복 대표·known/unknown·계약·readiness를 자동 검증했다. 별도 읽기 전용 검증도 통과했다.
- 원본/이전 산출물 1,887개 파일 SHA와 기존 Baseline/Audit/41개 테스트를 포함한 코드 9개 파일 SHA 불변을 확인했다. `projects.md`는 기존 내용을 prefix로 보존해 추가한다.
- 원본·Phase 1 결과·기존 Baseline을 수정하지 않았다. AI 이미지와 일반 학습 증강을 추가하지 않았다. 데이터/시각화/대형 산출물은 Git 밖에 있다.
- DINOv2 추론·Head 학습·최종 Test·실제 loss/gradient·RunPod·macOS/MPS 실행은 미실행이다. 외부 장기 백업 복사본은 검증하지 않았다.

주요 SHA-256:

- `protocol.json`: `51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd`
- `training_contract.json`: `98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f`
- 입력 CSV/구성은 `summary.json.input_hashes`, 실제 검증과 근거 파일은 `execution_record.json`을 참조한다.

## 다음 단계와 한계

**데이터 기준으로 Proxy Baseline 단계에 진입할 수 있다.** 기존 `main.py`는 유지했으며 현재 폴더 기반 기존 평가 경로를 사용한다. 새 manifest/역할을 소비하고 Validation 전용 threshold·mAP 등을 처리하는 Baseline 연결은 다음 단계에서 구현/확인해야 한다. 준비된 데이터가 기존 실행 명령에 자동 연결됐다고 기록하지 않는다.

후보 밖 52 ID·208장은 계속 보류하며 C09/C10 예약 10장도 여기에 포함된다. 더 넓은 사용 범위가 필요하면 새 검수 버전으로 처리한다. Proxy 성능은 게시물/폴더 잠정 라벨에 대한 탐색 결과이고 실제 공항 물리적 Re-ID 정확도로 해석하지 않는다. C15에 폴더 세션이 둘이어도 독립 환경 촬영 검증으로 자동 인정하지 않았다. 실제 5개 캐리어의 보조 평가는 추가 촬영·독립 등록/Query를 마련한 뒤 별도로 진행한다.
