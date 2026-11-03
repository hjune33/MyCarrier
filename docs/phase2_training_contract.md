# Phase 2 → 후속 Head 학습 계약

이 문서는 데이터·관계 배열의 계약이다. Phase 2에서는 DINOv2 추론, SupCon/Triplet loss, gradient, optimizer 동작을 실행하지 않는다.

## ID와 해시 연결

학습 manifest의 canonical target ID를 사전순으로 고정한 `train_id_order.json`과 NxN boolean 배열 `train_relations.npz`를 사용한다. `training_contract.json`은 manifest·ID 순서·관계 그래프·protocol·배열 파일의 SHA-256과 구현 버전을 연결한다.

후속 loader는 먼저 `proxy_ready=true`를 확인한 뒤 `validate_training_contract`를 호출하고 실험 설정에 고정한 예상 protocol/manifest SHA를 전달한다. 계약 형식 검증이 성공해도 빈 학습 데이터나 readiness 차단을 무시하지 않는다. ID 순서를 추측하거나 파일 hash 불일치를 무시하지 않는다. 학습에는 `role=train` 행만 사용한다. Prototype 검색의 정답·후보와 loss용 관계 배열은 같은 버전의 manifest를 참조해야 한다.

| 배열 | 의미 |
| --- | --- |
| `same_target` | 확인된 동일 실물 alias를 반영한 target 동일성 |
| `positive_candidate` | ID 수준의 Positive 후보. 같은 이미지/반복 뷰 자기 복제를 허용하는 sample mask가 아님 |
| `negative_allowed` | target이 다르고 직접/alias 전파된 불확실 쌍이 아닌 경우 |
| `uncertain` | 동일 실물 가능성이 남은 쌍. 불확실 관계 자체는 비전이적 |
| `hard_negative` | 같은 제품이면서 서로 다른 실물임이 확인된 유효 Negative |

제품·출처·누출 그룹이 같다는 이유만으로 Negative를 제거하지 않는다. 확인된 동일 실물 내부에 상이 실물 판정이 있거나, 같은 쌍에 모순 판정이 있으면 컴파일을 거부한다. 일반적인 다른 Proxy 라벨의 Negative는 `proxy_assumed_distinct`이며 실물 증명이 아니다.

## SupCon

배치 sample ID를 고정된 학습 ID 인덱스로 변환한다. Positive는 같은 target의 서로 다른 유효 view이며 자기 자신은 제외한다. 불확실 쌍은 **Positive mask와 대조 분모 모두에서 제외**한다. 단순히 Negative 항의 가중치를 0으로 하면서 분모에 남기는 방식은 계약 위반이다.

## Batch-hard Triplet

mining 전에 불확실 쌍과 동일 target을 Negative 후보에서 제거한다. 허용된 Negative 안에서만 가장 어려운 예를 고른다. 확인된 다른 실물의 동일 제품 비교를 제품 그룹 때문에 제거하지 않는다.

## 무효 anchor와 batch

- 서로 다른 유효 Positive view가 없거나 유효 Negative가 없는 anchor는 loss 평균에서 제외한다.
- 집계는 Positive 부재·Negative 부재·둘 다 부재·유효 anchor를 구분한다.
- 유효 anchor 수를 loss 평균의 분모로 사용한다.
- 유효 anchor가 0인 batch는 backward·optimizer update·update 기반 scheduler step을 건너뛰고 해당 건수를 기록한다. 이전 batch gradient가 재사용되지 않도록 후속 학습 코드에서 검증한다.

Phase 2의 `static_anchor_summary`는 전체 학습 후보를 기준으로 한 잠재 가능성이다. 실제 PK sampler의 배치 구성·skip 횟수·수치 안정성·gradient를 검증한 결과가 아니다. `loss_gradient_tested=false`, `actual_batches_evaluated=false` 표기를 유지한다.

## 후속 학습 구현에서 추가할 테스트

실제 loss/gradient 테스트는 다음 단계에서 수행한다: 불확실 항이 SupCon 분모에서 완전히 사라짐, Triplet mining 전 차단, 같은 제품의 확인된 다른 실물의 gradient 기여 유지, 무효 anchor/batch의 평균·optimizer/scheduler 처리, checkpoint/manifest/ID 순서 일치 및 Backbone 동결. Phase 2 배열 검사를 이 테스트들의 완료로 기록하지 않는다.
