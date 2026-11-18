# Phase 9 — 독립 평가 준비 프로토콜

2026-11-18. **평가 설계와 준비 gate를 구현했다. 새 독립 데이터의 수집·검증·평가는 완료하지 않았다.**
현재 범위는 기존 Last2 seed42·epoch3의 Validation 분석과 후속 평가 준비다.
Phase 5 Test·v2 Test를 실행하거나 새로운 독립 자료로 재사용하지 않는다.

## 현재 준비 상태

- 확인한 repository manifest/문서 목록과 로컬 `datasets/`의 최상위는 기존
  `phase7-model-base`, `phase7-v2-source`다. 신규 독립 평가용으로 승인된 manifest는 확인되지 않았다.
- iCloud 프로젝트 최상위의 사진·test 폴더는 내용과 독립성이 확인되지 않았다.
  폴더명만으로 새로운 독립 데이터가 있다고 판단하지 않았으며 이미지·Test 결과를 읽지 않았다.
  이 확인은 전체 파일시스템·Drive·보유 실물 사진의 전수 조사라는 뜻이 아니다.
- 새 독립 manifest에 채택한 사진은 **0장**이다. 빈 템플릿을 복원·수집 완료라고 하지 않는다.
- 기존 실물 총5개 예약을 유지한다. C09/C10은 기존 확인을 연결했고 나머지3개의 source ID는 미매핑이다.
  전체5개의 기계적 제외나 새 독립 실물 실험 준비 완료를 주장하지 않는다.
- 보호 registry는 기존 pin을 통과한 v2 로더를 `verify_images=False`로 실행해 실제 메타데이터에서 만들었다.
  관측된 source ID516개·알려진 source component524개·raw/pixel SHA 각1,965개·view group1,943개를
  보수적으로 제외한다. 미채택 source ID도 포함하며 다른 source/제품 namespace의 성분도 합집합으로 보존한다.
  알려진 메타데이터의 제외 목록이지 모든 웹 원출처나 물리적 동일성의 검증은 아니다.
  실물5개 전체의 mapping coverage는 false이고 현재 gate는 의도대로 **blocked**다.
- 기존 seed42 config의 바이트 SHA를 Phase 8 audit와 대조하고, 고정 v2 전처리와 일치함을 확인했다.
  전처리 canonical SHA `c2ce7bb782f5d96a62150e91d464c799ba6e13a438fe7143671c73ef50535127`를
  실제 `operational-manifest.json`에 채웠다. 빈 템플릿은 초기 준비 기록으로 보존했다.

[발견 범위](../experiments/phase9-multigallery-2026-11-18/independent-preparation/inventory-scope.json) ·
[현재 준비 상태](../experiments/phase9-multigallery-2026-11-18/independent-preparation/operational-readiness.json) ·
[알려진 제외 목록 도출](../experiments/phase9-multigallery-2026-11-18/independent-preparation/known-protection-v1/derivation-receipt.json)

## 고정할 모델과 비교

모델은 Last2 seed42·epoch3, 가중치 SHA
`97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`이다.
추가 학습·다른 seed/checkpoint 선택은 하지 않는다. 전처리도 기존 검증된 설정으로 고정하고
그 설정의 SHA를 manifest에 연결한다. v2 Lock
`519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`는 수정하지 않는다.

주 비교는 **Score-only 1장 등록 vs 2장 등록**이다. 1장은 사전에 지정한 `gallery_order=1`,
2장은 같은 사진과 `gallery_order=2`를 사용한다. 각각 사진의 unit embedding을 구한 뒤,
2장은 평균하고 다시 정규화한 ID prototype 하나로 비교한다. 동일 ID의 여러 사진을
별도 검색 ID로 세지 않는다. 등록2장의 순서·시점은 점수나 Query 성능을 보기 전에 확정한다.

두 방식의 Query는 같은 sample ID·raw SHA·pixel SHA 목록이다. 새로운 촬영에서는 등록과 Query를
처음부터 분리하므로 Query를 등록에 추가하지 않는다. Margin은 다른 ID의 Top-1−Top-2 유사도 차이로
정의한 대조 실험이며 주 결과를 대체하거나 실패 후 선택하는 규칙으로 쓰지 않는다.

## 별도 수집 설계

새 독립 cohort는 기존 Train/Validation/Test와 모든 알려진 실물·출처·제품·중복 연결 성분에서
분리한다. 아직 매핑되지 않은 실물3개를 먼저 식별해 보호 목록을 완성한다.
현재 예약한 실물5개를 별도로 평가하려면 해당 실물의 신원·촬영·사용 범위를 확정한 별도 버전으로
진행한다. 이 준비 gate는 기존 예약자료를 자동으로 승인하지 않는다.

| 항목 | 수집·고정할 사항 | 현재 상태 |
| --- | --- | --- |
| Calibration | 별도 Known/Unknown 실물과 출처 성분, ID당 등록2장과 별도 세션 Query | 미수집·미승인 |
| Sealed evaluation | Calibration과 다른 실물·source component·촬영 세션 | 미수집·미승인 |
| 등록 사진 | 전체 캐리어가 보이는 서로 다른 검수 시점2장, 사전 순서1/2 지정 | 미확보 |
| Known Query | 같은 실물 증거, 등록과 다른 촬영 세션·반복 view group | 미확보 |
| Unknown Query | 어느 Gallery에도 속하지 않는 실물, Known과 다른 ID | 미확보 |
| 보호 registry | 기존 v2 전체·과거 개발 ID·Phase 5 전체 Test ID와 알려진 연결 성분·실물5개 | 알려진 메타데이터 목록 도출, 실물3개 미매핑 |

각 Known ID는 최소 한 장의 독립 Query가 있어야 구조 검사를 통과한다. 실제 수집에서는
각 ID의 서로 다른 Query 촬영 세션을2개 이상 두어 시점·환경 변화를 분석하도록 계획한다.
Calibration과 evaluation의 등록 ID 수는 같게 고정한다. Gallery 규모가 달라지면 최대 유사도와
미등록 오수락 분포가 달라질 수 있으므로 평가 도중 규모를 바꾸지 않는다.

Unknown은 형태·색·브랜드/리브 유사도·크기·커버·부분 가림·촬영 배경·세션 등의 다양성을
가능한 범위에서 기록한다. 확인되지 않은 속성은 `unknown`으로 유지한다. 쉬운 사례만 고르거나
모델 점수를 본 뒤 어려운 사례를 빼지 않는다. 같은 실물의 많은 사진을 서로 독립인 캐리어 수로 세지 않는다.
Known과 닮은 실제 다른 실물이라는 hard-negative 주장은 실물 확인 근거가 있을 때만 사용한다.

실물 동일성, 촬영 출처, 사진 사용 권리, 촬영자/제공자 동의, 개인정보·위치정보 검수,
비합성 원본 여부는 서로 다른 검수 항목이다. 어느 하나의 승인으로 나머지를 승인하지 않는다.
원본은 변경하지 않고 보존한다. 익명화가 필요하면 별도 작업 사본과 변환/해시 연결을 만든다.

## 적은 Unknown 수의 한계와 수량 계획

Unknown Query가60개면 오수락 한 건이 FPIR 약1.67%p다. 이60개가 모두 독립 실물/세션이라는 뜻은 아니다.
후속 수집 목표는 먼저 **각 cohort의 서로 다른 Unknown 실물100개 이상**으로 제안한다.
이는 한 건의 해상도를1%로 만드는 설계 목표이며, 통계적 신뢰나 해당 수량의 확보를 뜻하지 않는다.
각 cohort의 실제 Known/Unknown ID·세션·출처 성분 수를 별도로 보고하고 촬영 가능 범위에 맞춰
최종 수량을 성능을 보기 전에 기록한다.

독립 Bernoulli 시행 n회에서 오수락0건일 때 단측95% 상한은 `1−0.05**(1/n)`이다.
이 이상적인 조건에서5% 이하를 만들려면 최소59회, 10% 이하에는 최소29회가 필요하다.
같은 캐리어·연속 사진·동일 출처의 상관이 있으면 이 단순 계산을 독립 사진 수에 그대로 적용하지 않는다.
오수락이 발생하거나 촬영 분포가 변하면 필요한 수량과 해석도 달라진다.
`phase9_independent.zero_error_upper_bound`는 이 계산만 제공하며 미래 운영 FPIR을 보증하지 않는다.

## 평가 전에 고정할 순서

1. 새 자료의 실물·출처·권리·동의·프라이버시·비합성 원본 검수와 보호 registry를 완성한다.
   선언만으로 독립성을 입증하지 않는다. 원본 바이트와 승인된 RGB 규칙으로 raw/pixel SHA를
   실제 확인한 별도 review 영수증을 만들고 manifest 행 전체의 canonical SHA에 묶는다.
2. 점수를 보기 전에 Calibration/evaluation을 실물·출처 연결 성분 단위로 나누고 등록/Query·view group을
   확정한다. 두 cohort의 physical/source ID·source component·session·view group은 겹치지 않는다.
   cohort 내부에서는 등록/Known Query가 같은 실물이어야 하지만 촬영 session과 반복 view는 겹치지 않는다.
3. 모델·전처리·촬영 범위·Gallery 규모·두 등록 방식·Query cohort·지표·성공 기준을 lock한다.
   현재 Validation 결과를 봤다는 사실과 Phase 8의 모델 선택 이력을 남긴다.
4. 별도 승인 후 새 Calibration에서 각 등록 방식별 score-only threshold를 한 번 정한다.
   FPIR5/10% 상한은 `unknown_accepted <= floor(limit * n_unknown)`으로 적용하고,
   최소 FNIR → 최대 identity F1 → 낮은 실제 FPIR → 높은 threshold 순으로 동률을 해소한다.
   Margin 대조군도 같은 Calibration에서만 정하고 사후에 주 비교로 승격하지 않는다.
5. 모델·각 Gallery 방식·threshold·전처리·Query의 SHA 및 새로운 one-shot ledger를 봉인한다.
   Gallery 구성이 바뀐 경우 이전 Validation threshold가 그대로 유효하다고 가정하지 않는다.
   현재 모델을 더 튜닝하거나 Calibration을 이용해 다른 checkpoint를 고르지 않는다.
6. **새 독립 평가 실행 승인을 받은 뒤** 봉인된 evaluation을 한 번 평가한다. 이 Phase 9의 구현은
   metadata 준비 검사뿐이며 Test 실행기·모델 추론을 제공하지 않는다. 기존 Phase 5/v2 Test는 계속 보호한다.
7. 실패한 목표·불리한 Margin 결과도 같은 표에 보고한다. 평가 결과를 본 뒤 threshold·등록 시점·라벨을
   조정하거나 같은 봉인 자료를 새 독립 검증으로 다시 세지 않는다.

주 결과는 같은 Query에서 Top-1·mAP·identity F1·FPIR·FNIR 및5/10% 목표의 실제 충족 여부다.
FNIR에는 Known의 거절뿐 아니라 오인식도 포함한다. FPIR의 분모는 Unknown Query다.
Query micro 값과 별도로 실물/출처별 오수락, ID 평균 및 paired FNIR 차이를 보고한다.
확실한 ID/source group을 재표본 단위로 삼아 불확실성을 검토하고, 연속 사진을 독립 시행으로 간주하지 않는다.
독립 evaluation에서 관측 FPIR이 제한을 초과하면 "FPIR 제한에서 개선 확인"이라고 쓰지 않는다.

## 준비 gate 사용법과 한계

`scripts/phase9_independent.py`의 gate는 Python 표준 라이브러리로 JSON 세 개만 읽는다.
별도의 `prepare-known-protection` 명령은 기존 v2 로더(Pillow 의존)를 이미지 검증 없이 호출해
고정 CSV/JSON과 pin을 검증한다. 두 경로 모두 모델·이미지·특징을 읽거나 threshold를 학습하지 않는다.
기존 Test의 소속/해시 메타데이터를 제외 목록에 넣는 작업은 Test 추론·결과 분석과 구분한다.
합성 테스트는 실제 독립 평가가 아니다.

- `new-independent-manifest.template.json`: 고정 모델/정책, 전처리 pin, 행 목록과 media review pin.
- `protected-registry.template.json`: 보호해야 할6개 차원의 합집합과 coverage review pin.
- `physical-reservations.template.json`: 예약5개의 명시적 source ID 매핑과 검수 근거.
- `known-protection-v1/known-protected-registry.json`: 실제 locked metadata에서 도출한 알려진 제외 목록.
- `operational-manifest.json`: 위 목록과 기존 config의 검증된 전처리를 연결한 현재 준비 입력. 신규 사진은0장이다.

행마다 `sample_id`, `physical_id`, `source_identity_id`, `source_component`, `capture_session`,
`view_group`, `raw_sha256`, `pixel_sha256`, `cohort`, `role`, `gallery_order`, `reviews`를 작성한다.
`cohort`는 `calibration`/`evaluation`, `role`은 `gallery`/`query_known`/`query_unknown`이며,
`gallery_order`는 등록만1/2, Query는 null이다. `reviews`에는 physical_identity/source_provenance/
rights/consent/privacy/non_synthetic_origin을 각각 `{approved: true, evidence_sha256: ...}`로 연결한다.
승인이 없으면 true를 채우지 않는다. 개인 식별정보와 인증·서명 URL은 작은 Git 증빙에 넣지 않는다.

CLI의 `--expected-*-sha256`은 파일 바이트 SHA가 아닌 **canonical JSON SHA**다.
실제 보호 registry 완성 후에는 검수된 별도 신뢰 pin을 써야 한다. 같은 실행에서 임의 registry의
digest만 계산했다고 coverage 사실이 검증되는 것은 아니다. CLI 결과는 입력 파일의 바이트 SHA도 따로 기록한다.
출력 파일은 새 경로만 허용한다.

알려진 보호 목록의 재현 명령(기존 출력 경로를 보존하고 새 경로 사용):

```sh
.venv-phase7/bin/python scripts/phase9_independent.py prepare-known-protection \
  --repository-root /Users/junu/MyCarrier \
  --bundle /Users/junu/MyCarrier/audits/2026-11-18/v2-finalization \
  --source-root /Users/junu/MyCarrier/datasets/phase7-v2-source \
  --output-dir /tmp/mycarrier-phase9-known-protection-fresh
```

현재 operational manifest의 의도된 차단을 재현하는 명령(종료 코드2):

```sh
.venv-phase7/bin/python scripts/phase9_independent.py \
  --manifest experiments/phase9-multigallery-2026-11-18/independent-preparation/operational-manifest.json \
  --protected-registry experiments/phase9-multigallery-2026-11-18/independent-preparation/known-protection-v1/known-protected-registry.json \
  --holdout-mapping experiments/phase9-multigallery-2026-11-18/independent-preparation/physical-reservations.template.json \
  --expected-registry-sha256 6482780488b06225ba994efc82414aa69c20209339d58d413687b630ff6cfc36 \
  --expected-holdout-sha256 52ef50ecc13ce64f1c11e5283e36effc017e0a851b79a8c4b4c162f232e80320 \
  --output /tmp/mycarrier-phase9-independent-readiness-fresh.json
```

gate가 통과하더라도 `inference_authorized=false`, `media_bytes_verified_by_this_gate=false`,
`truth_of_review_statements_verified_by_this_gate=false`다. 이는 증거가 연결된 메타데이터의 구조 검사이고,
실제 증거 검수·이미지 readback·평가 실행 승인·평가 완료를 대신하지 않는다.
