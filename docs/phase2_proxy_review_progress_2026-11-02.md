# Phase 2 Proxy 검수 진행 기록

2026-11-02. 현재 코드·projects.md·최신 Phase 2 결과를 확인하고 기존 검수 도구를 재사용했다. 모델 추론·학습·최종 Test·RunPod는 실행하지 않았다.

**최종: proxy_ready=true. Proxy121 ID·632장 채택, 제외10장·보류208장. 반복 대표 미사용7장 제외 후 실제 분할625장. [최종 결과](phase2_proxy_dataset_final_2026-11-02.md)를 기준으로 한다.** 아래 승인 전 기록은 이력으로 보존한다.

- 사용자 추가 확인: 원본850장 모두 실제 촬영 사진이며 AI 생성 이미지 없음. 원본 inventory SHA에 연결해 `user_confirmations.json`에 원문을 추가했다.
- 새 검수 입력: `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02`. 이전 입력/결과와 원본은 보존한다.
- 모든850개 컴파일 행의 `ai_status=reviewed_no_ai`. 이 사실만으로 Proxy/물리적 실물 라벨을 승인하지 않는다.
- 출처 URL/유형을 모르는 경우 `source_type=unknown`은 `provisional_listing` + `folder_reviewed` + `reviewed_photo`에만 허용하도록 기존 `review_dataset.py`를 최소 수정했다. source_verified/verified_physical, 검수자/근거, SHA, 프레임 승인 조건은 유지한다.
- 신규 `tests/test_proxy_source_evidence.py` 12개 포함 전체 **106 passed**, 실패/오류/생략0. 기존 AnyIO 플러그인 deprecation 경고1개. 기존 Phase 1 41개 테스트는 변경하지 않았다.

## 묶음별 사람 검수

기존 Proxy 후보121 ID·633장을 **18/17/17/17/17/17/18개씩 7묶음**으로 준비했다. 기존 HTML 생성 함수를 재사용해 각 묶음의 원본 시트/현재 상태를 표시했다. 별도 웹앱은 없다. 입력 `review_batches/index.md`에 전체 목록이 있다.

첫 묶음은 C01/C02/C03/C04/C05/C07/C11/C12/C14/C15/C16/C18/C19/C21/C22/C23/C26/C29다. 기존 PNG18개를 실제 다시 확인했다. 원본75장 중 C05 제외1~5를 빼면 후보70장이다. 뚜렷한 추가 주대상 혼합은 관찰하지 못했으나 사용자 확인 전 승인하지 않는다. C07/C11/C12의 MPO12개는 별도 대표 프레임 판정이 필요하다. 이 묶음은 pHash12쌍과 겹치지 않는다.

사용자는 “18개 ID의 Contact Sheet를 먼저 보여줘…문제가 없다면70장을 저신뢰 Proxy로 승인하자”라고 답했다. 이는 시트를 본 뒤 확인하려는 요청이므로 실제 승인으로 적용하지 않았다. 표 대신 각 원본 시트를 다시 개별 표시하며 확인 대기한다. C05 제외5장 및 MPO 별도 판정 조건을 유지한다.

## 승인 전 실제 컴파일

`review_dataset.py compile`을 실제 원본/Phase 1/새 입력에 실행했다. 출력은 `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r00`다.

- 검증 실물0 / Proxy 채택0 / 제외9 / 검토 필요841장. 제외는2 ID에 걸치며 보류는173 ID, 미채택 상태다.
- Holdout 예약5개 완료: C09 7장·C10 3장, aux03~05 사진 대기. 추가 촬영은 Proxy 선행조건이 아니다.
- Train/Validation/Test 채택0, 각 readiness=false. AI 여부는 현재 차단 사유가 아니며, 묶음 승인/유효 학습쌍/평가 최소 수량이 미충족이다.
- pHash12쌍·MPO22개 최종 판정은 보류. 기존 누출 그룹173개·최대10장, 사용자 확인 동일 실물1관계·서로 다른 실물1관계를 유지한다. 채택된 target의 Negative/Hard Negative는0이다.
- 프로토콜 SHA: `1db1959126714fcb4be5dbac869e90963a1a35de17d384631fe6f24e08657396`.

승인 전 스냅샷이므로 학습 데이터 확정 또는 proxy_ready 달성으로 기록하지 않는다. 사용자 확인이 도착하면 그 범위만 기존 CSV에 적용하고 새 결과 버전으로 분할·누출·관계·readiness를 검증한다. 기존60/20/20·seed42/43/44 및 Validation/Test known≥5/unknown≥5 조건은 완화하지 않는다.

## 첫 묶음 승인 반영

사용자가18개 시트를 본 뒤 “모두 혼합없음, Proxy 승인”이라고 확인했다. 그18 ID·70장 범위에만 `provisional_listing`/`folder_reviewed`/`reviewed_photo`/`source_type=unknown`을 기록했다. 출처 URL·물리적 실물·독립 세션·MPO 프레임을 자동 승인하지 않았다. C05 제외5장을 포함한 전체 기존 제외9장 경로 집합은 그대로다.

이전 검수 입력과 결과를 보존하고 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r01`에서 판정을 반영해 `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r01`에 실제 컴파일했다. ID 소속 목록 hash와 경로/SHA에 사용자 승인 원문을 연결하고 결과의 `review_inputs/`에 스냅샷을 저장했다.

| 집계 | 실제 결과 |
| --- | --- |
| 사용자 승인 라벨 범위 | 18 ID·70장 |
| MPO 대표 프레임 보류 | C07 3장·C11 5장·C12 4장 = 12장 |
| 실제 Proxy manifest | 15 ID·58장 |
| 제외 | 2 ID·9장 |
| 검토 필요 | 158 ID·783장 |
| verified_physical | 0 |

ID 수는 이미지 상태별 집계라 C05가 채택/제외 양쪽에 포함된다. C09/C10 10장 및 미촬영 aux03~05 예약5개를 유지했다.

실제 분할은 Train9 ID·35장 / Validation3 ID·11장 / Test3 ID·12장이다. Validation/Test 각각 known2·unknown1로 최소5·5에 미달해 `proxy_ready=false`다. AI·출처·예약은 차단 사유가 아니다. 그룹의 분할 교차0, 반복 뷰의 Gallery/Query 교차0을 검증했다. 이 검증은 현재 확인된 관계에 한하며 미확인 실물 동일성을 증명하지 않는다.

전체 채택15 target의 유효 Negative105쌍, Train9 target의36쌍은 모두 탐색용 Proxy 상이성 가정이다. 검증된 다른 실물로 집계하지 않는다. 학습 Hard Negative/불확실 쌍0, 정적 잠재 유효 anchor35개. C170/C171 관계는 보존됐지만 해당 ID는 미채택이다. 실제 loss/gradient/batch 검증은 실행하지 않았다.

실제 training contract는 `valid=true`, identity_count9이며 입력 스냅샷/hash·보존 검증도 통과했다. 이번에는 코드 변경 없이 실제 CSV/manifest/분할의 통합 검증을 실행했고 전체 pytest는 반복하지 않았다. 같은 코드의 직전 전체 결과는106 passed이며 기존41개는 유지한다. 원본/이전 산출물1322개 SHA 불변과 projects.md의 작업 전 prefix 보존을 확인한다. 실행 상세는r01의 `execution_record.json`이다.

다음17 ID·87장 시트를 실제 확인했다: C30/C34/C35/C36/C37/C38/C39/C40/C41/C42/C43/C44/C45/C46/C47/C51/C52. MPO0개, 기존 pHash는C37 #002↔#004 한 쌍이다. C40/C46의 #001↔#002는 추가 반복 후보 초안이며 `additional_pair_drafts.json`에 경로/SHA로 기록했다. 자동 대표화하지 않았다. 다음 채택 컴파일 전 기존 pair_reviews.csv에 미판정 쌍으로 추가해, 판정 전 readiness를 통과하지 않도록 해야 한다. C51 첫 사진의 스티커/서명과 나머지 사진 묶음도 사용자 확인 때 유의한다. 이17개는 아직 승인하지 않았다.


## 두 번째 묶음 승인 반영

사용자가17개 시트를 본 뒤 “모두 혼합없음, Proxy 승인”이라고 확인해87장에만 저신뢰 Proxy 승인을 반영했다. 누적 라벨 승인은35 ID·157장이며, MPO12장 보류 후 실제 manifest는32 ID·145장이다. 제외9장(2ID)/보류696장(141ID)/검증실물0이다. 상태별 ID 수에는 C05의 채택/제외 중복이 있다.

새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r02` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r02`다. 이전 버전과 원본은 보존했다. C40/C46 #1↔#2를 기존 pair_reviews.csv에 미판정 관계로 추가했으며 대표화하거나 검수자 근거를 만들지 않았다. 기존 pHash12쌍과 별도의 추가후보2쌍이다. C37을 포함한 현재 채택범위3쌍은 아직 미판정으로 readiness를 차단한다.

분할: Train19 ID·81장 / Validation7 ID·40장(known6·unknown1) / Test6 ID·24장(known5·unknown1). 확인된 누출 그룹의 상위 분할 교차0, 확인된 반복 뷰의 Gallery/Query 교차0. 미판정3쌍은 현재 양쪽 모두 Train이지만 별도 반복 그룹 판정 전이므로 반복 누출 부재의 증거로 해석하지 않는다. proxy_ready=false는 미판정 관계와 Validation/Test unknown 최소수량 부족 때문이다.

Negative는 전체496쌍/Train171쌍이며 모두 Proxy 가정이다. Hard Negative/불확실 실물 쌍0, 정적 유효 anchor81개. 계약 검증 valid=true, identity_count19. 원본/이전 산출물1402개 SHA 및 입력 snapshot/hash, 기존9장 제외/5개예약 보존을 확인했다. 실제 loss/gradient·추론·Head 학습·최종 Test·RunPod는 미실행이다. 이번에도 코드 변경 없이 실제 데이터 통합 검증만 실행했고, 같은 코드의 직전106 passed 전체 pytest를 반복하지 않았다.

세 번째17 ID·81장(C53/C54/C55/C56/C58/C59/C60/C61/C62/C63/C64/C65/C66/C67/C69/C70/C71) 시트를 모두 실제 확인했다. MPO0개·기존 pHash0쌍이다. C55/C64/C71의 매끈한 면과 분할 수납면이 동일 본체 앞뒤인지 사용자 확인에 유의한다. C56 #2 비닐 가림과 C66의 제한된 전체 시점도 표시한다. 비슷한 제품 계열만으로 제품/누출 그룹이나 불확실 관계를 자동 생성하지 않았다. 이17개는 아직 승인하지 않았다.


## 세 번째 묶음 승인 반영

사용자 원문 “혼합없음 프록시 승인”을 세 번째 17 ID·81장에만 반영했다. 누적 라벨 승인 52 ID·238장, MPO 12장 보류 후 실제 채택 49 ID·226장이다. 제외 9장(2 ID)·보류 615장(124 ID)·검증 실물 0이다. 기존 제외/예약/엄격 경로를 유지하며 제품·실물 그룹이나 독립 세션으로 승격하지 않았다.

새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r03` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r03`다. Train 29 ID·129장 / Validation 10 ID·45장 / Test 10 ID·52장, 평가 양쪽 known 8·unknown 2다. proxy_ready=false는 미판정 3쌍과 평가 unknown 최소 5 미충족 때문이다. C37/C40은 양쪽 Train, C46은 양쪽 Test unknown_query다. 미판정 후보가 반복 사진이 아니라고 확정한 것은 아니다.

확인된 누출 그룹 교차 0·확인된 반복 뷰 Gallery/Query 교차 0, 입력 snapshot/hash·원본/기존 산출물 1482개 SHA 불변을 검증했다. Negative 전체 1176쌍/Train 406쌍은 모두 Proxy 가정, 학습 Hard Negative/불확실 쌍 0, 정적 유효 anchor 129개다. 계약 valid=true, identity_count29. 실제 loss/gradient/추론/Head/최종 Test/RunPod는 미실행이다. 코드 변경이 없어 직전 106 passed 전체 pytest는 반복하지 않았다. 이번 실제 입력 통합 검증에서 진단용 미판정 집계가 확인된 C15 관계까지 포함하는 오류를 수정한 뒤 모든 검증을 통과했다. production 코드/라벨 변경은 없었다.

네 번째 17 ID·78장 시트를 모두 실제 확인했다: C72/C73/C74/C75/C76/C77/C78/C79/C80/C81/C82/C83/C84/C86/C88/C89/C91. MPO 0, 기존 pHash 5쌍은 앞뒤/잠금측면/힌지측면 차이로 보이는 초안이다. C76의 양면 수납 구조를 사용자 확인 때 유의한다. C81 #1↔#5는 추가 정면 반복 후보로 additional_pair_drafts.json에 경로/SHA를 기록했다. 다음 C81 채택 compile 전에 기존 pair_reviews.csv에 미판정으로 등록해야 하며 자동 대표화하지 않는다. 이 묶음은 아직 승인하지 않았다.


## 네 번째 묶음 승인 반영

사용자 원문 “혼합없음, 승인”을 네 번째 17 ID·78장 범위에만 적용했다. 누적 라벨 승인 69 ID·316장, MPO12장 보류 후 실제 채택 66 ID·304장이다. 제외9장(2ID)·보류537장(107ID)·검증실물0이다. C81 #1↔#5를 기존 pair_reviews.csv에 미판정으로 등록했으며 사용자 라벨 승인을 반복 사진 판정으로 해석하지 않았다.

새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r04` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r04`다. Train40 ID·188장 / Validation13 ID·55장 / Test13 ID·61장, 평가 양쪽 known10·unknown3이다. proxy_ready=false는 현재 선택된 미판정9쌍 및 평가 unknown 최소수량 미충족 때문이다. C37/C46 쌍은 양쪽 Validation Query, 나머지 미판정 쌍은 양쪽 Train이며 현재 Gallery/Query로 나뉘지 않았다. 반복 여부를 확정한 것은 아니다.

확인된 누출 그룹 교차0·확인된 반복 뷰 Gallery/Query 교차0, 입력 snapshot/hash 및 원본/이전 산출물1562개 SHA 불변을 검증했다. Negative 전체2145쌍/Train780쌍은 모두 Proxy 가정이며 학습 Hard Negative/불확실 실물 쌍0, 정적 유효 anchor188개다. 계약 valid=true, identity_count40. 기존9장 제외/5개예약/엄격한 실물 경로를 보존했다. 코드 변경이 없어 직전106 passed 전체 pytest는 반복하지 않고 실제 입력 검증을 실행했다. 실제 loss/gradient/추론/Head/최종 Test/RunPod는 미실행이다.

다섯 번째17 ID·112장 시트를 모두 실제 확인했다: C94/C95/C97/C98/C99/C100/C102/C103/C105/C107/C110/C111/C112/C113/C114/C115/C116. MPO0, 기존 pHash2쌍(C94 #1/#2, C103 #3↔C98 #2)이다. C111 #6의 배경 차이는 혼합 증거로 단정하지 않고 사용자 묶음 확인에 표시한다. C99 #3/#9/#10의 정면 유사 사진은 세 직접 비교를 additional_pair_drafts.json에 경로/SHA로 기록했다. 해당 ID 채택 전에 기존 pair_reviews.csv에 미판정으로 등록해야 한다. 이17개와 모든 새 반복 판정은 아직 승인하지 않았다.


## 남은 세 묶음 일괄 승인 반영

사용자 원문 “이 뒤로는 전부 확인했어. 나머지 다 혼합없고, 프록시 승인 진행해”를 준비된7묶음 중 남은5~7번째52 ID·317장에 반영했다. 후보121 ID·633장 라벨 승인이 모두 완료됐다. 후보 밖53 ID의 기존 판정은 유지했다. MPO12장 대표 프레임 보류 후 실제 Proxy manifest118 ID·621장, 제외9장(2ID)·보류220장(55ID)·검증실물0이다. C05는 채택/제외 양쪽에 포함된다.

새 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r05` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r05`다. 추가 반복 후보는 기존C40/C46/C81/C99의3직접비교/C156 #2↔#3, 총7쌍을 기존 pair_reviews.csv에 미판정으로 등록했다. 현재 전체pair21행은 기존확인관계2행+미판정19쌍이며, 선택된미판정15쌍이 유일한 Proxy readiness 차단이다. pHash나 라벨 승인만으로 대표화·실물 판정을 적용하지 않았다.

Train71 ID·392장 / Validation24 ID·116장(known19·unknown5) / Test23 ID·113장(known18·unknown5). 평가 최소수량은 충족했다. 현재 미판정15쌍은 Gallery/Query로 나뉘지 않았고 확인된 누출 그룹 교차0·확인된 반복 뷰 Gallery/Query 교차0이다. 미판정 반복/실물 관계가 해결됐다는 뜻은 아니다. Negative 전체6903쌍/Train2485쌍은 모두 Proxy 가정, Hard Negative/불확실 실물 쌍0, 정적 유효 anchor392개다. 계약 valid=true, identity_count71.

원본/이전 산출물1642개 SHA, 입력 snapshot/hash·121후보집합/7묶음 승인범위·기존9장제외/5개예약을 검증했다. 코드 변경 없이 실제 데이터 검증을 실행했고 같은 코드의 직전106 passed 전체 pytest는 반복하지 않았다. 실제 loss/gradient·DINOv2 추론·Head 학습·최종 Test·RunPod는 미실행이다.

별도 검수 권고안은 새 입력의 technical_review/proposal.json 및 proposal.md에 저장했다. 22개MPO frame0, 사진관계19쌍(반복후보10/다른시점8/비중복1), C142 #7 본체완전가림 제외, C98/C103의 교차ID 실물관계를 제안했지만 아직 적용하지 않았다. C145 #1/#2는 본체 근접뷰/인출손잡이 전체뷰의 의미 있는 차이로 유지한다. 사용자에게 기술 판정3문항을 요청했다. label 승인만으로이 결정을 만들어 채우지 않는다.


## 사진 기술 판정 확정 및 Proxy 준비 완료

세 응답 “22개 모두 frame 0 승인”, “권고안 전체 적용”, “서로 다른 실물로 확인”을 순서대로 r06/r07/r08에 반영했다. MPO22개 RGB frame0, 사진관계19쌍(반복10/다른시점8/비중복1), C142 #7 추가 제외, C98/C103 confirmed_distinct를 실제 CSV에 적용했다. 원본·나머지 라벨·엄격한 실물 경로는 유지했다.

최종 입력/결과는 `/workspace/carrier-runs/phase2-proxy-inputs-2026-11-02-r08` / `/workspace/carrier-runs/phase2-proxy-results-2026-11-02-r08`이다. Proxy121 ID·632장/제외10장(3ID)/보류208장(52ID)/검증실물0. C05/C142는채택·제외 양쪽이다. 반복 대표미사용7장을 제외한625장으로 Train73 ID·378장 / Validation24 ID·119장 / Test24 ID·128장을 고정했다. 평가 양쪽 known19·unknown5, 사진/프레임 미판정0이다. proxy_ready=true이며 Proxy 차단 사유가 없다.

확인된 그룹 누출·반복 Gallery/Query 교차·known/unknown ID중첩0, 모든 사용 반복그룹 대표1장, 22개 원본/pixel SHA·프레임구조, 원본/이전 산출물1887개 SHA 및 기존코드9파일 불변을 검증했다. 전체 Negative7260쌍은 확인된 상이실물1+Proxy가정7259, Train2628쌍은 모두Proxy가정이다. 학습 Hard Negative/불확실 쌍0, 정적유효anchor378, 계약 valid=true/identity_count73이다. 실제 batch/loss/gradient는 미실행이다.

Holdout5개예약은완료이며 C09/C10원본10장은모든Proxy분할에서제외다. 추가촬영은Proxy선행조건이아니다. physical_reid_ready=false/physical_aux_ready=false/기존Phase1next_stage_ready=false를 유지한다. 같은코드의106passed JUnit과코드hash를보존했고,최종단계전체pytest반복없이실제입력통합검증을실행했다. DINOv2추론·Head학습·최종Test·RunPod·Mac/MPS는미실행이다.

데이터기준Baseline진입가능. 기존main.py는폴더입력방식이므로새manifest/역할/Validationthreshold/mAP연결은후속구현이다. 현재Baseline평가코드연결이나모델평가가완료된것으로기록하지않는다. 자세한수량/보류/신뢰도/실행/한계는최종결과보고서를참조한다.
