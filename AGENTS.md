# MyCarrier 작업 연속성

이 저장소는 DINOv2 캐리어 재식별 연구 코드와 연구 기록이다. 사용자 지시를 우선한다. 2026-11-05 Phase 4 요청으로 Head-only 학습이 허용되었다. DINOv2 Backbone은 완전히 동결하고 Train 73 ID·378장의 기존 CLS 캐시로만 Head를 학습한다. Validation은 모델·threshold 선택에만 사용한다. Test 추론·평가는 별도 승인 전까지 실행하지 않는다. Test 파일의 해시·소속을 읽는 무결성 검증은 모델 평가와 구분한다.

## 작업 시작과 복원

- `projects.md`, 최신 `docs/` 복구 보고서, 실제 Git 상태와 적용되는 하위 `AGENTS.md`를 먼저 읽는다. 채팅 요약·과거 완료 문구는 현재 파일의 존재와 무결성을 보장하지 않는다.
- 현재 Cloud 환경·네트워크 정책과 실제 실행 장치를 확인한다. 새 작업이나 환경 변경이 Git 밖 파일을 자동 복사한다고 가정하지 않는다. 상속된 프록시·인증·TLS 검증을 보존하고 비밀 값은 출력하지 않는다.
- 원본은 `/workspace/datasets/carrier-source`, 대형 산출물은 `/workspace/carrier-runs`, 모델은 검증된 별도 경로에 둔다. 폴더가 없으면 빈 폴더나 임의 샘플을 복원 성공으로 취급하지 않는다.
- Drive의 기존 폴더·ID·원본 파일명·바이너리 바이트를 보존한다. Drive ID/부모/크기와 제공된 경우 provider MD5, 다운로드 후 로컬 SHA-256을 기록한다. provider checksum이 도구에서 빠지면 그 사실을 명시하고 로컬 digest를 provider digest로 표시하지 않는다. MPO는 원본을 유지하며 승인된 RGB frame 0 규칙을 별도로 적용한다. 원본 이미지를 재인코딩하지 않는다.
- `scripts/recover_project.py restore`는 검증된 로컬 staging plan을 받아 독점적·원자적으로 복사하며 기존 파일은 일치 여부만 검사한다. 외부의 `file_uri`를 로컬 경로로 간주하거나 인증 다운로드 URL을 소스 파일에 저장하지 않는다.
- 850장이라는 수량만으로 이전 데이터와 같다고 주장하지 않는다. 이전 `review_inventory.csv`의 원본 SHA/경로와 비교해야 과거 데이터의 바이트 동일성이 확인된다. 기존 174개 폴더와 C138 부재도 근거 없이 만들어 맞추지 않는다.
- 역사적 Phase 1 `inventory.csv` SHA `e2ffe6364aa7d4c43fe60de79591ca440388d2b745c271d19041d69c2bcecda7`의 정확한 재현도 원본 바이트 검증 근거다. `recover_project.py restore/inventory --historical-inventory CSV`는 CSV pin과 전체 경로·파일 크기·raw SHA-256을 비교한 뒤에만 `historical_phase1_byte_identity_verified=true`를 남긴다. 이 증빙 CSV를 작은 Git 백업에도 포함하면 다음 환경에서는 contact sheet 전체를 다시 그리지 않고 동일 원본을 검증할 수 있다. 이 선택지가 없으면 해당 상태는 false로 유지한다.

## Phase 2와 실험의 정체성

- 최종 r08 protocol SHA는 `51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd`, contract SHA는 `98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f`, review inventory SHA는 `fe9aa83af3aecfe08a5c90dfcc9f94a6993899aedcbb73158b0da4614fe56a21`이다.
- 과거 `proxy_ready=true`를 현재 입력에 복사하지 않는다. 해시·manifest·검수 입력·원본 연결을 기존 `baseline_data.load_phase2_dataset`으로 검증한다. `scripts/recover_project.py verify-phase2`는 이 검증을 통과해야 다음 단계 입력을 허용한다.
- 위 gate는 과거 r08의 정확한 복원 경로다. 회수할 수 없는 메타데이터만 재구축한 새 버전은 `proxy_baseline.py --recovery-contract`의 별도 증거 경로를 사용한다. 고정 source map SHA·850개 Drive ID/이름/경로/크기·재연한 6개 검수 CSV·새 protocol/contract/inventory SHA·proof SHA를 검증하며 기본 r08 pin은 완화하지 않는다. 결과에는 `dataset_identity=reconstructed_recovery_version`, `historical_manifest_byte_equality_verified=false`를 남긴다. 새 버전을 과거 파일의 바이트 복원으로 기록하지 않는다.
- 고정된 73/24/24 ID와 378/119/128장, seed 42/43/44만으로 과거 분할을 재생성하지 않는다. 검수·관계·경로 매핑이 누락되면 누락 항목으로 기록한다. 정확한 파일 복원과 과거 근거로 만든 새 버전의 재구축을 구분하며 새 버전을 과거 해시로 표시하지 않는다.
- 새 검수는 복구되지 않은 항목에 한정한다. 불확실한 실물 동일성이나 이미지 매핑은 임의로 승인하지 않는다. 기존 사용자 승인 근거를 재사용할 수 있으면 출처와 적용 범위를 연결한다.
- Baseline은 공식 `facebook/dinov2-base` 가중치 SHA/revision을 검증해 재사용하고 Backbone을 동결한다. 기존 전처리와 MPO 규칙을 유지한다. Train 378장과 Validation 119장만 CLS 캐시에 넣으며 threshold와 지표는 Validation에서 결정한다. Proxy 성능을 공항 실물 Re-ID 정확도로 해석하지 않는다.
- 원본·라벨·기존 결과를 덮어쓰지 않는다. 재실행은 새로운 버전의 출력·캐시 경로를 사용하며 합성 테스트와 실제 pretrained 추론 결과를 구분한다.
- Phase 4는 Linear/MLP와 SupCon/Triplet을 여러 seed로 비교한다. 불확실 쌍을 SupCon 분모와 Positive에서 제외하고 Triplet mining 전에 차단한다. 유효 anchor가 없는 batch에서는 gradient·optimizer·scheduler update를 건너뛴다. 이미지 증강이나 AI 이미지를 추가하지 않는다.
- Hard Negative Top 30은 Train의 허용된 Negative에서만 후보를 추출한다. 유사도 순위는 실물 관계의 증명이 아니므로 사용자 검증 전 기존 라벨·관계 계약에 반영하지 않는다. 유료 GPU나 RunPod 자원은 별도 승인 없이 생성하지 않는다.

## 기록과 백업

- 중요한 복원·검증·실험이 끝날 때 `projects.md`에 실제 수량, 입력/코드/모델 해시, 실행 명령, 검증 결과, 미해결 항목과 다음 명령을 추가한다. 이전 기록은 보존한다. 검증 실패·미실행을 성공으로 기록하지 않는다.
- 코드·자동화·검수 규칙·작은 manifest/provenance는 비밀과 개인정보를 확인한 뒤 Git에 보존한다. 대형 원본·모델·캐시는 Git에 넣지 않는다. 미커밋 코드가 있는 상태로 원래 작업을 삭제하거나 초기화하지 않는다.
- 환경 전환 전에 데이터·검수 CSV·protocol·분할·관계 배열·결과·재개 명령을 checkpoint로 묶고 파일별 SHA-256, 전체 ZIP SHA와 CRC를 검증한다. `scripts/recover_project.py backup`은 코드와 지정한 메타데이터를 보존하며 기본적으로 원본·모델을 제외한다. 원본 포함은 명시한 `--include-raw-model`과 해당 `--include` 경로가 필요하다.
- **같은 Cloud 디스크의 ZIP은 외부 백업이 아니다.** 사용자에게 이미 허용된 별도 영속 저장소로 복사한 뒤 저장 위치·파일 ID/버전·해시·실제 readback을 기록해야 외부 백업 완료다. 원본 850장은 메타데이터 ZIP과 별도로 보존한다. 사용자 허용 없이 새 공유나 외부 업로드를 수행하지 않는다.
- 환경을 지우기 전 코드 Git 이력과 독립 데이터 백업에서 복원이 검증되었는지 확인한다. 비밀 파일, 환경 변수 값, 토큰·서명 URL은 Git·보고서·백업에서 제외한다.


## Head-only 대상 브랜치의 기존 인계 규칙

아래는 기존 대상 브랜치 f15a653의 규칙이다. 기존 계획 문서는 제안 당시의 기록으로 읽고, 실제 구현·전처리·학습 설정은 최신 Phase 4 결과와 검증된 config를 함께 확인한다. 원본 이미지·모델·CLS 캐시·체크포인트는 계속 Git 밖에 보존한다.

### MyCarrier Codex 작업 지침

- 작업 시작 전 저장소 루트 `projects.md`, `docs/head_only_finetuning_plan.md`, `docs/phase4_head_only_handoff_2026-11-05.md`를 읽는다.
- 완료한 구현·자동 테스트·모델 학습·독립 Test 평가를 구분해서 보고한다. 실행하지 않은 항목을 완료로 적지 않는다.
- 고정된 Proxy ID/manifest/Train·Validation·Test 분할, Holdout C09/C10+별도 3개, 모델·전처리의 변경은 검증 없이 하지 않는다.
- Test는 모델/Threshold 선택에 사용하지 않는다. Baseline과 Head는 동일 전처리·Gallery/Query·평가 프로토콜로 비교한다.
- 원본·데이터셋·모델 가중치·임베딩 캐시·체크포인트는 Git에 추가하지 않는다. 영구 저장소에 저장하고 SHA를 확인한다.
- Codex Cloud 작업 공간 간 파일 공유를 가정하지 않는다. 새 작업에서는 Git 최신 코드와 외부 데이터의 실제 복원을 검증한다.
- 중요한 단계가 끝나면 이전 내용을 지우지 말고 날짜와 근거를 붙여 `projects.md`를 갱신한다. Push·외부 백업은 실제 검증 후에만 완료로 기록한다.
- GPU/RunPod 등 비용이 드는 자원을 임의로 생성하지 않는다.

## Phase 5 이후 Test 연속성

- 2026-11-07 사용자 요청으로 고정 Baseline과 선택 Head의 최종 Test를 한 번 실행했다. 최신 근거는 `docs/phase5_test_results_2026-11-07.md`, `experiments/phase5-test-2026-11-07`의 완료 marker·외부 백업 검증·보존 검증이다. 이전 Phase 4 lock의 `test_evaluated=false`는 당시 상태로 보존한다.
- Head 재학습·Threshold 재조정·Test 결과를 이용한 모델 선택은 허용하지 않았다. 기존 후보의 결과를 보고 다른 seed/checkpoint로 바꾸거나 Test를 다시 평가하지 않는다. 후속 개선에는 별도 연구 버전과 새로운 미사용 평가 자료가 필요하다.
- 기존 cache 부모의 `.locked-test-907c9757af4f280bfcbc5af8.json`과 Git에 보존한 `one-shot-ledger.json`을 다음 환경에도 함께 복원한다. CLI가 새 환경에서 실행 가능하다는 이유로 미평가 상태라고 판단하지 않는다. ledger·완료 marker·원래 산출물을 삭제하거나 초기화하지 않는다.
- Test 재개는 저장 CSV·NPZ·이미지 증거의 SHA 검증과 결과 분석이다. 기존 CLS를 다시 추출하거나 frozen 모델을 다시 실행하는 재평가로 대체하지 않는다. 새 오류 분석은 저장 결과만 읽고 원본·라벨·분할·전처리를 바꾸지 않는다.
- 선택 Head 가중치·설정·Threshold의 Drive 백업 검증과 원본/DINOv2/CLS/모든 실험의 전체 외부 백업 여부를 구분한다. Git Push나 선택 후보 ZIP 성공을 전체 데이터/실험 백업 완료로 확대하지 않는다.

## v2 데이터셋 연속성 — 2026-11-18

- 사용자 요청으로 신규 검수 결과를 재사용한 **별도 Proxy v2 로더·라벨 overlay·고정 분할**을 준비한다. 과거 Phase 2/4/5 계약·분할·결과와 원본 바이트는 덮어쓰지 않는다. 이번 승인은 모델 학습·Threshold 튜닝·새 Test 추론을 포함하지 않는다.
- C246/C268, C291/C292, C446/C447은 사용자가 서로 다른 실물이라고 확인했다. 이 확인을 출처 독립성이나 동일 판매글 부재의 증거로 확대하지 않는다. 알려진 출처·제품·중복 연결 성분은 같은 분할에 배치하며, 미확정 실물 관계는 동일성 병합이나 확정 Negative로 만들지 않는다.
- 후속 사용자 확인으로 C36/C381, pastel 그룹 C62/C421/C422/C430/C431/C432/C433, TUMI 그룹 C448/C452/C453/C454/C459의 각 중앙 대상도 모두 서로 다른 실물이다. 뒤의 두 그룹은 공통 배경이며 촬영자·판매자 독립성까지 확인된 것은 아니다. C435는 모든 사진이 같은 캐리어이고 흰색 별도 실물이나 커버 착탈이 없다는 사용자 정정을 따른다. 이전 시각 검수의 해당 추정은 새 판정으로 사용하지 않는다.
- 기존 Phase 5 Test는 사용된128장만이 아니라 전체24 ID의 모든 현재·추가 이미지와 연결된 원본/중복 성분을 v2 전체에서 제외한다. C09/C10과 식별된 실물 평가 자료도 보호한다. 평가용 실물은 C09/C10 포함 총5개이며 나머지3개는 실제 ID 매핑 근거 없이 생성하거나 연결하지 않는다.
- 과거 개발용97 ID는 기존 채택497장만 Train에 재사용한다. 신규 Validation/Test에는 넣지 않는다. 신규 폴더의 시각적으로 일관된 라벨은 Proxy 범위에서만 채택하고, 물리적 동일성·AI 미사용·촬영 출처를 검증한 것으로 표시하지 않는다. 한 ID 내부의 대상이 불명확하면 보류한다.
- v2는 `audits/2026-11-18/v2-finalization`의 SHA로 고정된 별도 버전이다. 모델 선택 전에 고정한 Test의 라벨·역할·제외·전처리는 결과를 보고 바꾸지 않는다. 수정 필요 시 기존 lock을 보존하고 별도 데이터셋 버전과 변경 근거를 만든다. 새 환경에서는 lock의 신뢰 SHA, 모든 입력 manifest, 원본 SHA와 대표 RGB pixel SHA를 다시 검증한다.
- 서로 다른 바이트라는 사실만으로 유효한 독립 Gallery/Query라고 판단하지 않는다. 알려진 반복/동일 뷰를 묶고 검수된 전체 대상 뷰에서 역할을 정한다. 알려진 출처 연결을 차단한 것과 모든 인터넷 원출처의 독립성을 증명한 것은 구분한다.
- LoRA/Backbone 학습은 기존 CLS 전용 Head 실행기로 대신하지 않는다. 별도 승인 작업에서 이미지 단위 학습·관계 마스킹·동결/gradient·누출 검증과 실제 장치 자원을 확인한다. Mac 실측은 이번 데이터 작업의 필수 완료 조건이 아니다.

## Phase 7 로컬 학습 연속성 — 2026-11-18

- 사용자의 새 Phase 7 요청으로 고정 v2 Train 254 ID·1,254장 학습과 Validation 81 ID·282장 모델/threshold 선택, 이미지 기반 LoRA 및 마지막 2개 블록 학습이 허용되었다. 위의 과거 단계별 학습 금지 문구는 당시 승인 범위 기록이며 이번 명시적 요청과 구분한다.
- v2 Lock SHA `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`, 원본과 기존 Phase 4/5 결과를 유지한다. 기존 Phase 5 Test의 모든 ID/출처 성분과 새 v2 Test는 학습·모델/threshold 선택·특징 추출에 사용하지 않는다. 이미지 해시·디코딩 무결성 검증은 모델 추론과 구분한다.
- 실물 평가 총5개 예약을 유지한다. C09/C10 외 3개는 source ID 미매핑이므로 임의로 ID를 연결하거나 전체5개의 기계적 제외를 증명했다고 하지 않는다.
- 새 구현은 `image_training.py`와 `local_finetuning.py`이며 기존 pinned loader·전처리·Phase 4/5 실행기를 수정하지 않는다. Backbone 적응에 최종 CLS 캐시를 사용하지 않는다. P4K2의 매 epoch Train 전수 coverage와 관계 마스크를 유지한다.
- 로컬 Mac MPS만 사용하며 유료 GPU는 사용하지 않는다. 실제 메모리·swap을 측정하고 한도 초과 시 중단한다. MPS watermark를 해제하거나 CPU fallback을 숨기지 않는다. 작은 cached Head는 CPU에서 실행한다.
- 실행 산출물은 `carrier-runs/phase7-local-2026-11-18`, 원본/검증된 base는 `datasets/phase7-*`, 작은 증빙은 `experiments/phase7-local-2026-11-18`에 있다. 새 실행은 새 출력 디렉터리를 사용한다. 입력·코드 SHA가 달라지면 기존 캐시/체크포인트 검사를 완화하지 않는다.
- 후속 재현은 `docs/phase7_local_finetuning_2026-11-18.md`, 사전 고정 프로토콜·실행 명령·실제 완료 marker를 먼저 읽는다. 단일 seed·서로 다른 학습 예산·Validation 선택 지표를 독립 Test/공항 성능이나 아키텍처 우열의 확정 근거로 확대하지 않는다.
- 모델 가중치·NPZ·원본은 Git 밖에 두고 SHA/복원 증빙만 Git에 남긴다. 같은 내부 SSD의 ZIP 보존과 독립 외부 모델 백업을 구분한다.

## Phase 8 반복 검증·오탐 분석 연속성 — 2026-11-18

- 사용자 Phase 8 요청으로 seed43/44의 Head·LoRA·Last2 반복과 Validation 오탐 개선 및 모델 외부 백업이 허용되었다. 각 seed의 새 Head에서 같은 seed의 이미지 모델을 시작해 전체 2단계 과정의 편차를 비교한다. 기존 Phase 7 runner/core·결과·모델은 보존한다.
- 반복 학습은 `scripts/run_phase8_training.py`와 별도 `carrier-runs/phase8-local-2026-11-18`를 사용한다. 예산은 Head100 epoch, 이미지 모델5 epoch로 Phase 7과 같다. 새 실행은 새 경로를 사용하며 중단된 디렉터리를 덮어쓰지 않는다. 이미지 학습은 로컬 MPS, 작은 CLS Head는 기존 CPU 조건을 유지한다. 유료 GPU는 사용하지 않는다.
- 사전 조건과 선택 기준은 `experiments/phase8-local-2026-11-18/pre-registered-protocol.json` SHA `d6e6d6fd6d7aa704573d15c9b20c4a74c1c34ccfe9c3bc52d065be3f25efc676`를 따른다. 모델 epoch는 기존 mAP 우선 규칙, 오탐 운영점은 FPIR5/10% 제약 아래 최소 FNIR로 고른다. 3개 seed의 표본 표준편차와 최적/최종 epoch 차이를 함께 보고한다.
- 메인 비교는 고정 Validation282장·Gallery64·Known Query158·Unknown Query60이다. 2-view Gallery는 원래 Query 중 점수와 무관한 raw SHA 순서로 등록 사진을 골라 Query에서 제외한 별도 overlay다. 동일하게 축소한 Query 집합에서 single/mean2만 비교하며, 원래 Lock·역할은 수정하지 않는다. 메인158개와 축소94개의 지표 차이를 Gallery 효과라고 하지 않는다.
- margin과 threshold의 같은 Validation 최적화와 Query OOF calibration 검증을 구분한다. checkpoint 자체가 전체 Validation에서 선택됐으므로 OOF도 독립 모델 Test가 아니다. 효과가 확인되지 않은 규칙을 개선으로 보고하지 않는다. 최종 후보는 development-only이며 실사용 검증 완료로 표시하지 않는다.
- Phase 5 Test·v2 Test의 이미지/특징/결과는 Phase 8 학습·선택에 사용하지 않는다. 실물5개 예약과 미매핑3개 상태를 유지한다. 원본·고정 v2 Lock·기존 모델/실험을 바꾸지 않는다.
- 외부 모델 백업은 사용자 소유 비공유 Drive 폴더에 원본 이미지·인증정보 없이 보존한다. 도구의100MiB 파일 한도는64MiB 조각+index로 처리하고, 원격 조각·index readback SHA와 재조립 ZIP SHA/CRC/member SHA를 확인해야 완료다. 인증 URL은 임시 파일로만 쓰고 영구 증빙/Git에 넣지 않는다. ZIP의 로컬 복사와 외부 백업을 구분한다.

## Phase 9 다중 등록·독립 평가 준비 연속성 — 2026-11-18

- 기존 Last2 seed42·epoch3와 검증된 복원 Validation 임베딩을 고정해 사용한다. 모델 추가 학습·가중치 변경·유료 GPU·Phase 5/v2 Test 실행은 금지한다. 이번 수치 재계산은 이미지/모델 추론 없이 진행했다.
- 메인 Gallery 비교는 기존 Phase 8 overlay의 동일 Known94/Unknown60이다. 1장/2장 모두 promoted 사진과 반복 view를 Query에서 제외한다. 원래 Known158 결과와 차이를 Gallery 이득으로 해석하지 않는다. 원본과 v2 Lock/역할을 바꾸지 않는다.
- Score-only가 주 기준이고 Margin은 대조군이다. Gallery별 threshold를 Validation에서 FPIR5/10% 제약 아래 최소 FNIR로 맞춘다. 이전 Gallery threshold를 새 Gallery에 그대로 복사하지 않는다. Query OOF는 독립 모델 Test가 아니다.
- 2장 등록의 FNIR 이득과 Unknown 오수락 감소를 구분한다. 현재 Unknown60/17 Proxy ID/16 leakage group을 독립 실물·촬영자 다양성으로 확대하지 않는다. 다음 독립 검증 후보와 production 추천을 구분한다.
- `scripts/phase9_independent.py`는 후속 독립 촬영을 위한 metadata-only 준비 gate다. 새 자료0장·실물3개 미매핑·보호 registry 미완성을 성공으로 표시하지 않는다. gate 통과도 추론 승인이 아니며, 기존 Test나 예약 실물을 새 독립 자료로 자동 편입하지 않는다.
- 재개는 `docs/phase9_multigallery_validation_2026-11-18.md`와 `docs/phase9_independent_evaluation_protocol.md`를 먼저 읽는다. 새 계산/준비 영수증은 새 경로로 보존한다.

## Phase 10 v2 Test 최종 평가 승인 — 2026-11-18

- 새 사용자 요청으로 고정 Last2 seed42·epoch3의 v2 Test81 ID·289장 최종 추론1회가 허용됐다. 과거 Phase7~9의 v2 Test 미승인 기록은 당시 상태다. 기존 Phase5 Test는 계속 보호한다. 모델 추가 학습·새 checkpoint 선택·Test threshold 보정은 금지한다.
- 실제 Test 점수 확인 전에 `scripts/phase10_protocol.py`의 metadata-only overlay와 Validation Score-only threshold, 코드/모델/전처리 SHA를 봉인한다. 주 비교는 동일 Known102/Unknown59의 single vs mean2이며, 잔여 Known이 없는12 ID는 사유를 기록하고 Gallery에는 유지한다. 원래 Known166 context와 효과를 혼합하지 않는다.
- `scripts/phase10_evaluate.py`는 복원 Validation 확인 후 dualguard를 획득하고 각 Test 이미지를1회 추론한다. 재개는 `experiments/phase10-v2-test-2026-11-18/one-shot-guard.json`과 `datasets/.locked-v2-test-519976768737ef8fd27e0e9c2.json`을 함께 확인한다. guard·원래 v2 Lock·기존 ledger/결과를 삭제하거나 초기화하지 않는다.
- 중단 후에는 완전히 저장된 임베딩의 SHA/행 coverage를 검증한 분석만 허용한다. 누락 벡터 재생성·같은 Test의 재추론은 하지 않는다. 성능이 나빠도 모델·threshold·등록 규칙을 바꾸지 않는다.
- 로컬 MPS만 사용하며 유료 GPU를 사용하지 않는다. Proxy 미사용 Test와 독립 실물/공항 성능을 구분하고 실물3개 미매핑 한계를 유지한다. 재개 전에 Phase10 프로토콜·최종 결과·완료 표식·SHA를 확인한다.
- 실제 289장1회 추론과 고정 운영점 평가가 완료됐다. **v2 Test는 사용 완료**다. 원래 v2 Lock/config의 `new_test_inference_executed=false`/`test_inference=false`는 과거 상태로 보존했으므로 미평가로 해석하지 않는다. 현재 guard·완료 marker와 `docs/phase10_v2_test_results_2026-11-18.md`가 실제 상태다. 후속 작업은 저장 결과 검산만 허용하고 Test를 다시 모델에 넣거나 이 결과로 모델/threshold/Gallery를 튜닝하지 않는다.

## Phase 11 로컬 등록·검색 서비스 연속성 — 2026-11-18

- 사용자 요청으로 고정 Last2(seed42, epoch3)의 2장 등록·정지사진 검색·개발용 수락/알림 판단과 기존 앱 연결이 허용되었다. 모델 추가 학습·threshold 튜닝·Test 재평가·실물 평가·영상 탐지/추적·실제 푸시는 포함하지 않는다. 사용 완료된 Phase 5/v2 Test의 guard와 기존 v2 Lock은 보존한다.
- 공용 모델/이미지/판정/보호 코드는 `services/carrier_service`, 앱은 별도 `hjune33/MyCarrier`의 `codex/phase11-carrier-service` checkout(`apps/mycarrier-app`)이다. 후자는 연구 Git의 하위모듈이 아니다. 기존 항공편 코드·512차원 등록을 보존하고 호환되지 않는 등록은 새128차원 검색에서 제외한다.
- `MYCARRIER_RESEARCH_ROOT`에 검증된 모델·코드를 지정하고 로컬 MPS, 단일 worker로 실행한다. 새 `.venv-service`는 기존 `.venv-phase7`을 수정하지 않는다. CPU fallback·임의 모델 다운로드·MPS watermark 해제를 하지 않는다.
- 같은 캐리어의 다른 각도2장 확인은 사용자 입력이다. raw/pixel 중복 거절이 자동 각도·실물 동일성 검증은 아니다. 각각 unit128 임베딩의 normalized mean을 저장한다. Score-only 기본개발 threshold는0.7254211227258719(fpir5), 명시 설정 fpir10은0.7070059653125683다. cosine은 확률이 아니고 현재 Gallery에서 목표FPIR을 보장하지 않는다.
- 서버 검색 ID와 모델/Gallery revision으로 알림 권장만 판단한다. 모델·Gallery 변경 후 과거 판단을 재사용하지 않는다. `push_sent=false`를 유지한다. 실제 푸시/영상 통합은 별도 단계다.
- 알려진 평가 자료 raw/pixel 보호는 metadata-only pinned 목록으로 수행한다. 변형된 사진·미매핑 실물3개까지 자동 보호가 입증된 것으로 확대하지 않는다. 기능 실측은 명시된 Train 사진에만 수행하며 독립 정확도와 구분한다.
- 로컬 DB·사진·썸네일·prototype 원문·모델은 Git 밖 `service-data` 등에 보존한다. 작은 영수증은 사진/embedding을 제거해 Git에 기록한다. 프로세스 재시작 복원과 외부 백업은 구분한다. 상세 결과·재개는 `docs/phase11_carrier_service_2026-11-18.md`를 먼저 읽는다.


## Phase 12 영상 예비 기능 연속성 — 2026-11-19

- 사용자승인으로영상4개를로컬MPS에서탐지·기하추적·두관찰물체의2장등록·고정Last2검색까지실제실행했다. 최신Git요약은docs/phase12_video_reid_summary_2026-11-19.md와aggregate-public-results.json이다. 상세영상/JSON/시각증거는로컬carrier-runs/phase12-video-2026-11-19및실험폴더에보존한다.
- API/UI·기존학습코드·Last2seed42epoch3가중치/전처리/Score-onlythreshold·v2Lock유지,새학습/보호Test추론/유료GPU/실제push0이다. 원래3초gap을Last2점수전1초로봉인했고v1을보존했다. 최소30원본frame/근접중복차단은독립세션증거가아니다.
- TrackID는시각정답이아니다. assistant의연속영상시각proxy와현장사람의실물정답을구분한다. 사전공통20창과사후28수락오류사건을분리한다. 공통비교판정개선0,사후19→14는14multiN/A때문에오탐감소로비교금지다. 새multi수락9중1개는다른물체혼합이다.
- 후속검토는저장벡터/JSON/원본SHA에서재개하고추론/threshold튜닝으로대체하지않는다. raw track_failures의메타필드와실제cohort소속차이는기존검산한계를따른다. 전체추적정답/모든창시각검토/공항성능은미검증이다.
- 비공개영상파생상세프레임/크롭기록GitHub전송은자동승인검토에서거절됐다. 브랜치에는일반코드와집계만참조하고로컬상세자료를인코딩/우회전송하지않는다. 초기일부비참조Git객체와최종브랜치내용은구분한다. 영상/사진/가중치/NPZ는Git제외,새외부영상백업완료주장없다.
