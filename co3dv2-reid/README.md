# CO3Dv2 Re-ID Phase 2-A

CO3Dv2 suitcase의 **데이터 준비** 도구입니다. DINOv2·PyTorch·모델 다운로드는 실행하지 않습니다. Phase 1 Evidence는 그대로 보존하고 `remote_zip.mjs`의 Range·ZIP64 추출 로직을 이 폴더에서 확장했습니다.

Phase 2-A는 10~20개 시퀀스의 파이프라인 파일럿입니다. 최종 50개 검수 그룹 확보는 Phase 2-B이며, 50개도 충분한 성능 평가 표본이라고 가정하지 않습니다. 현재 실제 실행 결과는 [파일럿 보고서](reports/PHASE2A_PILOT.md)를 참고하세요.

## RGB 기본 평가로 전환 (2026-10-15)

**현재 기본 경로는 Evaluation A: RGB Crop입니다.** 마스크 품질은 A의 필수 조건이 아닙니다. Evaluation B는 A 중 마스크가 좋은 **동일 이미지/역할/실물/분할/ROI 부분집합**에서 RGB와 Mask를 짝지어 비교하도록 준비합니다. 전체 RGB A 결과와 작은 Mask B 결과를 직접 비교하지 않습니다. 모델 실행·성능 측정은 아직 없습니다.

아래 기존 `cli.py select/split` 설명은 이전 RGB+mask 필수 프로토콜입니다. 호환성을 위해 그 기준은 보존했습니다. 새 RGB 프로토콜은 `crop_evaluation.py`로 명시적으로 실행합니다. 현재 182장의 사람 ROI/품질·실물 검수가 모두 pending이므로 **최종 데이터셋은 미완료**입니다. [전환 결과·마이그레이션·검수 순서](reports/rgb-transition/RGB_TRANSITION.md)를 먼저 읽으세요.

```bash
.venv/bin/python co3dv2-reid/crop_evaluation.py \
  --roi-proposals co3dv2-reid/reports/rgb-transition/roi-proposals.v2.csv
.venv/bin/python co3dv2-reid/tests/verify_rgb_data.py
.venv/bin/python -m unittest discover -s co3dv2-reid/tests -v
node --test co3dv2-reid/tests/remote_zip.test.mjs
```

기존 공식 metadata/cache와 14×13 원본 쌍이 있는 `datasets/co3dv2-approved-inspection`에서 **다운로드 없이** 실행합니다. 로컬 검수 페이지는 `reports/rgb-transition/readiness.v2.json`의 `review_page` 경로에 생성됩니다. 페이지를 브라우저에서 열어 원본 RGB에 ROI를 그리거나 좌표를 편집하세요. 검수 진행 JSON을 저장·불러올 수 있고 결과는 별도 `frame-review.v2.reviewed.csv`로 내려받습니다. 입력을 바꾸면 해시로 구분한 새 파생 폴더가 생겨 이전 Crop 버전이 보존됩니다.

새 `frame-review.v2.csv`는 원본 운영 CSV와 별개입니다. `rgb_status`/`mask_status`는 `pending/accept/reject`, `travel/roi/view/duplicate_status`는 `pending/pass/fail`, `identity_status`는 `pending/reviewed`입니다. 확정 판정에는 각 `*_source=human`, `*_evidence`, 검수자·날짜가 필요합니다. `identity_status=reviewed`에는 실제 검수된 `physical_group`도 필요합니다. 각 프레임의 실물·역할은 자동 지정하지 않습니다. 기존 통합 판정은 `legacy_review_json`에 그대로 보존하며 자동 분해하지 않습니다.

ROI는 RGB 원본 픽셀의 정수 `x0,y0,x1,y1`(오른쪽·아래쪽 제외)입니다. `RGB_manual` 방식만 지원하며 마스크 bbox는 사용하지 않습니다. 긴 변의 5%를 올림한 여백을 사방에 더하고 이미지 경계에서 제한합니다. 종횡비를 유지한 원본 해상도 PNG와 좌표·변환·원본/파생 해시를 저장합니다. AI 제안 ROI·전체 이미지 미검수 preview는 최종 입력으로 승인되지 않습니다. 본체·손잡이·바퀴·태그, 잘림, 과도한 배경을 사람이 확인하세요. Mask B는 같은 ROI에서 임계값 128·회색 128 배경 제거만 추가합니다.

검수 CSV 반영은 원본을 덮어쓰지 않고 다음처럼 별도 파일로 검증합니다.

```bash
.venv/bin/python co3dv2-reid/crop_evaluation.py \
  --roi-proposals co3dv2-reid/reports/rgb-transition/roi-proposals.v2.csv \
  --review-csv /absolute/path/frame-review.v2.reviewed.csv
```

최종 export에는 추가로 `--sequence-review <14개 시퀀스 CSV> --pair-review <관계 CSV> --final-output <Git 제외 새 JSON 경로>`가 필요합니다. `sequence-review.v2.csv`와 기존 `approved-inspection/identity-review.csv`를 **사람 검수 후 별도 사본**으로 사용하세요. 최소 10개 완전 검수 실물 그룹, 선택 시퀀스 간 모든 실물 관계 검증, 사람 지정 G3/Q8–12·ROI·시점·중복·split 검사를 통과해야 생성됩니다. 현재 자료로 실행하면 차단됩니다. 승인된 실물 그룹에 속한 미등록 대상은 Gallery를 보류하고 Query만 포함하며 역할을 자동 바꾸지 않습니다.

모델/전처리 계약도 저장하되 이번 실행에서는 사용하지 않습니다. 기존 DINOv2 베이스라인의 짧은 변 256→중앙 224 Crop은 길쭉한 캐리어의 손잡이/바퀴를 다시 자를 수 있습니다. 새 계약은 **Phase 3에서 공통 적용할 종횡비 유지 224 letterbox 제안**이며 모델 어댑터는 미구현·미실행입니다. Phase 3 진입 전에 양쪽 경로에 같은 전처리를 구현·검증해야 합니다. 기존 베이스라인 파일은 보존했습니다.

## 첫 캐리어 정밀 검증

첫 캐리어 `188_20349_38443`만 검증하는 후속 도구와 결과는 [정밀 검증 보고서](reports/first-carrier/FIRST_CARRIER_REVIEW.md)에 있습니다. 다른 13개를 재생성하지 않고 기존 13장과 새 대체 6쌍을 별도 루트에서 다룹니다.

```bash
.venv/bin/python co3dv2-reid/first_carrier.py plan
# metadata-plan.json·pre-download-budget.json 확인 후 필요한 후보만 수집
.venv/bin/python co3dv2-reid/first_carrier.py download
.venv/bin/python co3dv2-reid/first_carrier.py render
.venv/bin/python co3dv2-reid/tests/verify_first_carrier.py
```

새 원본·Crop·Contact Sheet는 Git 제외 `datasets/co3dv2-first-carrier/`에 보존합니다. `reports/first-carrier/readiness.json`의 `review_page`에서 원본/ROI 전후/Query 대체/기하 난이도/3개 실물 비교를 볼 수 있습니다. `reports/first-carrier/user-frame-review.csv`(19행)와 `user-identity-review.csv`(3쌍)는 사람이 편집할 별도 사본이며, 반복 실행이 사용자 입력을 덮어쓰지 않습니다. 좌표 초기값은 AI 제안으로 **ROI pass가 아닙니다**. 기존 v2 사람 상태·수동 ROI가 있으면 보존하고, 소스 입력이 바뀌면 새 report/data-root 버전을 요구합니다.

`plan`은 기존 원본을 검증하고 공개 메타데이터의 카메라·시간으로 최대 6개 후보만 결정합니다. `download`는 기존 Range worker·4MiB 전송/256MiB 저장·5GiB 여유 한도를 사용합니다. 실패/중단 시 기록과 체크포인트를 남기며 같은 명령으로 복원합니다. 실제 최초 3파일 중단 뒤 3파일 재사용/9파일 추가, 재실행 12파일 재사용/이미지 전송 0을 확인했습니다. `render`는 AI 제안·검수 자료만 생성하고 최종 Gallery/Query/split을 export하지 않습니다. Easy/Medium/Hard 각도는 카메라 proxy이며 모델 판정 threshold나 실제 인식 난이도가 아닙니다.

## 설치·실행

Python **3.12 권장, 최소 3.11**, Node.js **22**가 필요합니다. Python 의존성은 Pillow·NumPy뿐입니다.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r co3dv2-reid/requirements.txt
.venv/bin/python co3dv2-reid/cli.py preflight
.venv/bin/python co3dv2-reid/cli.py metadata
.venv/bin/python co3dv2-reid/cli.py preview
.venv/bin/python co3dv2-reid/cli.py verify
```

기본 데이터 위치는 저장소의 `datasets/co3dv2-pilot/`입니다. 모든 명령에서 `--data-root`·`--config`는 하위 명령 **앞**에 지정합니다. 설정이 달라지면 새 데이터 루트를 사용합니다.

```bash
.venv/bin/python co3dv2-reid/cli.py --data-root /persistent/path/pilot --config co3dv2-reid/config.json preview
```

공식 메타데이터 ZIP은 약 26.5MB이며 Phase 1 SHA-256과 대조합니다. 공식 배포 링크는 보존된 `CO3Dv2_Suitcase_Evidence/links.json`을 사용해 release를 고정합니다. 서버의 동일 URL 내용이 바뀌면 중단합니다. 대용량 이미지 ZIP은 중앙 목록과 선택 멤버만 받습니다. multipart ETag는 MD5로 해석하지 않습니다. CRC32·자체 SHA-256은 공개 배포 checksum과 구분합니다.

선정은 비공개 `test_unseen` 제외, RGB·mask 경로 대응, 공개 유효 프레임 20장·짧은 변 256px 이상이 기본입니다. seed 42로 후보 순서를 고정하고 카메라 중심 `-T @ R.T`의 방향 간 거리를 사용합니다. 시간 간격은 유효 시간 범위의 5% 이상입니다. 카메라 원점 기준 상대 방향은 정면·측면의 정답이 아니므로 사람이 확인해야 합니다. 충분한 프레임을 선택할 수 없으면 오류를 반환하며 조건을 자동 완화하지 않습니다.

최초 preview는 12개 시퀀스 × 6개 RGB·mask 쌍입니다. 실물 ID·split은 사람 검수 없이 부여하지 않습니다. 후속 배치는 **새 설정·새 데이터 루트**에서 `excluded_sequences`로 이전 시퀀스 ID를 제외합니다. 배치당 최대 20개이며 새 시퀀스 ID가 서로 다른 실물을 보장하지는 않습니다.

후속 18개 후보의 실제 검증·검수 링크는 [후속 검수 기록](reports/review-round2/REVIEW_ROUND2.md)에 있습니다.

## 사람 검수

`contact-sheets/overview.jpg`에서 후보 목록을 확인한 뒤 `<sequence_name>.jpg`의 6행을 검수합니다. 각 행은 원본 RGB, 전경 mask overlay, 회색 배경 전경 crop입니다. 원본 RGB·soft mask는 그대로 보존됩니다. crop은 mask 임계값 128·bbox 여백 5%·배경 RGB 128로 생성합니다.

`review.csv`의 열과 허용 값:

| 열 | 입력 |
|---|---|
| `sequence_name` | 생성된 ID 그대로 유지 |
| `status` | 후보 판정 `pending`, `accept`, `reject`. `accept`는 최종 실물·품질 확인과 별개 |
| `travel_suitcase` | 여행용 캐리어이면 `pass`, 아니면 `fail` |
| `quality`, `view_diversity`, `mask_quality` | 통과 `pass`, 실패 `fail`, 미확인 `pending` 또는 빈칸 |
| `physical_group` | 사람이 검토한 실물 그룹 ID. 영문·숫자·`_`·`-` |
| `duplicate_group` | 동일 실물 의심 관계 ID, 없으면 빈칸 |
| `hard_negative_with` | 다른 실물로 검토된 유사 후보의 sequence ID. 여러 개는 `;`로 구분 |
| `identity_evidence` | 같은 시퀀스 내 일관성·태그·손상·손잡이 등 판단 근거와 한계 |
| `reason`, `reviewer`, `reviewed_at` | 판정 이유, 실제 검수자, 날짜 |
| `identity_status` | 미확인 `pending`, 사람이 실물 그룹·동일성 근거를 검수한 경우만 `reviewed` |
| `limitations` | 확인한 프레임 범위·미확인 품질·실물 중복·추가 검수 항목 |

후보 `accept`에는 여행용 형태의 `pass`와 검수자·날짜·사유가 필요합니다. 시점·품질·마스크·실물 동일성이 아직 불확실해도 부분 승인을 보존할 수 있습니다. 빈 시점 항목을 임의로 pass로 채우지 않습니다. **최종 선정 가능 그룹**은 4개 품질 항목 모두 `pass`, `identity_status=reviewed`, 실물 그룹 ID와 동일성 근거가 필요합니다. 서로 비슷하다는 이유만으로 같은 실물로 병합하거나 Hard Negative로 확정하지 마세요. 동일 실물 의심 관계가 서로 다른 실물 그룹에 남아 있으면 최종 split을 차단합니다. 미검수/부분 승인 후보는 최종 선정에서 제외합니다. 빈 duplicate/Hard Negative 필드는 중복이 없다는 확인을 뜻하지 않습니다.

기존 13열 CSV도 읽을 수 있지만 새 `identity_status`를 `pending`으로 정규화합니다. 과거 `accept`·그룹 ID가 있다는 이유로 실물 동일성 확인을 자동 승격하지 않습니다.

UTF-8 BOM CSV도 읽을 수 있습니다. `reviewer=ChatGPT_assisted_visual_review` 등의 제안은 출처·limitations를 보존하며 사람의 최종 실물 검증으로 간주하지 않습니다. 후보 제안만 import할 때는 `--candidate-only`를 추가하세요. 모든 identity가 pending이고 physical/duplicate/Hard Negative 필드가 비어 있어야 성공합니다.

검수 파일은 원본 데이터 루트의 CSV 또는 Git 관리용 `reports/pilot/review.csv` 중 **한 파일을 정해 편집**하고 해당 경로를 import하세요. snapshot은 기존 검수 CSV를 덮어쓰지 않습니다.

```bash
.venv/bin/python co3dv2-reid/cli.py review-import --review-csv datasets/co3dv2-pilot/review.csv
.venv/bin/python co3dv2-reid/cli.py select
.venv/bin/python co3dv2-reid/cli.py download
# 추가 선정된 프레임 Contact Sheet를 사람이 다시 검수한 뒤에만 실행
.venv/bin/python co3dv2-reid/cli.py split --frames-reviewed
.venv/bin/python co3dv2-reid/cli.py verify
```

`--frames-reviewed`는 사람이 추가 프레임의 품질·시점·유사 중복을 확인했다는 선언입니다. 자동화에서 실제 데이터에 임의로 켜지 마세요. 등록 3장·Query 10장이 기본이며, 다른 Query 수는 8~12 사이로 설정할 수 있습니다. 선택 프레임에 문제를 발견하면 승인 상태를 바꾸고 새 데이터셋 버전으로 재선정하세요. 현재 CLI는 개별 프레임의 수동 대체 편집을 제공하지 않습니다.

최종 split은 최소 10개 **완전 검수된 실물 그룹**이 있어야 생성합니다. 다른 후보가 pending이어도 준비된 그룹만 선정하며, 일부 후보의 형태 승인만으로 10개를 채우지 않습니다. Train/Validation/Test 40/30/30을 최대 나머지 방식으로 배정합니다. Validation·Test 각각 약 20%, 최소 1개는 미등록 Query 전용입니다. 확인된 같은 실물의 여러 시퀀스는 같은 그룹으로 묶고, 파일럿에서는 정렬상 첫 번째 시퀀스의 프레임을 사용합니다. 서로 다른 촬영 세션을 활용하는 평가는 Phase 2-B/3에서 별도로 설계해야 합니다.

## 후속 배치와 보류 후보 재검토

기존 cache는 파일별 SHA-256을 대조해 새 루트에 복사하고, 공식 서버의 archive 크기·ETag·Last-Modified를 재확인합니다. 메타데이터 ZIP 해시·경로 대응도 다시 검증합니다. 원본 루트는 변경하지 않고 cache·metadata의 네트워크 재다운로드를 줄입니다.

```bash
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-round2 --config co3dv2-reid/config-round2.json preflight
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-round2 --config co3dv2-reid/config-round2.json metadata --reuse-cache-from datasets/co3dv2-pilot
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-round2 --config co3dv2-reid/config-round2.json preview
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-round2 --config co3dv2-reid/config-round2.json compare --against-root datasets/co3dv2-pilot
```

compare는 시퀀스 ID·RGB SHA-256·crop difference hash를 비교하고 이전 승인 후보와 새 후보를 나란히 표시합니다. 제안 0건도 실물 중복이 없다는 증명이 아닙니다. 사람이 태그·손상·손잡이 등 식별 근거를 비교해야 합니다.

pending 후보의 대체 프레임은 이전 preview와 시간 범위의 5% 이상 떨어진 다른 프레임에서 선정합니다. 원본 sheet·manifest는 보존하고 `reconsideration/` 아래 별도 sheet를 생성합니다. 해당 프레임이 더 낫다는 판단이나 승격은 사람이 합니다.

```bash
.venv/bin/python co3dv2-reid/cli.py reconsider --sequences 400_51412_101057 428_60182_117245
```

더 많은 프레임의 품질 비교는 `quality-search`를 사용합니다. 아직 다운로드하지 않은 12쌍씩을 기본 pool로 고정하고 CRC/SHA/디코딩 후 같은 시퀀스 내 선명도·노출·mask의 이미지 경계 접촉 proxy로 순위를 제공합니다. 후보 pool과 상위 선택 파일은 고정해 재실행 때 재사용합니다.

```bash
.venv/bin/python co3dv2-reid/cli.py quality-search --sequences 400_51412_101057 428_60182_117245
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-round2 --config co3dv2-reid/config-round2.json quality-search --sequences 253_27196_53613 399_50983_100007 50_2977_9019 575_84524_166982
```

출력은 `quality-search/contact-sheets/`의 상위 6장과 `quality-search/pool/contact-sheets/`의 전체 12장입니다. 높은 점수가 온전한 캐리어·좋은 mask·다중 시점을 보장하지 않습니다. texture/noise·mask 파편이 높은 점수를 얻을 수 있으므로 전체 pool도 사람이 검수해야 합니다. CSV 판정·identity·실물 그룹·Hard Negative·Gallery/Query·split은 변경하지 않습니다. 실제 2차 제안 병합 및 추가 검수 항목은 [반영 기록](reports/review-round3/REVIEW_ADOPTION.md)을 참고하세요.

여러 배치의 검수를 합산하려면 다음처럼 import합니다. 다른 배치의 현재 CSV를 읽어 출처 해시를 기록하며 원본을 덮어쓰지 않습니다. 배치 사이 같은 시퀀스 ID는 오류 처리합니다. 검수 CSV를 고친 뒤 반드시 재import하세요.

```bash
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-round2 --config co3dv2-reid/config-round2.json review-import --review-csv datasets/co3dv2-round2/review.csv --include-batch datasets/co3dv2-pilot
# 완전 검수 그룹 10개 이상일 때만 성공
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-round2 --config co3dv2-reid/config-round2.json select
```

그 뒤 download·추가 프레임 검수·split·verify를 같은 새 루트/config로 실행합니다. 재검토와 후속 배치를 합친 원본 파일도 Git에서 제외됩니다.

Hard Negative 쌍은 검수 입력에서만 가져옵니다. v1 분할은 결정적 그룹 배정이며 Hard Negative를 강제로 같은 split에 모으지 않습니다. split 내부에서 남은 쌍을 기록하므로 부족할 수 있습니다. Validation·Test 각각 3쌍 목표의 미달 여부를 후속 평가 전에 확인하세요. RGB difference hash는 유사 프레임·개체 비교를 위한 제안이며 실물 동일성의 증명이 아닙니다.

## 승인 후보 정밀 검수

운영 review가 아직 불완전해도 **후보 이미지 목록**을 준비할 수 있습니다. 최종 `select`·`split`과 별도인 `inspect_candidates.py`는 source CSV의 accept 후보만 읽고, 모든 출력 identity와 인간 판정을 pending으로 유지합니다. 기존 raw/CSV/Contact Sheet는 보존하고 새 루트에 13쌍씩 준비합니다. 기존 preview 6쌍은 검증 후 복사해 재사용합니다.

```bash
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-approved-inspection --config co3dv2-reid/config-inspection.json metadata --reuse-cache-from datasets/co3dv2-pilot
.venv/bin/python co3dv2-reid/inspect_candidates.py \
  --source-root datasets/co3dv2-pilot --source-root datasets/co3dv2-round2 \
  --report-dir co3dv2-reid/reports/approved-inspection \
  --held-proposal co3dv2-reid/reports/review-round3/frame-review.ai-proposal.csv \
  --visual-notes co3dv2-reid/reports/approved-inspection/visual-notes.json
```

첫 실행에 `--stop-after 8`을 추가하면 중단 복원을 시험할 수 있습니다. 같은 명령에서 이 옵션을 빼고 재개하세요.

`inspection/index.html`은 우선순위에 따라 정렬한 로컬 검수 화면입니다. 14개 Overview, 시퀀스별 최대 5행 페이지, 색 계열별 비교 자료를 열 수 있습니다. 원래 자동 제안과 별도 AI 제안을 구분하고 frame_number·실제 파일명·촬영 시각을 표시합니다. annotation ID와 파일명 숫자가 다른 경우도 있으므로 원본 메타데이터 대응을 유지합니다.

사람의 입력은 `reports/approved-inspection/frame-review.csv`와 `identity-review.csv`를 사용합니다. 생성 데이터에도 초기 사본이 있으므로 양쪽을 동시에 편집하지 마세요. 재실행은 사람 CSV를 덮어쓰지 않으며 ID·원본 RGB/mask·시각 대응의 변경을 거절합니다. AI CSV는 별도 파일이며 이 도구는 최종 accept 변환·실물 그룹·Hard Negative·최종 Gallery/Query·split을 생성하지 않습니다.

동일 config·CSV·소프트웨어 환경에서 pool/제안/페이지를 재현할 수 있습니다. source CSV 해시가 바뀌면 이전 증빙을 보존하고 새 데이터 루트를 사용합니다. `visual-notes.json`은 실제로 본 이미지에 대한 AI 잠정 관찰입니다. 다른 ID에는 재사용할 수 없습니다. 보류 AI CSV의 미인용 쉼표는 schema와 끝의 출처를 확인한 경우에만 별도 사본에서 정규화하며 원본·운영 판정은 변경하지 않습니다.

실제 검토·미확인 항목·사람의 입력 방법은 [14개 후보 검토 기록](reports/approved-inspection/APPROVED_CANDIDATES.md)에 있습니다.

## 안전·복구

전송 상한 1GiB, 데이터 루트 상한 2GiB, 디스크 여유 5GiB를 유지합니다. 재시도 전송도 누적 `transfer.json` 예산에 포함됩니다. 현재 다운로드는 **직렬 1 worker**로 실행하며 설정의 concurrency 4는 상한입니다. 상태·예산 기록의 동시 쓰기 충돌을 피합니다. 대용량 전체 이미지 ZIP 다운로드 fallback은 없습니다.

Range 상태·범위·길이·ETag, ZIP64 경계·압축 방식·경로, 출력 크기·CRC32를 검사합니다. 다운로드 후 SHA-256 sidecar를 저장하고 Python에서 전체 이미지 디코딩·RGB/mask 크기·빈 mask·검은 placeholder를 검사합니다. 완료 파일은 크기·CRC·SHA로 재검증해 재사용하고 손상 파일은 다시 받습니다. `.part`는 완료 파일로 인정하지 않습니다. timeout·429·5xx·짧은 응답 및 멤버 무결성 오류는 제한된 횟수로 재시도합니다. 잘못된 Range·원본 변경·예산 부족은 즉시 중단합니다.

실제 중단 복원 시험:

```bash
.venv/bin/python co3dv2-reid/cli.py preview --stop-after 8
# 제어된 중단: 의도적으로 exit 1. 다음 실행은 검증된 8개를 재사용
.venv/bin/python co3dv2-reid/cli.py preview
```

같은 데이터 루트의 동시 CLI·다운로드는 lock으로 차단합니다. OS 강제 종료 후 lock이 남으면 해당 PID가 종료됐는지 확인하고 복구합니다. 살아 있거나 다른 프로세스가 PID를 재사용한 경우 자동 삭제하지 않습니다.

```bash
.venv/bin/python co3dv2-reid/cli.py recover-lock --lock-file cli.lock --confirm-stale
.venv/bin/python co3dv2-reid/cli.py recover-lock --lock-file download.lock --confirm-stale
```

## 보존·다음 실행에서 복원

클라우드 실행 여부·인터넷·디스크·mount·작업 후 파일 보존 정책은 실제 환경에서 먼저 확인해야 합니다. `preflight`는 macOS이면 로컬로 표시하고, 그 밖의 플랫폼은 클라우드라고 추정하지 않고 `unconfirmed`로 기록합니다. 지속성 자동 보장은 없습니다. 불명확하면 파일럿까지만 진행합니다.

```bash
.venv/bin/python co3dv2-reid/cli.py export --destination datasets/co3dv2-pilot-restored
.venv/bin/python co3dv2-reid/cli.py --data-root datasets/co3dv2-pilot-restored verify
```

export는 cache·원본·파생 이미지·manifest·검수 상태를 새 폴더로 복사하고 파일별 SHA-256을 대조합니다. 같은 물리 디스크로의 복사는 복원 기능 시험이며, 디스크 장애 대비 백업이 아닙니다. 실제 지속 mount·외부 디스크·사용자 다운로드 위치에 인계 후 해당 위치에서 다시 검증하세요. 클라우드 세션 종료 전 외부에 인계하지 못했다면 다음 실행에서 보존된다고 주장하지 않습니다.

같은 로컬 경로가 남아 있으면 다음 실행에서 `verify`하고 `preview`를 재실행해 완료 파일을 재사용할 수 있습니다. 데이터가 사라진 경우 동일 config로 `metadata → preview`를 재실행하고 Git의 preview manifest와 해시를 대조합니다. 사람 검수 CSV도 다시 import해야 합니다. 서버 내용 변경 시 이전 offset을 사용하지 않고 중단합니다.

Git에는 원본 이미지·mask·crop·Contact Sheet·metadata ZIP·전체 중앙 목록·cache·lock을 올리지 않습니다. 소용량 증빙만 명시적으로 snapshot합니다.

```bash
.venv/bin/python co3dv2-reid/cli.py snapshot --destination co3dv2-reid/reports/pilot
```

snapshot의 preview manifest는 `identity_confirmed=false`, `split=null`입니다. 최종 manifest는 검수 완료 후에만 생깁니다. 추출물·Contact Sheet는 CO3D 출처·CC BY-NC 4.0·변환 규칙을 함께 보존해 비상업 연구용으로 관리합니다. 원본 LICENSE는 데이터 루트의 `suitcase/LICENSE`와 Phase 1 Evidence에 있습니다.

## 테스트

```bash
node --test co3dv2-reid/tests/remote_zip.test.mjs
.venv/bin/python -m unittest discover -s co3dv2-reid/tests -v
```

자동 테스트의 identity·승인·Gallery/Query는 **합성 fixture**입니다. 실제 사용자 검수가 완료됐다는 근거로 사용하지 않습니다. CI는 공식 서버 대량 다운로드·모델 실행 없이 로컬 HTTP 서버로 테스트합니다. 실제 Linux CI 통과 여부는 GitHub Actions 결과를 따로 확인합니다.

## 원본 검토와 평가 준비 · 최종 승인 대기

[최종 준비 보고서](reports/final-preparation/FINAL_PREPARATION.md)는 기존 14개/182쌍을 재검증하고 Codex·ChatGPT·원본 사용자 판정을 별도 출처로 통합합니다. `prepare_evaluation.py`는 네트워크 다운로드·모델 실행·실제 split 생성 없이 작동합니다.

```bash
.venv/bin/python co3dv2-reid/prepare_evaluation.py \
  --observations co3dv2-reid/reports/final-preparation/native-observations.json
```

공식 메타데이터/중앙 디렉터리/원본 이미지·마스크가 복원된 데이터 루트가 필요합니다. Git 보존 `reports/final-preparation/sources/`는 ChatGPT 입력의 기본값이며 원본 운영 CSV는 덮어쓰지 않습니다. CSV 경로·annotation ID를 확인하고, CLI lock 중 실행을 막습니다.

로컬 검수 화면은 `datasets/co3dv2-approved-inspection/final-preparation/index.html`입니다. 우선 5개 재선정 Contact Sheet 10페이지와 원본/1:1 확대, 구조 비교 3쌍을 제공합니다. 첫 검수는 188_20349의 11장과 실제 시점·mask 품질로 좁힙니다. 통합 AI CSV를 사람 판정으로 import하지 마세요. 기존 Git 관리 `approved-inspection/frame-review.csv`와 `identity-review.csv`에 실제 사용자 판정을 기록합니다.

113프레임 원본 AI 관찰 중 ChatGPT 우선 82장을 모두 포함했습니다. 제안 수량만으로 3+8이 가능한 우선 후보는 한 개이며 모든 실물 관계는 pending, 완전 검수 그룹 0입니다. 대체 16쌍은 metadata-only 계획으로 다운로드하지 않았습니다. Final Gallery/Query/split/manifest와 Phase 2-B/모델 평가는 아직 미완료입니다.
