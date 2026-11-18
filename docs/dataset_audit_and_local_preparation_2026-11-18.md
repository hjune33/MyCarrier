# MyCarrier 확장 데이터셋 검수·로컬 파인튜닝 준비

2026-11-18 (Asia/Seoul). **전체 바이트·디코딩·신규 시각 검수 완료. 7번 실제 Mac 점검은 사용자 지시로 범위에서 제외했다.**
파인튜닝·모델 추론·학습 코드 변경·가중치 업데이트·유료 GPU 생성은 수행하지 않았다.
기존 AGENTS/projects, Phase 4~5 결과와 코드를 확인하고 동일 Head-only 브랜치에서
새 검수 자료만 추가했다. 신규 라벨과 최종 v2 분할을 승인하지 않았다.

## Drive 업로드 확인 범위와 기존/신규 집계

`캐리어사진` 루트 `1ahliT3jK5Zlo6y09JAUC4pXM9VfGnPoW`에서
**C01~C517 중 C138을 제외한 516개 ID 폴더가 모두 존재하며 비어 있지 않다.**
ID 폴더516개와 세션517개, 총1,033개 하위 목록을 직접 조회했다. 어느 목록도
100개 반환 제한에 도달하지 않았고, 이미지가 ID 바로 밑에 잘못 놓인 경우는 없었다.

| 범위 | ID 폴더 수 | 이미지 파일 수 | bytes |
| --- | ---: | ---: | ---: |
| 과거 원본 snapshot | 174 | 850 | 401,271,709 |
| 현재의 과거 ID 폴더 | 174 | 851 | 401,476,105 |
| 신규 C176~C517 | 342 | 1,688 | 378,973,580 |
| 현재 합계 | **516** | **2,539** | **780,449,685** |

증가분은 1,689파일이다. 신규342개 폴더의1,688장 외에 기존 Test ID **C37에
`1793931259128naU_cJ5c1.webp` 1장이 추가**됐다. 이 사진도 C37 전체 예약에 포함한다.
과거850개는 Drive ID·이름·크기·폴더 소속이 모두 metadata상 일치했다.
ID 수는 폴더 라벨 수이며 검증된 물리적 실물 수가 아니다.

전체 약0.727GiB는 현재 Drive에 보이는 파일 목록의 크기다. **신규 원본의 예상
업로드 파일 목록이 없어, 원래 올리려던 모든 사진의 업로드 완료까지 확정하지는 않았다.**
C517의 파일명 인덱스에는8/9가 없지만 의도적 사진 선택일 수 있다. 번호 공백으로
누락을 확정하거나 임의 사진을 생성하지 않았다. 현재 목록·빈 폴더·바이트 검증과
의도한 원본 앨범의 완전성은 [upload-completeness.json](../audits/2026-11-18/upload-completeness.json)에 구분했다.

[원본 목록](../audits/2026-11-18/drive-files.json) ·
[직접 조회 증빙](../audits/2026-11-18/direct-listings)

## 바이트·디코딩·중복 검증

전체 **2,539/2,539장 디코딩 성공**, 크기 불일치0, 누락0을 확인했다. 모든
프레임을 실제로 읽었으며 원본의 size/mtime과 SHA는 검수 전후 동일했다. 기존
850개 파일은 과거 **raw SHA850/850·pixel SHA850/850**이 모두 일치했다.

| 검증 | 실제 결과 |
| --- | ---: |
| 전체 파일·bytes | 2,539 / 780,449,685 |
| decode 성공 / 크기 불일치 | 2,539 / 0 |
| raw·pixel 완전 중복 그룹 | 각각0 |
| pHash distance≤6 후보 | 28쌍 |
| ID 내부 / 교차 ID 후보 | 24쌍 / 4쌍 |
| 기존 승인 MPO frame0 재사용 | 22장 |
| ID별 contact sheet | 516개 |

교차 ID 4쌍 중 C98/C103은 같은 이미지 SHA에 연결된 기존 사용자 판정
`confirmed_distinct/not_duplicate`를 재사용했다. 새 미해결 후보는
**C246/C268, C36/C381, C62/C432**의3쌍이다. 모델 임베딩은 만들지 않았다.
28쌍을 확정 중복28개라고 해석하지 않으며, 완전 중복0이라는 결과도 기존
반복 대표 미사용·제외·불확실 관계 계약을 해제하는 근거가 아니다.

기술적 extension/format 불일치22개는 전부 기존 JPG suffix의 MPO container다.
각22개는 동일 byte/pixel과 기존 대표 frame0 승인이 확인돼 손상이나 새 미검수
프레임으로 처리하지 않는다. `review_required.csv`의 일반 technical reason과
`existing_frame0_review_reused`를 함께 읽어야 한다.

[전체 인벤토리](../audits/2026-11-18/media-v1/inventory.csv) ·
[실제 검수 요약](../audits/2026-11-18/media-v1/summary.json) ·
[수신·복사 검증](../audits/2026-11-18/download-readback-verification.json) ·
[유사 후보](../audits/2026-11-18/media-v1/perceptual_candidates.csv)


원본은 새 검수 미러 `/workspace/datasets/carrier-audit-2026-11-18`에 읽기 전용
바이트 사본으로 둔다. Drive 원본 이름·ID·내용·공유 설정을 바꾸지 않는다. C21의
동명 HEIC 두 개는 과거의 Drive ID 기반 경로 매핑을 그대로 사용해 덮어쓰지 않았다.
provider checksum이 반환되지 않은 상태에서 로컬 SHA를 provider SHA라고 표시하지 않는다.

기술적 중복은 raw SHA와 EXIF/RGB 정규화 pixel SHA로 확인한다. 두 종류의 그룹이
동일 파일을 가리킬 수 있으므로 단순히 그룹 수를 더해 중복 이미지 수로 보고하지 않는다.
pHash distance≤6은 검토 후보일 뿐 실물 동일성·라벨 병합·새 Negative의 증거가 아니다.

## 확장자 호환성

| 확장자 | 현재 파일 수 | 해석 |
| --- | ---: | --- |
| JPG | 395 | 과거 MPO container는 기존 대표 frame0 승인 근거와 함께 구분 |
| WebP | 1,820 | decoder/바이트 검증과 라벨 승인은 별개 |
| AVIF | 203 | 아래 단계별 호환성 확인 필요 |
| PNG | 89 | EXIF/RGB·투명 배경 규칙은 기존 방식을 유지 |
| HEIC | 32 | pillow-heif 지원 필요, 원본 재인코딩 없음 |

AVIF는203장·53 ID에 걸쳐 있고, C326~C377의 **52 ID는 AVIF만** 있다.
C288은 AVIF1장+WebP3장이다. 현재 Cloud의 Pillow12.3에서 실제 AVIF 샘플을
기존 `read_representative_image()`로 RGB 디코딩하는 데 성공했다. 반면 기존
`_scan()`은 확장자 allowlist에 AVIF가 없어 `unsupported_file`로 처리했다.
이는 디코더 오류라는 뜻이 아니다. 기존 고정 Phase 2 구조·소속·해시 계약도 신규
데이터를 자동 채택하지 않는다. 허용 목록/새 계약 지원은 승인 후 별도 구현 범위로 남겼다.

메타데이터에서 기존 **확장자 발견 조건만** 적용하면2,336파일이며, 해당 엔트리2개
이상을 가진 ID는464개다. 예약26 ID·140장을 제외하면2,196파일·438 ID다.
신규342 ID에서는1,485파일·290 ID가 이 조건을 만족한다. 이는 실제 학습 가능
규모나 승인된 독립 Positive 수가 아니다. 고정 계약, 디코딩, 중복, 관계와 라벨 조건을
추가로 통과해야 한다. Mac의 해당 Python/decoder 버전은 아직 점검하지 못했다.

[실제 AVIF 단계 프로브](../audits/2026-11-18/avif-stage-compatibility-probe.json) ·
[조건별 metadata 상한](../audits/2026-11-18/extension-compatibility-metadata-only.json)

## 시각 검수와 미승인 라벨

신규342 ID의1,688장과 예약된 새 C37 1장, **신규1,689개 파일 전부의 frame0
미리보기를 실제로 확인**했다. A/B 두 범위의86개 시트와 일부 원본 확대 사진을
사용했다. 모든 원본을 full resolution으로 검토한 것은 아니며, 미리보기는 가려진
물체·미세 결함·물리적 동일성·AI 미사용·정확한 출처를 증명하지 못한다.
독립 객체 탐지기나 학습된 Re-ID 모델을 실행하지 않았다.

| 우선 확인 사례 | 관찰과 처리 |
| --- | --- |
| C446/C447 | 같은 listing형 파일명 prefix와 배경, 회전·손잡이 상태가 달라진 같은 wheeled duffel 가능성. 두 ID 공동 검수 대기, 자동 병합/Negative 확정 없음 |
| C291/C292 | 리브 하드케이스·배경 유사성과 스트랩/스티커 차이. 제품·출처·실물 관계 확인 후보 |
| C237/C179 | 배경 또는 옆에 다른 가방 형태가 함께 보이는9장. 실제 물체·display/depiction 여부와 foreground 대상 범위 확인 필요 |
| C435/C445/C499/C516 | 합성된 여러 view의 콜라주7장. 여러 물리적 실물이라고 단정하지 않음 |
| C333/C328/C178 등 | 휴대폰 UI·검은 여백이 큰 사진. 정보 손실·source 영향 검수 |
| C331/C335, C481/C483 | vanity/traincase 또는 shopping cart/프레임 형태. 프로젝트의 대상 범위 확인 필요, 자동 제외 없음 |
| C491 | 바닥의 두 shell/wheel 부분이 한 캐리어의 두 절반일 수 있음. 복수 실물/ID 혼합으로 확정하지 않음 |

부품 근접뷰는 추가 정보가 될 수도 있으므로 일괄 제외하지 않았다. 같은 배경이나
같은 제품의 색·크기 차이도 동일 실물의 증거가 아니다. 일부 판매자/제품군 공통
배경은 향후 source/product 누출 검토 대상으로만 기록했다.

**신규 라벨 승인0, ID 병합0, 최종 분할 배정0**이다. 기존850장은 실제 바이트와
픽셀 일치가 확인됐으며 과거의 검수 범위 내에서만 근거를 재사용한다. 과거
저신뢰 Proxy 승인을 물리적 실물 검증으로 승격하지 않는다.

파일명만 같은631개 파일은 일반 export명(`s-l1600` 등) 충돌이며, 같은 이름의
크기가 서로 달라 byte duplicate631개로 집계하지 않았다. 번호/폴더 불일치37개는
모두 과거 자료이며 확정 ID 오류로 간주하지 않았다. source형 prefix의 유의미한
교차 ID 후보는 C446/C447이다. 최종 중복 판단은 파일명 대신 바이너리 증거를 따른다.

[전체 신규 시각 검수 CSV](../audits/2026-11-18/visual-new-files-combined.csv) ·
[coverage 증빙](../audits/2026-11-18/visual-new-files-coverage.json) ·
[원본별 사용자 검수표](../audits/2026-11-18/user-review-queue.csv) ·
[초기 승인 대기 snapshot](../audits/2026-11-18/new-file-review-required.csv)

로컬 이미지 증거는 [A 시트](/workspace/carrier-runs/audit-2026-11-18/visual-a/index.html)와
B의 `/workspace/carrier-runs/audit-2026-11-18/visual-b`에 있다. Git에는 CSV/JSON과
시트 SHA만 보존하고 원본·시트 사진은 추가하지 않는다.

## 평가용 예약과 v2 분할안

기존 Phase 5 Test24 ID는 평가된128장만 빼는 방식이 아니라 **ID 전체와 그
raw/pixel·원본 파생 연결 성분**을 모든 v2 Train/Validation/Test에서 제외한다.
현재 해당 폴더는130장(과거129+새 C37 1)이다. C09/C10의10장과 합쳐
직접 예약은 **26 ID·140장**이다. 중복 연결로 추가로 예약/검토할 대상은 최종 분석을 따른다.

사용자가 **C09/C10을 포함한 총5개**라고 직접 확인했다. 총수 확인은 완료됐고
기존5개 예약을 유지한다. 나머지3개의 사진/새 ID 매핑은 아직 확인되지 않았다.
임의로 신규 폴더를 이 실물들과 연결하지 않았으며, 매핑이 해결되지 않으면
최종 학습 분할을 승인하지 않는 조건이다.

기존 개발97 ID·497사용 이미지는 v2 Train 후보로만 재사용하는 안이다.
과거 모델 선택에 노출된 ID나 그 원본/제품/출처 연결을 새 독립 Validation/Test로
넣지 않는다. 새 Validation/Test는 승인된 신규 ID의 독립 연결 성분에서 확보한다.
실물·원본/중복·제품·source 그룹을 쪼개 비율을 맞추지 않고, 불확실 관계는 먼저 격리한다.

직접 예약만 뺀490 ID·2,399파일은 검수 전 상한이다. 과거97개 개발 ID와 신규342개만
쓰는439 ID의 `263/88/88` 예시 등은 **라벨 승인·관계 해결을 가정한 산술 제안**이며
실제 생성된 분할이 아니다. 실제 수량·known/unknown 역할·Gallery/Query는 승인
manifest와 누출 그룹으로 정하고 그때 별도 v2 protocol을 hash 고정해야 한다.

최종 연결 분석은 [eligibility-v2](../audits/2026-11-18/eligibility-v2/summary.json)를
따른다. raw/pixel 완전 복사 연결로 추가 예약되는 ID는0개다. 신규 pHash·출처/제품
관계 후보는 다음6개 검수 연결 성분으로 묶었으며, 물리적 ID 병합은 하지 않았다.

- C36–C381
- C62–C421/C422/C430/C431/C432/C433
- C246–C268
- C291–C292
- C446–C447
- C448/C452/C453/C454/C459

관계 검수 대상은 기존 개발2 ID와 신규18 ID·102장이다. **신규342 ID·1,688장에서
이 교차 관계 검수 대기만 제외한324 ID·1,586장도 기술적 상한일 뿐**, 나머지
라벨/출처·물체 범위·독립 뷰·원래 제외 계약을 통과한 학습 규모가 아니다.
신규 승인된 학습/평가 ID는0개이고 실제 v2 split은 만들지 않았다. 기존 개발97 ID의
사용497장 hash는 모두 확인했으며, 해당 폴더 전체509장을 자동 재채택하지 않았다.

[상세 분할안](v2_split_proposal_2026-11-18.md) ·
[예약 denylist](../audits/2026-11-18/evaluation-reservation-denylist.json)

## 7번 제외와 학습 방식별 이론 자원 비교

**사용자가 7번 실제 Mac 점검을 이번 작업에서 제외했다.** 따라서 실제 CPU/GPU·
통합 메모리·여유 공간·현재 PyTorch MPS를 검증한 것으로 기록하지 않는다.
사용자는 해당 장비가 Mac Studio라고 확인했지만 현재 연결된 실행기는 Linux Cloud이고
직접 Mac 터미널이 붙어 있지 않았다. 후속 확인에서 앱의 **Codex Remote 호스트는
존재**했다. 다만 이 Cloud 도구에 해당 호스트로 새 명령을 전송/생성/이관하는 기능이
없어 실제 프로브는 실행하지 못했다. 별도 SSH 설정부터 할 필요는 없다. 기존
Remote 작업에서 [읽기 전용 요청](mac_studio_remote_probe_request_2026-11-18.md)을 실행하면 된다. Cloud probe의
`executed_on_mac=false`를 Mac 검사 성공으로 표시하지 않았다. 실제 Mac의 학습용
Python에서 [probe_local_mac.py](../scripts/probe_local_mac.py)를 실행한 JSON이 필요하다.
프로브는 설치·모델 다운로드·학습 없이 하드웨어와 선택적2×2 MPS 행렬 연산만 확인한다.

아래는 float32 가중치·gradient·AdamW 두 moment의 **이론 최소량**이며 activation,
Python/OS, decode/prefetch, workspace, allocator와 checkpoint 중복 메모리를 제외한다.
실행 성공·전체 peak 또는 시간 측정값이 아니다. LoRA도 전체 깊이의 activation과
역전파 비용이 남으므로 parameter 수만큼 RAM/시간이 줄어드는 것으로 해석하지 않는다.

| 방식 | 학습 parameter(Head 포함) | 최소 weight/grad/AdamW 메모리 |
| --- | ---: | ---: |
| CLS Head-only | 98,432 | 약1.50MiB + CLS, Backbone 미로드 |
| Q/K/V LoRA rank4 / rank8 | 319,616 / 540,800 | 약335.16 / 338.53MiB |
| 마지막2 / 4block+norm+Head | 14,278,784 / 28,457,600 | 약494.06 / 656.33MiB |
| 전체 Backbone+Head | 86,678,912 | 약1,322.62MiB |

기존 코드는 최종 CLS만 받는 Head 학습 구조이므로 그 캐시로 LoRA/Backbone 학습을
대신할 수 없다. Backbone을 바꾸면 원본 이미지·새 학습 graph·새 캐시/provenance가
필요하다. 부분 학습의 prefix token cache도 현재 없으며 이번에 만들지 않았다.
과거 모델·CLS·Test 결과와 별도 버전으로 연구해야 한다.

조건부 권고는8GiB에서 CLS Head 우선,16GiB에서 작은 rank4/8 LoRA,
24/32GiB에서 LoRA 또는 마지막2block부터 검토하는 것이다. 64GiB 이상이어도
전체 학습은 데이터 품질과 일반화를 확인한 뒤의 후보로 둔다. 원래P16/K2 batch32를
작은 batch의 gradient accumulation으로 바꿔도 loss의 Negative 집합은 같아지지 않는다.
학습 시간·유효 batch·MPS backward의 지원과 안정성은 승인 후 실제 Mac에서 별도 측정해야 한다.

[전체 자원 계산·공식 근거·Mac 프로브 방법](local_finetuning_feasibility_2026-11-18.md)

## 보존·Git 및 다음 진입 조건

기존 추적 파일423개(append 허용 projects 제외)의 SHA를 보존 snapshot과 대조해
**전부 불변**임을 확인했다.
기존 Phase 4~5 결과·분할·라벨·학습 코드는 수정하지 않았다. 이전 Cloud의 가중치와
CLS/실험 배열은 이 새 환경에 자동 복원되지 않았고 복원 완료로 기록하지 않았다.
Drive 원본, Git의 기록, 현재의 검수 미러를 각각 구분한다. 검수용 패키지만 Cloud
별도 환경에 설치했고 Mac 패키지나 학습 의존성을 설치하지 않았다.

Git에는 새 검수 도구·작은 manifest·검증·CSV·분할 제안·보고서와 projects 추가분만
반영한다. 원본·가중치·캐시·시각화 사진은 Git 밖에 둔다. 같은 Cloud의 미러/시트는
별도 외부 백업 완료를 뜻하지 않는다. 조회 snapshot의 Git checkpoint는 `1e136d0`이며
실제 최종 Push와 해시 검증은 후속 기록을 따른다.

현재 학습 진입을 확정하지 않는다. 남은 데이터 조건은 **평가용 실물 ID 매핑,
신규 라벨/출처·관계 검수, AVIF·v2 구조 지원 방침과 새 분할 승인**이다.
실제 Mac 측정은 이번 범위에서 제외됐고, 장비 적합성 검증은 향후 별도 학습 작업에서 다룬다.
본 작업에서 파인튜닝을 시작하지 않으며, 승인 후 별도 작업에서 구현·자원 probe와
학습을 진행한다.

Mac 연결 후속 확인: [접근 기능 검증](../audits/2026-11-18/mac-studio-remote-access.json).
Codex Remote가 미연결이라고 판단하지 않으며, 현재 Cloud 명령 전송 기능과 구분한다.

새 검수/다운로드 보호 테스트17개(바이너리 검수13+복사 보존4)가 통과했다.
이 합성 검증은 실제2,539파일 검수와 구분한다.

최종 Git 반영: payload `febf2b77cdc530a3b485e114c2a858fc6b83be16`를
`codex/head-only-finetuning-20261105`에 Push했고 git ls-remote와 GitHub connector의
SHA 일치를 확인했다. [원격 확인 기록](../audits/2026-11-18/git-push-verification.json).
