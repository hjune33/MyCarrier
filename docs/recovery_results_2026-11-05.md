# MyCarrier 복구 및 Phase 3 Validation 결과 — 2026-11-05

원본850장과 기존 고정분할을 과거 SHA-256으로 인증해 복구하고, 기존 공식 DINOv2 가중치로 실제 Validation Baseline을 완료했다. 기존 예비 실험·원본·가중치를 보존했다. Test 추론/평가 및 Head 학습은 실행하지 않았다.

## 복구와 재작업 구분

| 항목 | 실제 검증 결과 |
| --- | --- |
| 코드 | GitHub 복원용 브랜치 a0eaaa12b59d0d20296c6738ac9e8a1b2d8de5cf의 Phase1/2/3 코드를 fast-forward 복구 |
| 원본 | Drive174 ID·175세션·850파일/401,271,709bytes, 원본형식·EXIF/MPO 보존, 로컬0444 |
| 원본 매핑 | source manifest 전체SHA32ff7097… 일치. C21 동명HEIC2개는 원래 file-ID 별칭 그대로 |
| 전체 원본 동일성 | Phase1 inventory e2ffe636…·contact_index cd18be06…·duplicate_candidates fb865483… 전체SHA 모두 일치.850개 파일별원본SHA가 과거와 동일 |
| 초기 제외 | 두 줄 prior_visual_decisions.csv 전체SHA a49faeeb… 일치 |
| 사용자 검수 | 기존121개ID 승인·10장제외·22MPO frame0·19사진관계·실물관계·Holdout5개를 원문 근거로 재적용. 임의 신규승인0 |
| 기존 고정분할 | 과거 contract98fe1383… 전체SHA 복구에 성공. split/train manifest·ID순서·graph·NPZ5파일 모두 원래SHA와 완전일치 |
| 미복구 원문 | 미채택C106/C167/C169/C170/C171/C173/C174/C175의 AI초안설명8개와 과거생성시각/Audit context. 누락으로 명시하고 승인으로 승격하지 않음 |
| 재구축한 메타데이터 | 새Audit·review_context·review inventory·protocol/contract. 기존51cd… protocol/fe9a… inventory의 바이트복원으로 표시하지 않음 |

채택632장/제외10장/보류208장, 반복대표 미사용7장을 빼 실제625장이다. 고정분할은 Train73ID·378장 / Validation24ID·119장 / Test24ID·128장. C09/C10·추가실물3개의Holdout예약을 유지했다. physical_reid_ready/physical_aux_ready는false다.

[원본 인증](../recovery/2026-11-05/historical-source-verification.json), [원래 분할 인증](../recovery/2026-11-05/historical-partition-verification.json), [실행 시점과 후속 인증 구분](../recovery/2026-11-05/identity-addendum.json)을 확인한다. 실행본의 historical_manifest_byte_equality_verified=false는 원래review inventory/protocol 전체가 아니라는 뜻이며, 후속 증빙은 원본850장과 분할5파일의 정확복원을 별도로 인증한다. 실제실행입력·기존결과를 소급 수정하지 않았다.

## 실제 Baseline

- 모델: facebook/dinov2-base, revision f9e44c814b77203eaa57a6bdbbd535f21ede1415. 기존safetensors SHA d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841를 재다운로드 없이 오프라인 재사용.
- 완전checkpoint 로딩/Backbone 동결/CPU4threads, batch8. 기존 짧은변256 bicubic→중앙224→ImageNet전처리·MPO RGB frame0 유지.
- Train378+Validation119=497장, raw/L2 CLS float32[497,768] 두 배열 모두finite. 캐시 index에 Test행0개.
- Validation Gallery19ID, knownQuery76장, unknownQuery24장. Test의 원본 무결성만 검사했으며 Test임베딩/평가0, Head학습false.

| Validation 지표 | 값 |
| --- | ---: |
| Known Top-1 | 38.15789474% (29/76) |
| Known mAP | 0.55237455 |
| Threshold | 0.656487264606105 |
| 식별 Precision | 0.40983607 |
| 식별 Recall | 0.32894737 |
| 식별 F1 | 0.36496350 |
| FPIR | 0.50000000 (12/24) |
| FNIR | 0.67105263 (51/76) |

Threshold는 Validation 식별F1최대→FPIR최소→높은threshold 규칙으로 선택했다. 이는 Validation calibration 결과이며 독립Test수치 또는 실제공항Re-ID정확도가 아니다. 성능을 올리기 위한 데이터/threshold규칙 변경이나 Head학습을 진행하지 않았다.

실제 출력: `/workspace/carrier-runs/recovery-2026-11-05/phase3-baseline-validation-v1`.
캐시: `/workspace/carrier-runs/recovery-2026-11-05/phase3-cls-train-validation-v1`.
[metrics.json](../recovery/2026-11-05/phase3-baseline-validation-v1/metrics.json), [재개 명령](../recovery/2026-11-05/resume_command.txt).

## 해시와 실행 증빙

- 현재 protocol SHA `84c78077213da01b7f7b23c9d715540a4c0aef4cf04368f5a2007031bf97c4d2`.
- 현재 contract SHA ff1d0f9ac713c1ba8a07837d297fd6dcc45fd1cdddba9dcc46c382707d337805.
- 현재 review inventory SHA 48a04089bb0961978d196fe7769d5554fbd67469f14eda4ad06770f3935c8483.
- recovery contract SHA e4037d8ef3c1d5420b43154eeed877f24ea2c7515260442e7d009e42023a71cd.
- Python고유313테스트통과(전체308개+이후새5개), 실패/error/skip0. Node복원recipe6테스트통과. [전체검증](../recovery/2026-11-05/verification-final.json)에JUnit스코프/중복제외집계를 기록했다.
- Git에 담는 작은메타데이터 사본만으로 실제기존loader를 다시호출해497장선택/전체계약검증이 통과했다. ContactPNG·대형ZIP·실행채팅첨부가 없어도 원본Drive와 이 메타데이터로 이어갈 수 있다.

## 자동 복원과 보존

[복원 절차](RECOVERY.md): connector recipe→원본manifest로prepare-plan→독점복사/0444→과거inventory로850SHA검증→명시적recovery contract검증→새캐시/결과경로 Baseline.

원본이미지·모델·CLS캐시는 Git밖에 두고, 인증된source/분할/계약/검수CSV/관계배열/지표/재개명령을 `recovery/2026-11-05`에 보존한다. `.gitattributes`는 이 증빙의 개행을 보존해checkout변환으로SHA가 바뀌지 않게 한다. 원본이 있는Drive폴더의 구조·공유·파일을 수정하지 않았다. 원래회전영상결과5개파일의SHA도 그대로다.

원본과작업코드를 삭제·초기화하지 않는다. 같은Cloud디스크 checkpoint는 외부백업이 아니며 새Git변경의원격전송/독립저장소readback은 이 작업에서 수행하지 않았다. 원격백업완료로 표시하지 않는다. 다음단계에서도 별도지시전 Test/Head를 실행하지 않는다.
