# 승인 후보 14개 정밀 검토 — 사용자 검수 대기

2026-10-14, 로컬 macOS. 최신 원격 `bd2cda5`의 기록을 보존하고 이어서 작업했다. **후보 승인 14개는 유지하지만 최종 평가 개체 승인·완전 검수 실물 그룹은 0개다.** 운영 CSV와 기존 AI 제안을 변경하지 않았다. 실제 최종 Gallery/Query·split은 생성하지 않았다.

## 확인한 데이터와 새 도구

- 기존 두 배치의 원본 RGB·mask에 실제 접근했다. 14개 × 13쌍 = **RGB 182장·mask 182장**을 별도 데이터 루트에서 검증했다. 기존 84쌍을 SHA 검증 후 복사해 재사용하고 필요한 **98쌍만 새로 Range 다운로드**했다.
- 공식 서버의 archive 식별자 7개를 재확인하고 Phase 1 해시와 일치하는 metadata ZIP을 재사용했다. 새 이미지 수신 본문은 **11,025,049 bytes**, 전체 ZIP 다운로드는 없었다.
- 8개 새 파일 뒤 제어된 중단 → 176개 파일 재사용(원래 168개 + 중단 체크포인트 8개)·188개 추가 수신으로 복원했다. 후속 재실행은 364개 재사용·이미지 전송 0 bytes였다.
- `inspect_candidates.py`는 기존 `cli.py`의 후보 필터·카메라/시간 선정·CRC/SHA/디코딩·Range worker·mask 변환을 재사용한다. 기존 preview와 같은 선정 prefix를 사용해 시퀀스당 기존 6장을 보존한다. config와 원본 검수 CSV 해시를 고정하며 입력이 달라지면 중단한다.
- 먼저 시간 범위 5% 이상 간격의 13장 pool을 고정한다. 상대 품질 점수와 카메라 방향으로 Gallery 3·Query 10 역할을 **제안**한다. 카메라 방향은 의미상 정면·측면·후면 라벨이 아니다. 낮은 시점 차이나 유사 프레임은 별도 재검수 대상이다.
- 새 데이터 루트는 약 **204MiB**다. 로컬 같은 디스크의 추가 사본이며 외부 백업/클라우드 지속성을 증명하지 않는다. 기존 루트·Phase 1·베이스라인 등 **1,567개 기존 파일의 SHA-256**이 유지됐다.

## 육안 확인의 범위와 결과

직접 생성한 **42페이지의 RGB / overlay / foreground 182행**을 확인했다. 그중 새 428의 심한 흐림, 420의 잘림 RGB 2파일과 402·247의 mask 2파일은 원본 파일도 별도로 확인했다. 모든 182장의 원본을 각각 확대 검수한 것으로 주장하지 않는다. [visual-notes.json](visual-notes.json)의 근거는 **Codex AI 잠정 제안**이며 사람의 최종 품질/실물 승인이 아니다.

- 새 AI 제안: **제외 권고 69장·추가 검수 113장·최종 승인 0장**. 제외를 권고한 프레임도 운영 판정은 pending이다.
- 품질/잘림/유사 시점 문제 기록 82장, mask 문제 기록 55장. 두 목록은 겹칠 수 있다. 목록 밖의 프레임을 자동 합격으로 해석하지 않는다.
- Gallery/Query 간 dHash 거리 6 이하 제안 2쌍: **420의 1↔20**, **422의 1↔16**. 시간 간격을 통과해도 거의 같은 시점일 수 있어 AI 제외/재검수에 반영했다.
- RGB 동일 SHA-256은 0쌍이다. 시퀀스 사이 최소 dHash 거리는 9이며 threshold 6 이하 제안은 없다. 이는 실물 중복 없음의 증명이 아니다.
- 아래 ‘남은 수’는 AI 제외 권고를 사람이 확인했다고 가정한 **수량 상한**이다. 품질·mask·시점·실물 검증은 모두 남아 있으며 쓸 수 있는 이미지 수가 아니다. 11장 이상은 4개 시퀀스뿐이고 407은 한쪽 면 위주다. 현재 pool로 최소 10개 완전 검수 그룹을 확보했다고 볼 수 없다.

| 시퀀스 | AI 제외 / 재검수 | 중요한 문제 | RGB·overlay·foreground |
|---|---:|---|---|
| 420_58281_112667 | 12 / 1 | 앞면 반복·후면 없음·오른쪽 잘림, Gallery/Query 유사 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/420_58281_112667-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/420_58281_112667-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/420_58281_112667-p3.jpg) |
| 428_60218_117493 | 8 / 5 | 반복되는 흔들림/잘림·저조도, 상부 mask 파편 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/428_60218_117493-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/428_60218_117493-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/428_60218_117493-p3.jpg) |
| 501_72095_140314 | 7 / 6 | 윗면/부분 컷·손잡이 잘림·mask 혼입 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/501_72095_140314-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/501_72095_140314-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/501_72095_140314-p3.jpg) |
| 480_68481_133013 | 7 / 6 | 근접 본체 잘림 반복 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/480_68481_133013-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/480_68481_133013-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/480_68481_133013-p3.jpg) |
| 402_52476_102859 | 6 / 7 | 윗면 위주·손잡이 내부 바닥 mask 혼입 반복 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/402_52476_102859-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/402_52476_102859-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/402_52476_102859-p3.jpg) |
| 48_2727_7938 | 6 / 7 | 누운 앞면 위주·잘림·바퀴 mask 경계 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/48_2727_7938-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/48_2727_7938-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/48_2727_7938-p3.jpg) |
| 403_52904_103279 | 5 / 8 | 상부 잘림·태그/손잡이 mask 파편 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/403_52904_103279-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/403_52904_103279-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/403_52904_103279-p3.jpg) |
| 50_2955_8874 | 5 / 8 | 앞/뒤/옆면은 있으나 근접 경계 잘림 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/50_2955_8874-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/50_2955_8874-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/50_2955_8874-p3.jpg) |
| 188_20349_38443 | 4 / 9 | 상부/오른쪽 잘림, 어두운 후보 중복 비교 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/188_20349_38443-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/188_20349_38443-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/188_20349_38443-p3.jpg) |
| 422_58640_113583 | 3 / 10 | 손잡이 mask 혼입/소실·역광·유사 시점 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/422_58640_113583-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/422_58640_113583-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/422_58640_113583-p3.jpg) |
| 31_1262_4177 | 2 / 11 | 윗면 사선 위주·리본/하단 mask 경계 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/31_1262_4177-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/31_1262_4177-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/31_1262_4177-p3.jpg) |
| 247_26504_52260 | 2 / 11 | 역광 후면·하단 mask 결손 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/247_26504_52260-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/247_26504_52260-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/247_26504_52260-p3.jpg) |
| 407_54893_105739 | 2 / 11 | 누운 앞면 위주·바퀴/후면 증거 부족 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/407_54893_105739-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/407_54893_105739-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/407_54893_105739-p3.jpg) |
| 188_20330_37693 | 0 / 13 | 앞/뒤/옆면 확보 가능성, 손잡이/바퀴 mask 원본 재검수 | [p1](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/188_20330_37693-p1.jpg) · [p2](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/188_20330_37693-p2.jpg) · [p3](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/188_20330_37693-p3.jpg) |

## 실물 중복 비교

14개 사이의 91쌍을 [identity-review.csv](identity-review.csv)에 모두 pending으로 제공했다. [AI 제안](identity-review.ai-proposal.csv)은 동일 실물 근거 충분 0쌍, **고정 구조 차이 근거 제안 13쌍**, 현재 근거 판단 보류 78쌍이다. ‘different_evidence’는 사람에게 구조 차이를 확인받기 위한 제안으로 **다른 실물 확정·Hard Negative 승인**이 아니다. 모든 `identity_status`와 `human_relation`은 pending이다.

우선 `188_20330↔188_20349`(비슷한 둥근 2단 포켓), `188_20349↔247`(직사각/타원 배지), `48↔50_2955`(포켓·바퀴), `50_2955↔501`(손잡이 고정부), `420↔422`(보라 포켓·손잡이)를 비교한다. hash는 RGB/전경 구조·촬영 조건의 보조 지표이며 동일성을 증명하지 않는다.

- 어두운 후보: [dark-1](../../../datasets/co3dv2-approved-inspection/inspection/comparisons/dark-1.jpg), [dark-2](../../../datasets/co3dv2-approved-inspection/inspection/comparisons/dark-2.jpg)
- 빨강/분홍: [red-pink-1](../../../datasets/co3dv2-approved-inspection/inspection/comparisons/red-pink-1.jpg), [red-pink-2](../../../datasets/co3dv2-approved-inspection/inspection/comparisons/red-pink-2.jpg), [red-pink-3](../../../datasets/co3dv2-approved-inspection/inspection/comparisons/red-pink-3.jpg)
- 보라: [purple-1](../../../datasets/co3dv2-approved-inspection/inspection/comparisons/purple-1.jpg)

이 목록은 탐색 편의용이며 physical/duplicate/leakage group으로 지정한 것이 아니다. 불확실한 관계는 서로 다른 split에 배치하지 않는다. 다음 단계에서도 해소하지 못한 연결 후보는 최종 대상에서 보류/제외하는 방법을 우선 사용한다. 기존 CLI는 완전 검수된 실물 그룹 사이에 중복 의심 관계가 남으면 분할을 거절한다.

## 기존 보류 6개: 추가 수집 중단

기존 AI 제안 72장의 ID·timestamp·RGB/mask 경로와 파일 무결성을 다시 대조했다. 원본 CSV 사유의 미인용 쉼표 15행을 **별도 정규화 사본**에서만 복구했다. 제안/운영 파일은 바꾸지 않았다. [제외 권고 40장](held-reject.ai-proposal.csv)과 [추가 검수 32장](held-pending.ai-proposal.csv)을 분리 관리하며 최종 승인 0장, 추가 다운로드 0장이다.

| 시퀀스 | 제외 권고 / 재검수 | 이번 결정 |
|---|---:|---|
| 400_51412_101057 | 10 / 2 | 비닐·받침대가 반복. 깨끗한 mask 평가에서 제외할지 사용자 판단, 추가 수집 중단 |
| 428_60182_117245 | 5 / 7 | 저조도·가림·경계 결손 반복. 현재 잔여 수가 최소 11장 미달, pending 유지 |
| 253_27196_53613 | 6 / 6 | 여행용 바퀴 불명확·받침대 혼입 반복, pending 유지 |
| 399_50983_100007 | 4 / 8 | 바퀴/인출 손잡이 불명확·부분 컷, pending 유지 |
| 50_2977_9019 | 8 / 4 | 화면 밖 본체/클로즈업 반복, pending 유지 |
| 575_84524_166982 | 7 / 5 | 부분 컷·가림·mask 파편 반복, pending 유지 |

AI 제외가 확정된다는 가정에서도 각 잔여 수는 최소 3+8=11에 미달한다. 전체 시퀀스의 나머지 메타데이터 프레임에 좋은 사진이 없다고 증명한 것은 아니다. 이번에는 추가 다운로드를 멈추고 재검수/제외 판단을 기다린다. 기존 전체 pool sheet는 [이전 검수 안내](../review-round3/REVIEW_ADOPTION.md)에 있다.

## 사람이 입력할 항목

1. [검수 화면](../../../datasets/co3dv2-approved-inspection/inspection/index.html)에서 문제 많은 시퀀스부터 확인한다. [14개 Overview](../../../datasets/co3dv2-approved-inspection/inspection/contact-sheets/overview.jpg)와 위 페이지를 함께 본다. 페이지는 원래 자동 역할 `proposed`와 별도 AI 역할 `AI`를 모두 표시한다.
2. **작업용 검수 파일은 Git 관리 [frame-review.csv](frame-review.csv)와 [identity-review.csv](identity-review.csv)를 사용한다.** 로컬 화면의 사람 검수 CSV 링크도 같은 Git 관리 파일을 가리킨다. 생성 데이터 안의 초기 사본과 동시에 편집하지 않는다. AI 사본은 근거로만 읽는다.
3. 프레임 CSV의 `view_label`에 실제 front/side/back/oblique/top을 기록한다. `quality_problems`, `mask_problems`에는 관찰한 문제 또는 확인한 ‘이상 없음’을 쓰고, 미확인은 pending으로 적는다. 여행용 바퀴·본체/손잡이/태그 보존·가림·마스크 배경 혼입을 확인한다. 태그/손잡이를 전경에 포함하는 규칙도 정한다.
4. `proposed_role`은 Gallery/Query/Exclude/Pending 중 제안 변경이 가능하다. `decision=accept/reject/pending`, `reason`, 실제 `reviewer`, `reviewed_at`을 입력한다. accept는 **해당 프레임 품질 판단**이며 실물 동일성/최종 데이터셋 승인이 아니다. CSV의 sequence/frame/filename/timestamp/원본 경로는 바꾸지 않는다.
5. 실물 관계 CSV의 `human_relation=same/different/uncertain/pending`과 `evidence`, 검수자/날짜를 기록한다. 사진만으로 확정할 수 없으면 uncertain/pending을 유지한다. AI가 다른 구조 근거를 제안한 13쌍도 사람이 원본을 확인해야 한다. 실물 그룹·Hard Negative는 지금 자동 지정하지 않는다.
6. 원본 경로는 `datasets/co3dv2-approved-inspection/` 기준이다. **annotation frame_number와 파일명 숫자가 다른 경우가 실제로 있다**(예: 새 428의 annotation 143 → frame000177.jpg). CSV와 sheet에 두 값을 표시하고 원본 메타데이터로 대조했다. 파일명 숫자를 ID로 추정하지 않는다.

## 실제 검증과 남은 단계

- Python **25/25**, Node **9/9** 로컬 자동 테스트 통과. 새 합성 테스트는 결정적 역할/Contact Sheet 해시·CSV 편집 보존·원본 보존·경로 대응 변경 거절·입력 변경 거절·동일 RGB 제외 제안·AI 근거로 identity 승격 금지·사유 쉼표 복구를 검증했다.
- 실제 182쌍 CRC32·SHA-256·디코딩·metadata 크기/중앙 목록 대응 통과. 개별 CSV ID/원본 경로와 페이지 inventory를 대조했다. 같은 입력 재실행의 선택/CSV/이미지 해시가 일치했다.
- 실제 기존 review에서 select가 ‘10개 완전 검수 실물 그룹 필요’ 오류로 종료됐다. 실제 최종 selected/manifest/splits는 두 기존 루트와 새 루트에 없다. 분할 누출 테스트는 합성 fixture이며 현재 실물 중복 검증 완료를 뜻하지 않는다.
- **Phase 2-A 미완료.** 완전 검수 그룹 최소 10개 목표에서 현재 10개가 부족하다. 사용자 검수 → 운영 판정의 명시적 반영 → 살아남은 후보의 제한적 대체/새 후보 보충 → 등록 3·Query 8~12 프레임 재검수 → 실제 split/누출 검증 순서로 진행한다. 이 자료를 제공한 후 추가 수집은 기다린다.
- DINOv2/YOLO 추론·학습·FAISS·최종 성능 평가는 실행하지 않았다. Phase 2-B 50개도 충분한 표본이라 가정하지 않고 미등록/Hard Negative·독립 촬영 조건은 Phase 3 전에 재평가한다.

재현 명령은 [도구 README](../../README.md)의 ‘승인 후보 정밀 검수’ 절을 참고한다. 선택·검수 CSV·소용량 근거만 Git 관리하며 원본/마스크/Contact Sheet와 전체 cache는 Git 제외다.
