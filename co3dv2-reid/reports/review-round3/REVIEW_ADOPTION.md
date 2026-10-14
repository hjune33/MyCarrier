# Phase 2-A — 2차 검수 제안 반영·보류 품질 탐색

2026-10-14. **신규 후보 승인 9·제외 5·보류 4를 반영했다. 기존 400·428은 pending이며 모든 실물 동일성도 pending이다. 최종 Gallery/Query·split은 생성하지 않았다.**

## 입력의 출처와 병합

- 입력: 사용자 Downloads의 `MyCarrier_Phase2A_round2_review_proposal.csv`와 `MyCarrier_Phase2A_round2_review_notes.md`.
- 근거 문서는 **ChatGPT의 이미지 기반 잠정 판정**이라고 명시한다. 사용자의 이번 지시에 따라 후보 판정을 반영했지만, 이를 사람의 최종 실물 검증으로 바꾸지 않았다.
- 원문 근거는 [proposal-notes.md](proposal-notes.md), CSV 사본은 [proposal.csv](proposal.csv), 원본 SHA-256·정규화 내역은 [input-provenance.json](input-provenance.json)에 보존한다. BOM·CRLF를 제거한 Git 사본과 별도로 원본 바이트 사본은 Git 제외 `datasets/co3dv2-review-inputs/`에 있다. Downloads 원본은 수정하지 않았다.
- 신규 CSV의 기존 pass/fail·빈 항목과 `ChatGPT_assisted_visual_review` 출처를 유지했다. 빈 시점·품질·mask 항목을 pass로 채우지 않았다. pass도 대표 6장에 대한 제안 값이며 최종 등록/Query 전체 합격을 뜻하지 않는다.
- CSV의 후보 accept와 시점 pass를 분리해, 형태 승인 중 시점 확인이 남은 항목도 반영할 수 있게 했다. 최종 선정 조건의 시점·품질·mask·실물 검증 기준은 유지했다.
- 기존 로컬 pilot CSV가 legacy pending-only 사본으로 돌아와 있었으나 Git CSV와 imported JSON에는 이전 5개 승인이 남아 있었다. [history/](history/)에 운영 사본을 보존한 뒤 Git의 기존 판정을 기준으로 동기화해 승인 기록을 잃지 않았다.
- 400은 제안 문서의 받침대/비닐 혼입 근거로 mask fail 권고를 기록했고 pending을 유지했다. 428은 기존 quality/mask fail을 유지하고 새 제안의 근거를 덧붙였다.

| 범위 | 후보 승인 | 제외 | 보류 | 실물 동일성 |
|---|---:|---:|---:|---|
| 기존 12개 | 5 | 5 | 2 | 전부 pending |
| 신규 18개 | 9 | 5 | 4 | 전부 pending |
| 병합 30개 | 14 | 10 | 6 | 전부 pending |

모든 `physical_group`, `duplicate_group`, `hard_negative_with`는 빈칸이다. 현재 최종 선정 가능 실물 그룹은 **0개**다. `review-import --candidate-only`로 이를 검증하고, 실제 select가 불완전 검수 오류로 종료되는 것을 확인했다. 후보 수만으로 분할하지 않았다.

## 보류 후보의 대체 프레임

각 보류 시퀀스에서 아직 받지 않은 12쌍을 시점·시간 간격으로 선정했다. 총 **RGB 72장·mask 72장**을 추가 다운로드했다. 전부 CRC32·SHA-256·디코딩을 통과했고 decode rejection은 0개다. 추가 수신 본문은 **9,784,034 bytes**다.

같은 시퀀스 안에서 전경 내 선명도·노출·mask의 이미지 경계 접촉을 보조 점수로 비교했다. 시간 간격을 유지한 상위 6장과 전체 12장의 sheet를 모두 제공한다. **높은 점수가 mask 정확도·온전한 본체·다중 시점 합격을 보장하지 않는다.** 예를 들어 400은 비닐 질감, 575는 mask 파편이 높은 점수를 얻을 수 있다. 순위 외의 프레임도 함께 검수해야 한다.

아래 이미지는 로컬 데이터에 대한 링크이며 GitHub에 이미지 파일을 올리지 않았다.

| 보류 ID | 상위 비교 후보 6장 | 전체 pool 12장 | 추가로 확인할 문제 |
|---|---|---|---|
| 253_27196_53613 | [sheet](../../../datasets/co3dv2-round2/quality-search/contact-sheets/253_27196_53613.jpg) | [pool](../../../datasets/co3dv2-round2/quality-search/pool/contact-sheets/253_27196_53613.jpg) | 여행용 바퀴 증거, 받침대가 전경에 포함되는지 |
| 399_50983_100007 | [sheet](../../../datasets/co3dv2-round2/quality-search/contact-sheets/399_50983_100007.jpg) | [pool](../../../datasets/co3dv2-round2/quality-search/pool/contact-sheets/399_50983_100007.jpg) | 온전한 본체·손잡이·바퀴가 보이는 시점 수 |
| 50_2977_9019 | [sheet](../../../datasets/co3dv2-round2/quality-search/contact-sheets/50_2977_9019.jpg) | [pool](../../../datasets/co3dv2-round2/quality-search/pool/contact-sheets/50_2977_9019.jpg) | 일부 잘린 프레임이 남아 있는지, 충분한 다른 면 확보 |
| 575_84524_166982 | [sheet](../../../datasets/co3dv2-round2/quality-search/contact-sheets/575_84524_166982.jpg) | [pool](../../../datasets/co3dv2-round2/quality-search/pool/contact-sheets/575_84524_166982.jpg) | 근접·부분 컷, mask 파편·본체 누락과 가림 |
| 400_51412_101057 | [sheet](../../../datasets/co3dv2-pilot/quality-search/contact-sheets/400_51412_101057.jpg) | [pool](../../../datasets/co3dv2-pilot/quality-search/pool/contact-sheets/400_51412_101057.jpg) | 새 후보에도 관찰되는 비닐·받침대 혼입 |
| 428_60182_117245 | [sheet](../../../datasets/co3dv2-pilot/quality-search/contact-sheets/428_60182_117245.jpg) | [pool](../../../datasets/co3dv2-pilot/quality-search/pool/contact-sheets/428_60182_117245.jpg) | 어두움·가림·mask 경계 결손이 충분히 줄었는지 |

[frame-review.csv](frame-review.csv)는 전체 pool 72쌍의 개별 검수 양식이다. 모든 decision을 pending으로 생성했다. 실제 선택을 강행하거나 Gallery/Query 역할을 부여한 파일이 아니다. 원본 RGB·mask를 열 때 `batch`와 상대 경로를 사용한다.

## 실제 평가에 필요한 추가 검수와 완료 조건

1. **여행용 적합성:** 제안 승인 9개도 사람이 형태·바퀴·손잡이 근거를 확인한다. 받침대/장비 케이스와 혼동되는 후보는 근거 없이는 승격하지 않는다.
2. **개별 프레임:** 등록용은 본체와 식별 단서가 충분히 보이는 선명한 사진, Query는 의도한 시점·가림 난이도를 기록한다. 잘림·노출·흐림·타 물체 가림과 정답 식별 가능성을 검사한다.
3. **mask 의미 품질:** 본체 누락·파편·받침대/손/바닥 혼입을 확인한다. 바퀴·손잡이·태그의 포함 규칙을 고정한다. 디코딩·크기·전경 비율 통과를 의미 품질 합격으로 사용하지 않는다. 사용 가능한 원본 mask·프레임이 부족하면 보류 또는 제외한다.
4. **시점·중복:** 정면·후면·측면·사선의 실제 범위, 유사 연속 프레임, 등록/Query 중복을 검수한다. 특히 407·420·501의 미확인 시점과 247·428·480·501의 미확인 품질 항목을 채워야 한다.
5. **실물 동일성:** 시퀀스 내 일관성, 시퀀스 간 동일 물체의 재촬영 가능성, 태그·손상·포켓·손잡이 등의 근거를 확인한다. 색·모델 차이 또는 SHA/dHash 비교만으로 서로 다른 실물이라고 확정하지 않는다. 현재 identity 상태와 실물 그룹은 변경하지 않는다.
6. **유사 후보:** 검정/남색·빨간색·보라색 비교 목록은 제안 문서의 추가 검수 대상으로 유지한다. 실물 비중복 확인 전에는 Hard Negative로 지정하지 않는다.
7. **최종 구성:** 실제 실물 검증과 품질·mask·시점 조건을 충족한 최소 10개 그룹이 준비된 뒤 등록 3장·Query 8~12장을 선정하고, 추가 프레임을 다시 검수한다. 그 후에만 실제 split·미등록·누출 검증을 진행한다. 14개 후보 승인으로 조건이 충족된 것으로 계산하지 않는다.

현재 identity 검증이 전부 pending이므로 완료 조건은 충족되지 않았다. 미등록·Hard Negative 표본의 충분성과 독립 촬영 세션·현장 일반화는 Phase 2-B/3에서 별도로 검토한다. DINOv2 추론·파인튜닝은 수행하지 않았다.

## 검증과 보존

- Python 21/21·Node 9/9 로컬 자동 테스트 통과. BOM·시점 미확인 부분 승인, 후보-only 그룹 지정 차단, 품질 순위의 pending 상태·pool 재사용·CSV 보존을 검증했다.
- 검색 재실행 시 기존 48개/96개 파일을 재사용하고 이미지 전송은 모두 0 bytes였다.
- 기존 원본·파생 이미지·sheet·cache·preview manifest·Phase 1/베이스라인 등 697개 보호 파일의 해시가 유지됐다. 기존 진행 기록을 삭제하지 않았다.
- 소용량 검색·검증 증빙은 [quality-search/](quality-search/), 통합 상태는 [validation-results.json](validation-results.json)에 있다. 원본 이미지·mask·pool sheet는 Git 제외다.
- 현재 실행 환경은 로컬 macOS다. 클라우드 저장 지속성과 외부 백업을 검증한 것으로 보고하지 않는다.
