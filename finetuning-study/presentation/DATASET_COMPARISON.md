# 추가 데이터셋 비교 — 2026-10-15

이번에는 ABO를 우선 조사하고 실제 상품 수준 평가까지 완료했다. CO3Dv2는 기존 진단을 재사용했고, Roboflow는 탐지 자료 적합성만 확인했다. 세 데이터셋의 ID 단위를 섞지 않는다.

| 항목 | ABO | 기존 CO3Dv2 Suitcase | Roboflow Suitcase/Luggage |
|---|---|---|---|
| 공식 사용 조건 | CC BY 4.0; 출처·라이선스·변경 표시 | 기존 release 내 LICENSE 및 Meta 공식 조건 CC BY-NC 4.0; 비상업·출처 표시 | 프로젝트별 조건; 확인 페이지에 CC BY 4.0 표기, 원출처 권리 확인 별도 |
| 현재 접근 | 공식 메타데이터 16 shard 및 원본 37개 실제 수신 | 공식 metadata ZIP `suitcase_000.zip` HEAD 200 / 26,545,940 bytes; 기존 캐시 사용 가능 | 검색 URL 본문 접근 실패. 개별 프로젝트의 공개 설명은 일부 확인; 다운로드 미실행 |
| 수량 근거 | 147,702 레코드 전수 파싱. `SUITCASE` 429레코드/420 item ID/2,209 고유 이미지 참조 | 기존 감사 742시퀀스/136,667 경로, 136,515 비자리표시자 기록; 품질 승인 수와 다름 | Suitcase detection 공개 페이지 Images 2,269 표시. 전체 프로젝트 수이며 suitcase 실물/사진 수는 unknown |
| 실제 이번 확보·사용 | 이미지 참조 40건/고유 파일 37개. AI 검수 후 10상품/27장 추론 | 새 이미지 0, 새 추론 0. 이전 RGB/Mask 9쌍 진단 재사용 | 새 이미지·추론 0 |
| ID·다중 시점 | `(item_id, domain_name)` 게시 식별자; 상품별 이미지 목록. 물리 실물 ID 없음 | sequence·frame·camera·mask; 시퀀스 간 다른 실물 보장 없음 | 확인된 과제는 Object Detection. instance Re-ID 정답 확인 못함 |
| 유사 외형 | 실제 10상품 중 보라색 softside 2상품, 검은색 2상품 등 존재. 전부 같은 모델 HN은 아님 | 검수 중인 비슷한 후보 존재, physical 승인 0 유지 | 개별 실물 관계·유사 상품 수 unknown |
| 원본 용량·전송 | 전체 원본 archive 공식 표기 110GB는 받지 않음. 이번 파일 본문 약 113.43MB | 전체 suitcase ZIP 합계는 기존 감사 119.853GB. 이번 이미지 전송 0 | 전체·필요 전송량 unknown; raw 미수신 |
| 연결 난이도·용도 | metadata→이미지 경로→기존 RGB 전처리로 연결 완료. 상품 검색 진단용 | 기존 Range·ROI·mask 코드 재사용 가능. 먼저 실물·ROI 사람 검수 필요 | 탐지 crop 진단 가능성을 별도 검토. 실물 Positive/Negative 평가에 바로 사용 불가 |

ABO의 `SUITCASE` 분류에는 VR 운반 케이스·세트 등도 있어 420개를 검증된 여행용 캐리어 또는 실물 420개라고 말하지 않는다. 해당 분류의 2,209개는 image metadata로 해결되는 참조 수이며 전체 이미지를 열어 확인한 수가 아니다. 다중 이미지가 있는 고유 item ID는 392개, 해당 분류 spin 레코드는 0이었다. `LUGGAGE` 등은 지갑·액세서리가 섞여 별도 여행용 실물 수로 합산하지 않았다. 키워드·분류 탐색 합집합 853레코드/839 ID는 탐색 후보 수다.

## ABO 선택과 실제 실행

1. 메타데이터 schema와 category를 읽고 16 shard 전체를 파싱했다.
2. `amazon.com`·`SUITCASE`·single product·최소 4개 이미지 참조 조건에서 item ID 순서로 10개를 선택했다. 상품명을 보고 세트/VR 케이스를 제외했다.
3. 각 상품 main + 처음 3개 other 이미지를 확인했다. 공통 설명서가 반복되어 참조 40건은 고유 파일 37개였다. RGB 사진을 AI가 시각 검수했으며 사람 최종 승인은 0이다.
4. 설명서·크기 도표·부분 확대·다중 상품·동일 사진 치수 overlay를 제외했다. 점수를 보기 전에 27장의 역할과 SHA를 `abo/plan.json`으로 고정했다. Gallery=main 1장/상품, Query=나머지 1~3장/상품이다.
5. Gallery/Query 및 상품 간 원본 SHA 중복 0. 이는 near duplicate나 상품 동일 모델 여부까지 모두 검증한 것은 아니다. 상품 10개의 물리 실물 관계는 전부 미확정이다.
6. 동결 DINOv2 revision 일치, weights SHA 전후 일치, eval/no-grad/inference-mode hook 확인. 27입력·MPS·14 batch forward·학습 0, 실제 모델 실행 약 2.17초(다운로드·검수 시간 제외).

상품 수준 Top-1 **6/17**, pairwise AUC **0.645644**, positive/negative 중앙값 **0.583262 / 0.490545**. 양성 25·음성 326 이미지 쌍/음성 상품 관계 45개다. Top-1 실패 11개는 `abo/ranking.csv`와 `product_retrieval_failures.png`에서 확인한다. 다른 상품 최고 cosine **0.924025**, 같은 상품 최저 **0.225441**의 실제 이미지도 저장했다. 이는 물리 실물이 확인된 Hard Negative 쌍이 아니라 **상품 수준 후보**다.

다운로드 파일 본문 합계 **113,427,712 bytes**: listings archive 87,480,320 + image metadata 6,430,535 + 고유 원본 37개 19,487,148 + 공식 README/라이선스 29,709 bytes. HTTP 헤더·브라우저 정책 페이지 응답은 이 파일 본문 원장에 포함하지 않는다. 사용자 한도 500,000,000 bytes 이내이며 확보 전 여유 약 6.5GiB, 확보 후 원장 여유 6,890,979,328 bytes였다. 임시·영구 캐시 복사에 따른 파일 시스템 공유/할당량은 전송량과 구분한다. 원본과 임베딩은 Git 제외 `datasets/abo-pilot-20261015/`에 보존했다.

## CO3Dv2 재사용 범위

공식 README의 시퀀스 기반 3D 자료 구조와 현행 비상업 조건을 다시 확인했다. 기존 release 메타데이터 ZIP HEAD는 200이었으나 오늘 모든 이미지 ZIP/Range 접근을 다시 보장한 것은 아니다. 기존 선택 다운로드 구현과 캐시는 있다.

기존 `../results/CO3D-background-sensitivity.csv` 9행에서 동일 ROI RGB/Mask cosine은 약 0.8475~0.9400이었다. 이 자료는 A 기존 진단이며 신규 추론이 아니다. 사람 실물·mask 승인과 최종 ROI 확정이 없으므로 정식 다중 실물 정확도로 승격하지 않았다. ABO가 성공했으므로 CO3D 대체 추론을 추가로 반복하지 않았다.

## Roboflow 확인 범위

검색 URL은 도구에서 본문 접근 실패였다. 공개 Suitcase detection 페이지는 Object Detection / CC BY 4.0 / Images 2,269를 표시했다. 해당 총량이 실제 suitcase 이미지 수나 독립 실물 수라는 보장은 없고 원저작권·물리 ID는 확인하지 못했다. 개별 raw 다운로드와 학습은 하지 않았다. 별도 X-Ray Baggage 페이지는 Object Detection / CC BY 4.0 / 원본 Images 1,569·증강 version total 3,771을 표시했지만 RGB 외관 재식별과 과제가 달라 채택하지 않았다.

## 다음 선택

오늘 발표에는 자체 촬영 실물 평가와 ABO 상품 수준 탐색을 분리해 사용한다. 이후 최우선은 유사한 별개 실물 3쌍 이상을 직접 촬영하거나 사진 기증을 받아, 물리 ID·촬영 회차·권한·사람 ROI를 함께 확정하는 것이다. ABO는 비용 없는 후속 상품 검색 진단에 재사용할 수 있으나 공항 실물 정답을 대신하지 않는다. CO3D는 기존 후보의 사람 검수부터 진행하고, Roboflow 탐색 확대는 후순위다.

## 공식·공개 근거 (2026-10-15 확인)

- [ABO 공식 페이지·용량·라이선스](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), [root README](https://amazon-berkeley-objects.s3.amazonaws.com/README.md), [listings schema](https://amazon-berkeley-objects.s3.amazonaws.com/listings/README.md), [image schema](https://amazon-berkeley-objects.s3.amazonaws.com/images/README.md).
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 및 로컬 `abo/LICENSE-CC-BY-4.0.txt`. 데이터·이미지 credit: **Amazon.com**; dataset: Guillaumin, Dideriksen, Deng, Arora, Collins, Malik 및 ABO 팀. 사진 예시는 축소·배치했다. 모델 입력은 RGB 변환·letterbox·정규화를 적용했다. 라이선스 링크와 변경 표시를 유지하고 권리자의 보증이나 후원을 의미하지 않는다.
- [CO3D 공식 README](https://github.com/facebookresearch/co3d), [Meta 데이터 사용 조건](https://ai.meta.com/datasets/co3d-downloads/). v2 내부 LICENSE의 기존 확인은 `projects.md` Phase 1 기록과 구분해 보존한다.
- [Roboflow 검색](https://universe.roboflow.com/search?q=suitcase), [Suitcase detection 공개 모델 페이지](https://universe.roboflow.com/yus-workspace-qaqn2/suitcase-detection-6wyfg/model/14), [X-Ray Baggage](https://universe.roboflow.com/vladutc/x-ray-baggage/dataset/3). 탐지 모델의 공개 mAP를 MyCarrier 성능으로 인용하지 않는다.
