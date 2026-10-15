# 실행 요약 — 2026-10-15

## 결과물과 Git

- 시작점: [index.html](index.html). 최종 결과 [PRESENTATION_RESULTS.md](PRESENTATION_RESULTS.md), [발표 원고](PRESENTATION_SCRIPT.md), [7장 PPTX](MyCarrier_midterm_20261016.pptx).
- 작업 브랜치: `experiment/finetuning-necessity-study`. 시작 base `4e6c42b3c1847239ab68f064c76bfe113777483c`를 원격과 대조 후 기존 깨끗한 managed worktree에서 이어갔다. 다른 synthetic checkout의 미커밋 파일은 그대로 보존했다.
- GitHub 결과물 커밋: [046f0f456952e1663cdd9a7453a01e2dc1940a59](https://github.com/wnsdn822/MyCarrier/commit/046f0f456952e1663cdd9a7453a01e2dc1940a59). 코드·그래프·PPTX·보고서를 포함하는 결과물 커밋이며, 이 요약에 커밋 링크를 기록한 후속 문서 커밋도 같은 브랜치에 포함한다.
- main `bd3a8756ee5cbdceb27c7e308cd1a0cf34c6f3b6`, Draft PR #1 `phase2/co3dv2-reid-dataset` / `4fd0292fbbd5a3f3b962b1a42ecebfeeb11dc45c`는 수정하지 않는다.

## 기존 실측 재사용과 이번 작업의 차이

| 구분 | 실제 수행·결과 |
|---|---|
| A 기존 | Frozen DINOv2 322개 입력, 기본 4개 실물/Query 7장 Top-1 0/7, 기존 테스트 총 99개 통과 기록 |
| B 이번 재계산 | Positive 21·Negative 45 이미지 쌍/음성 실물 관계 6개. 중앙값 0.585297/0.617636, AUC 0.480423, 같은 원본 음성 4쌍 제외 0.512195 재확인 |
| B 라벨 감사 | 기존 400개 점수·threshold 0.79에서 F1 0.820513→0.744186. 음성 8행을 양성으로 정정한 영향. 원래 점수·보고서 보존 |
| B 신규 실제 실험 | ABO 10상품/27장, Gallery 10/Query 17, Top-1 6/17, pairwise AUC 0.645644. 물리 실물 확인 0, 상품 수준 개발 탐색 |
| 실제 신규 다운로드 | 이미지 참조 40건 중 고유 원본 37개/19,487,148 bytes. 메타데이터·README·라이선스 포함 파일 본문 총 113,427,712 bytes. 500MB 이내 |
| 실제 신규 모델 실행 | ABO 입력 27개, MPS batch forward 14회, CLS768·L2·동결·학습 0. Phase A는 새 모델 추론 0 |
| CO3D | 기존 RGB/Mask 9쌍 민감도 진단 재사용. 오늘 새 이미지·추론 0, physical ID 승인 0 유지 |
| Roboflow | 공개 탐지 과제·표시 라이선스만 조사. 원본 다운로드·새 모델 추론 0 |
| 발표 산출물 | PNG 9개(필수·Hard Positive 6개 + ABO 3개), 보고서·통합 HTML·원고·7장 PPTX(native 차트 4개/표 2개) |

모델 `facebook/dinov2-base` revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`. weights SHA `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` 전후 일치. RGB Letterbox224·BICUBIC·회색 배경·ImageNet mean/std 계약을 재사용했다. ABO는 전체 카탈로그 이미지, 자체 촬영은 ROI여서 입력 영역 조건은 다르다. 상세 환경·hook·실제 시간은 `abo/summary.json`에 있다.

## 실제 검증

- 이번 자동 단위 테스트 **39개 통과**: 새 수치 6 + 새 ABO 안전성 5 + 기존 study 10 + 기존 selfshot 18. 과거의 전체 99개와 구분한다. CO3D 테스트 62개·Node 9개는 이번에 다시 실행하지 않았다.
- 원본 CSV 4개 SHA 일치, 기존 결과·전처리 코드의 Git diff 0. Gallery/Query 원본 SHA 중복 0. 기본 counts·AUC·혼동행렬·F1 및 동일 Query 비교 조건 일치.
- ABO 27장 source SHA 재검증, 고정 계획 SHA 일치. 저장된 embeddings로 이미지 쌍 351개의 cosine과 Query 17개의 예측을 다시 계산해 CSV·요약과 일치했다. 이 재계산은 신규 모델 입력에 추가하지 않았다.
- 로컬 HTML 링크 참조 35개 파일 존재·누락 0, PNG 9개 디코딩, 실제 그래프·한글·배치 검수 완료.
- PPTX 구조·레이아웃·글꼴 지정·native 차트/workbook 참조·첫 도구 재불러오기 검증 통과. 최종 PPTX를 다시 읽어 7장 모두 렌더·시각 검수했다. SHA `aa86617bec069ffcb5b317dfd6b07d8d5dd1afe9900ad38fce58949a77364e93`.
- 고정 계획을 report로 저장할 때 마지막 줄바꿈만 달라진 SHA 불일치를 발견했다. JSON 내용은 같음을 확인하고, 추론 전에 고정한 원본 바이트를 그대로 보존하도록 수정했다. 선택·역할·점수 변경은 없다.

## 미완료·해석 제한

브라우저의 보안 정책이 로컬 `file://` 열기를 거절하여 **실제 브라우저 렌더 검증은 blocked**다. 대체 경로로 우회하지 않았다. 로컬 HTML을 사용자가 직접 열어볼 수 있는 파일과 모든 자산은 준비했다. PowerPoint/Google Slides 앱의 직접 편집·슬라이드쇼 검증도 미실행이다.

사람 ROI 최종 승인 0, 독립 final Test 실물 0, ABO의 물리 실물 확인 0 및 실사/렌더링 여부 unknown을 유지한다. 크기·배경·시점 영향은 C 가설이며 파인튜닝 필수성·효과·공항 일반화는 D 미검증이다. 최종 판단 C(근거 부족)를 유지한다.

원본 JPG/MOV, 데이터셋 archive, weights, embeddings, 인증정보는 Git에 추가하지 않는다. 라이선스·권리 표시는 DATASET_COMPARISON.md와 abo/ATTRIBUTION.md에 있다. 다음 작업은 유사한 별개 실물의 독립 촬영·권한·정답·사람 ROI 확보와 고정 평가 프로토콜에서 Frozen/Metric Learning 비교다.
