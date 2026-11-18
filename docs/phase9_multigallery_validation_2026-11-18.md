# Phase 9 — 다중 등록 이미지와 미등록 거절 검증

2026-11-18 (Asia/Seoul). **고정 Last2 seed42·epoch3에서는 2장 등록이 같은 Validation Query의 FNIR을 낮췄다.
같은 FPIR 상한에서 미등록 오수락 건수는 줄지 않았다.** 다음 독립 검증 후보는 2장 평균 prototype + Score-only다.
독립 평가 데이터는 확인되지 않았으며, 이번 결과는 기존 Phase 8 seed42 임베딩의 재계산과 추가 분석이다.
새 학습·모델 추론·독립 Test를 수행하지 않았다.

## 입력과 보호

- 기존 모델 `carrier-runs/phase7-local-2026-11-18/last2-v1/epoch-003.pt`, SHA
  `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`를 고정했다.
- 실제 새 인스턴스 복원 때 저장했던 `restored-validation.npz`, SHA
  `18df68cf87a8d57f8aa8348588568fe6f752eb4baf5e096f93756f56eafdfeac`를 재해시하고
  checkpoint·v2 Lock·정확한282행의 membership/order와 함께 검증했다. config·완료 marker SHA도 확인했다.
- v2 Lock `519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3`와 연결된 metadata 증거를
  기존 loader로 검증했다. 원본 이미지의 raw/pixel 전수검사는 Phase 8 증거이며 이번에는 다시 열지 않았다.
- 기존 Phase 5 Test·v2 Test의 이미지·특징·성능 결과를 이번 비교/선택에 사용하지 않았다.
  데이터 loader의 고정 분할·예약 metadata 검증은 Test 추론과 구분한다.
- 모델 추가 학습0회, 모델 추론0회, 원본 이미지 읽기0회, 유료 GPU 사용0회다.
  계산은 Mac의 기존 NumPy 환경에서 수행했으며 MPS 모델 추론이 새로 실행됐다고 표시하지 않는다.
- 원본·기존 모델·v2 Lock·Phase 7/8 결과를 유지했다. 실물5개 예약도 유지하되 나머지3개 source ID 미매핑을
  임의로 해소하지 않았다. 전체5개의 기계적 제외가 입증됐다는 뜻은 아니다.

[입력/코드 증빙](../experiments/phase9-multigallery-2026-11-18/results-v1/analysis-context.json) ·
[분석 계획](../experiments/phase9-multigallery-2026-11-18/analysis-plan.json) ·
[실행 명령](../experiments/phase9-multigallery-2026-11-18/execution-commands.json)

분석 계획 SHA는 `9b9a3a9d733061510dc0a87ae628e56765c0bcc311045dc3c610571c622787db`다.
Phase 8 결과를 이미 알고 작성한 후속 분석 계획이며 새로운 독립 사전등록 연구라고 하지 않는다.

## 동일 Query 비교와 누출 차단

v2 원래 Validation은 Gallery64장·Known Query158장·Unknown60장이다. 원래 Lock/역할을 바꾸지 않고
Phase 8의 점수와 무관한 raw SHA 순서로 Known Query1장/ID를 두 번째 등록 사진으로 선택했다.
선택 사진과 같은 반복 view group을 **두 방식 모두**의 Query에서 제외했다.

| 항목 | 1장 등록 | 2장 등록 |
| --- | ---: | ---: |
| 등록 사진 | 64장 | 128장 |
| 검색 ID prototype | 64개 | 64개 |
| Known Query | 94장·50 ID | 동일94장·50 ID |
| Unknown Query | 60장·17 Proxy ID | 동일60장·17 Proxy ID |

2장 방식은 각 unit embedding의 평균을 다시 정규화한다. 두 사진을 별도 검색 ID로 늘리지 않는다.
Query 순서·행 목록·cohort SHA `cc392d2233636634442b1502a539140df905a0fafd288edb9c0a96bf80eac751`가
같음을 검사했고, Gallery/Query의 경로·raw/pixel SHA·반복 view group 겹침을 차단했다.
14개 Gallery ID에는 남은 Known Query가 없어 해당 ID의 Known 검색 성능은 이 보조 비교에서 확인하지 못했다.
원래 Known158 결과와의 차이를 Gallery 효과로 계산하지 않는다.

이는 알려진 중복/반복의 차단이다. 실제 촬영 세션·물리적 동일성·전체 인터넷 원출처 독립성의 증명은 아니다.
새 독립 촬영에서는 등록2장과 Query를 처음부터 분리한다.

[Gallery overlay](../experiments/phase9-multigallery-2026-11-18/results-v1/gallery-overlays.json)

## Score-only 주 비교

Top-1/mAP의 분모는 Known94다. ID당 prototype 하나이므로 AP는 정답 ID의 reciprocal rank다.
F1은 identity F1이며, 잘못 수락한 Known은 FP와 FN 양쪽에 포함한다.
FPIR은 Unknown 수락/60, FNIR은 Known의 거절 또는 오인식/94다.

| 등록 | Known Top-1 | Known mAP |
| --- | ---: | ---: |
| 1장 | 80/94 = 85.11% | 0.893662 |
| 2장 평균 | 82/94 = 87.23% | 0.906669 |

각 Gallery에 대해 Validation에서 threshold를 따로 정했다. 상한5%/10%는 Unknown 수락 최대3/6건이며,
최소 FNIR → 최대 F1 → 낮은 FPIR → 높은 threshold 순으로 동률을 정한다.

| FPIR 상한 | 등록 | score threshold | F1 | 실제 FPIR | FNIR | Known 정답 수락 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5% | 1장 | 0.7094194513137506 | 0.662069 | 3/60 = 5.00% | 46/94 = 48.94% | 48 |
| 5% | 2장 | 0.7254211227258719 | 0.756410 | 3/60 = 5.00% | 35/94 = 37.23% | 59 |
| 10% | 1장 | 0.6890006260622897 | 0.675325 | 6/60 = 10.00% | 42/94 = 44.68% | 52 |
| 10% | 2장 | 0.7070059653125683 | 0.760736 | 6/60 = 10.00% | 32/94 = 34.04% | 62 |

2장 등록의 FNIR 감소는 각각 **11.70%p/10.64%p**, Known 정답 수락은11/10건 증가다.
같은 Validation에서 선택·평가한 개발 수치이며, 새로운 독립 성능 향상이 재현된 것은 아니다.
고정 모델의 기존 Phase 8 seed42 수치와 재계산 결과가 일치했다.

![Score-only threshold별 FPIR–FNIR](../experiments/phase9-multigallery-2026-11-18/summary-v1/score-only-fpir-fnir.svg)

[전체 운영점](../experiments/phase9-multigallery-2026-11-18/results-v1/operating-points.csv) ·
[1장 threshold sweep](../experiments/phase9-multigallery-2026-11-18/results-v1/reduced_single-threshold-sweep.csv) ·
[2장 threshold sweep](../experiments/phase9-multigallery-2026-11-18/results-v1/reduced_mean2-threshold-sweep.csv)

## 미등록 캐리어 거절과 다양성의 범위

현재 Unknown은60장·17 Proxy ID·16개 locked source leakage group이다.
C246/C268은 같은 source group을 공유한다. 독립 실물17개·독립 촬영자16명 또는 색/브랜드의 충분한 다양성으로
확대하지 않는다. 시각 속성을 새로 검수하거나 Unknown을 추가하지 않았다.

| 상한 | 1장 → 2장 오수락 | 오수락 발생 Proxy ID | ID macro FPIR | 기존 오수락 거절 / 새 오수락 |
| --- | --- | --- | --- | --- |
| 5% | 3 → 3건 | 2 → 1개 | 4.90 → 4.41% | 1 / 1건 |
| 10% | 6 → 6건 | 4 → 3개 | 9.31 → 8.82% | 2 / 2건 |

Unknown25/60장의 Top-1 Gallery ID가 바뀌었다. 2장 등록5% 운영점의 오수락3건은 C222의4장 중3장에
집중됐고, 10% 운영점에서는 C222가4/4장 수락됐다. 일부 ID 평균이 낮아진 것만으로 강건한 거절 개선이라고 하지 않는다.
Unknown score 중앙값은0.54418→0.57953, 95백분위는0.70932→0.72192로 올라갔다.

**미등록 FPIR 자체의 감소는 이 동일 상한 비교에서 관찰되지 않았다.** 관찰한 이득은 같은 오수락 예산에서의 FNIR 감소다.
한 건이 FPIR1.67%p이며 같은 ID/출처의 상관도 있다. 3/60과6/60에 대한 단순 Wilson95% 기술치는
각각1.71–13.70%, 4.66–20.15%지만, 같은 Validation threshold 최적화와 상관 때문에 독립 보장 구간으로 해석하지 않는다.

[Unknown 요약](../experiments/phase9-multigallery-2026-11-18/summary-v1/unknown-summary.csv) ·
[ID별 결과](../experiments/phase9-multigallery-2026-11-18/summary-v1/unknown-by-id.csv) ·
[출처 group별 결과](../experiments/phase9-multigallery-2026-11-18/summary-v1/unknown-by-source-group.csv) ·
[동일 Query 전환](../experiments/phase9-multigallery-2026-11-18/summary-v1/paired-unknown-transitions.csv)

## Calibration 민감도와 Margin 대조군

점수와 무관한 기존 leakage-group5fold를 유지해 나머지 Query에서 threshold를 맞추고 held-out Query에 적용했다.
checkpoint가 전체 Validation에서 선택됐으므로 **Query OOF도 독립 모델 Test가 아니다.**

| Calibration 상한 | 등록 | Score-only OOF F1 | 실제 OOF FPIR | OOF FNIR |
| --- | --- | ---: | ---: | ---: |
| 5% | 1장 | 0.648276 | 6.67% | 50.00% |
| 5% | 2장 | 0.730769 | 6.67% | 39.36% |
| 10% | 1장 | 0.666667 | 8.33% | 46.81% |
| 10% | 2장 | 0.753086 | 10.00% | 35.11% |

2장의 FNIR 이득 방향은 같지만5% 목표는 둘 다 초과했다. OOF fold별 threshold를 단일 배포 threshold로 쓰지 않는다.

Margin은 다른 ID의 Top-1−Top-2 cosine 차이이며 대조군으로만 실행했다.
2장 등록의 개발 FNIR은5%/10%에서36.17%/30.85%로 낮아졌지만,
OOF의 실제 FPIR은 **11.67%/16.67%**로 각 목표를 초과했다(OOF FNIR37.23%/35.11%).
Score-only를 주 기준으로 유지하고 Margin 채택은 보류한다.

[OOF 운영점](../experiments/phase9-multigallery-2026-11-18/results-v1/oof-operating-points.csv)

1장 score threshold를 그대로2장에 이전하는 별도 대조에서는 FPIR이5% 목표에서8.33%,10% 목표에서15.00%였다.
따라서 threshold는 모델·전처리·등록 사진·ID 수·calibration population과 함께 묶어야 한다.
이번2장 개발 threshold도 새 독립 Gallery의 운영 보장값으로 복사하지 않는다.

[Threshold 이전 대조](../experiments/phase9-multigallery-2026-11-18/results-v1/single-threshold-transfer.csv)

## 선택 상태와 독립 평가 준비

다음 독립 검증 후보는 **기존 Last2 seed42·epoch3 + 2장 normalized-mean Gallery + Score-only**다.
모델을 바꾸거나 새 seed를 고르지 않았다. 선택 범위는 이번에 비교한 두 등록 방식과 같은 Validation Query뿐이다.
5% 개발 threshold는0.7254211227258719,10%는0.7070059653125683이다.
`production_recommended=false`, `independent_test_completed=false`로 기록했다.

[개발 등록 정책 Lock](../experiments/phase9-multigallery-2026-11-18/development-registration-policy-lock.json)

신규 독립 자료로 승인·채택된 manifest는0장이다. 확인한 로컬 dataset/연구 metadata 범위에 한정한 결론이며,
사용자 전체 파일·Drive를 전수 조사한 것은 아니다. 독립 평가 준비는 아래 문서와 metadata-only gate를 제공한다.

- 실제 실물·권리/동의·출처·개인정보·비합성 원본 검수를 분리한다.
- 새 Calibration/evaluation은 실물·출처·세션 단위로 분리하고, 각 ID 등록2장과 별도 Query를 사전 지정한다.
- 같은 Query로1장/2장을 비교하고, 새 Calibration에서 각각 threshold를 맞춘 뒤 evaluation은 봉인한다.
- 실물3개의 매핑과 전체 보호 registry를 완성하기 전 준비 gate를 통과시키지 않는다.
- 새 독립 평가 실행은 이번 작업에 포함하지 않는다. 기존 두 Test는 계속 보호한다.

알려진 metadata 보호 목록은 실제로 도출했다. source ID516개·source component524개·raw/pixel SHA 각1,965개·
view group1,943개를 포함하며, 기존 config의 전처리도 실제 operational manifest에 연결했다.
새 사진0장·실물3개 미매핑·전체 물리적 제외 coverage 미완료로
[현재 준비 검사](../experiments/phase9-multigallery-2026-11-18/independent-preparation/operational-readiness.json)는
의도대로 `blocked`다. 알려진 그래프의 제외 목록과 모든 실물/웹 출처의 독립성 입증은 구분한다.

[독립 평가 프로토콜·수집 양식·재개 명령](phase9_independent_evaluation_protocol.md)

## 검증과 보존

자동 테스트 **200개 통과**. 세부 결과는 [최종 테스트 XML](../experiments/phase9-multigallery-2026-11-18/final-tests-v2.xml)을 따른다.
새 검증은 동일 Query·입력 SHA·Test marker 차단·독립 count/rank 검산·오수락 전환·독립 준비 누출 gate를 다룬다.
공통 retrieval/v2 loader와 기존 Phase 8 오탐 코드의 회귀 테스트도 실행했다.
합성 자동 테스트와 실제 보존된 모델 벡터의 재계산을 구분한다.

별도 cosine/정답 순위·reciprocal-rank mAP·TP/FP/FN/TN 계산으로 실제 결과를 교차 검산하고,
Score-only의 모든 threshold 수락 상태를 별도 loop로 확인했다. 세 Gallery 모드의 Phase 8 저장 결과도 일치했다.
이것은 기존 checkpoint 복원의 재현 증거를 재검증한 것이며 새 모델 인스턴스 추론·독립 Test를 실행한 것은 아니다.

[수치 검증](../experiments/phase9-multigallery-2026-11-18/results-v1/result-verification.json) ·
[기존 산출물 보존](../experiments/phase9-multigallery-2026-11-18/preservation-verification.json)

보존 검사는 기존 파일2,073개의 SHA 일치와 AGENTS.md/projects.md/.gitignore의 원래 본문 보존을 확인했다.
기존 모델의 Phase 8 외부 백업은 그대로 유지했다. 이번에는 새 가중치나 외부 모델 백업을 만들지 않았다.
GitHub에는 코드·작은 결과/프로토콜·해시 증빙을 반영하며 원본·가중치·NPZ는 넣지 않는다.

다음 작업은 실물3개 매핑과 실제 독립 촬영 자료 확보다. 충분한 Known/Unknown 실물·출처·촬영 세션을
확보하고 사전 고정한 기준으로2장 등록의 이득과 미등록 거절을 검증한다. 현재 FPIR5% 운영 보장을 주장하지 않는다.

GitHub payload `55284a9e80d54e510189965e9c20274c4676d5f4`를 기존 비공개 작업 브랜치에 Push했고 원격 SHA 일치를 확인했다. main은 불변이다. [Push 검증 영수증](../experiments/phase9-multigallery-2026-11-18/git-push-verification.json)을 따른다.
