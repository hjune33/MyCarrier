# Phase 4 — DINOv2 Head-only 파인튜닝 작업 인계

> 후속 통합 상태 — 2026-11-05: 사용자 요청에 따라 기존 Head-only 브랜치에 Phase 3 복구 및 Phase 4 실제 학습 코드를 통합한다. 실제 12개 학습과 Validation 비교, 선택 모델·threshold 고정, 검증 결과는 [최신 결과](phase4_head_results_2026-11-05.md)와 [실행 방법](phase4_head_usage.md)을 따른다. Test는 미실행이다. 아래 본문은 f15a653 당시의 초기 인계 기록으로 보존하며, 원격 Push/기존 오반영 브랜치 정리 여부는 projects.md의 후속 확인 기록을 따른다.

기준일: 2026-11-05  
상태: **Phase 3 Validation Baseline 보고서 확보 / Head 학습 코드·학습 결과는 아직 원격 브랜치에서 검증되지 않음**

## 근거
- 기존 계획: [head_only_finetuning_plan.md](head_only_finetuning_plan.md)
- 2026-11-05 Codex 실행 보고서: [recovery_results_2026-11-05.md](recovery_results_2026-11-05.md)
- 기본 코드: `dinov2-carrier-baseline/` (기존 Phase 1~3 코드를 상속)
- 원격 기준 브랜치: `codex/phase2-phase3-restore-20261103` (`a0eaaa12b59d0d20296c6738ac9e8a1b2d8de5cf`)

## 이전 작업 결과(첨부 보고서 기준; 이 브랜치에서 재실행하지 않음)
- Google Drive 원본: 174 ID, 850장. 파일별 SHA 검증 및 고정 분할 복구 성공 보고.
- Proxy 121 ID / 채택 632장, 반복 대표 미사용 7장으로 **사용 625장**.
- Train 73 ID·378장 / Validation 24 ID·119장 / Test 24 ID·128장.
- 모델: `facebook/dinov2-base`, revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`, frozen CLS 768차원.
- 전처리 실측: 짧은 변 256 bicubic resize → 중앙 224 crop → ImageNet 정규화. MPO RGB frame 0.
- Train+Validation 497장 CLS 캐시 생성 보고; **Test CLS 0장**.
- Validation: Gallery 19 ID, known query 76, unknown query 24.
- Known Top-1 **29/76=38.1579%**, known mAP **0.55237455**.
- 식별 Precision **0.40983607**, Recall **0.32894737**, F1 **0.36496350**.
- FPIR **12/24=0.50**, FNIR **51/76=0.67105263**.
- Validation threshold **0.656487264606105** (식별 F1 우선, FPIR·높은 threshold 동점 규칙).
- 보고서상 Python 313개, Node 복원 recipe 6개 테스트 통과. **이번 브랜치에서 테스트를 재실행한 것은 아님**.
- 2026-11-05 Cloud의 신규 코드·원본 이미지·CLS 캐시·모델 파일·원래 2026-11-05 `recovery/` 디렉터리 등은 이 Git 브랜치에 자동 전송되지 않음. 첨부 보고서는 상태 증빙이며 재현 가능한 전체 실행 산출물의 대체품이 아니다.

## 다음 구현 범위
1. 현재 브랜치의 코드와 `projects.md`, 기존 계획·보고서를 읽고 **2026-11-05 Cloud의 새 코드/메타데이터가 Git에 없는지** 먼저 확인한다. 필요하면 최신 변경을 검증하여 가져온다. 임의 분할·라벨 재생성 금지.
2. 실제 manifest·contract·고정 Train/Validation이 복원됐는지 해시와 역할 검증. Test의 라벨/임베딩/지표는 모델 선택에 사용하지 않는다.
3. Validation 오류 쌍과 중앙 크롭에서 대상이 잘리는 사례 확인. 전처리를 변경한다면 Baseline과 Head의 임베딩/Validation을 같은 조건으로 다시 계산하고 별도 버전으로 저장한다.
4. Backbone을 완전 동결한 채 **Train CLS만**으로 Projection Head의 Linear/MLP와 SupCon/Triplet을 실험. 고정 프로토콜의 positive/negative/mask 계약 준수; 실제 grad·optimizer·seed·checkpoint·collapse/overfit 검증.
5. 구조·seed·threshold는 Validation만으로 선택. Baseline과 Head에 공통 Gallery/Query·평가코드 적용.
6. Train 임베딩의 유사한 다른 Proxy ID 쌍 Top 30을 Hard Negative **후보**로 출력하고, 사람이 실제로 다른 실물인지 확인하기 전에는 확정 Hard Negative라고 부르지 않는다.
7. 선택을 고정한 뒤에만 Test 실시. Proxy 결과를 공항 실제 물리적 Re-ID 정확도라고 주장하지 않는다.

## 완료 기준과 보관
- 코드 구현/자동 테스트/실제 Head 학습/Validation 비교는 각각 독립적으로 완료 여부를 기록한다.
- 모델·원본 이미지·CLS·체크포인트·대형 실험 결과는 Git 밖의 영구 저장소에서 관리하며 복원·SHA를 검증한다.
- GitHub에는 코드·소형 설정·검증 가능한 요약·`projects.md`만 올린다.
- 비용 발생 RunPod 사용은 별도 승인. `projects.md`에 실제 커밋, 실행 환경, 측정 수치, 미검증 항목을 추가한다.
