# 실제 테스트와 검증 상태 — 2026-10-15

| 구분 | 실제 결과 | 의미와 한계 |
| --- | --- | --- |
| 신규 protocol/전처리 테스트 | Python10/10 통과 | 작은 fixture로 threshold 동률·누출 차단·동일실물 음성 차단·CSV 결정성·crop 검증 |
| 기존 selfshot 회귀 | Python18/18 통과 | 사용자 확인 ID/ROI·평가 규칙 유지 |
| 기존 CO3D 회귀 | Python62/62 통과 | 로컬 ZIP/서버 fixture·검수 gate·복원·선정 코드 검증 |
| 기존 HTTP Range | Node9/9 통과 | CRC/Range/재시도·불량 archive 차단 등 fixture 검증 |
| 실제 동결 추론 | MPS322입력/768D 완료 | model.eval·requires_grad=False·inference hook 확인, optimizer0 |
| 기존 전처리 호환 | 원본ROI36개 tensor 완전 일치 | baseline main.py processor 유지 |
| 기존 letterbox 재현 | 18embedding 최대 절대차0 | 이 Mac/가중치/장치의 결과, 다른 장치 보장 아님 |
| 실제 데이터 감사 | 75원본 SHA·디코딩,35archival source SHA,322입력 SHA·디코딩·unit vector | 인간 실물/ROI 품질 승인과 별개 |
| 실제 누출/threshold | source·physical 분리 및22개 threshold 재계산 통과 | 모두 development, untouched final Test 아님 |
| 실제 재계산 | 10개 CSV/JSON이 바이트 단위 동일 | verification.json에 파일명/수량 명시 |
| 완성 캐시 복원 | 322개 재사용/새 forward0 | 강제 중단 후 일부 캐시 복구의 새 실험은 미실행 |
| 그림 확인 | 그래프4개, Contact Sheet 대표2페이지 직접 확인 | 전체 frame의 사람 검수 통과 아님 |

자동 테스트 총99개가 통과했다. 테스트 로그에서 accept12·human_review completed·확정 그룹 등이 출력되는 부분은 **임시 합성 fixture**의 검증 결과이며 실제 CO3D 사람 검수나 실물 수가 아니다. 실제 확정 상태는 DATASET_AUDIT와 training-gate.json을 따른다.

실행 명령은 README, 실제 테스트 stdout/stderr는 results/logs, 실측 검증은 results/verification.json이다. 원본 baseline·identity-review·모델 SHA 불변을 확인했다. 기존 source 데이터의 모든 과거 파일을 새로 전수 디코딩한 것은 아니며 이번 사용 범위를 검증했다.

미실행: 사람 ROI 승인, 새 공항 촬영, 독립 final Test, 생성형 합성4개 ZIP 실험, 파인튜닝, 새 환경·외부 백업 복원. 현재 코드/테스트와 제한적 실제 실행 검증의 완료를 실서비스 검증 완료로 표현하지 않는다.
