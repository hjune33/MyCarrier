# 사전 고정 평가 프로토콜

2026-10-15. 이 문서와 config.json/plan.json은 새 임베딩·전처리 비교 전에 고정한다.
과거에 본 자체 촬영 자료는 전부 development 데이터다. 아래 transfer는 physical/source 분리된
탐색적 calibration transfer이며, 손대지 않은 최종 Test라고 부르지 않는다.
공식 오탐/미탐 목표는 미정이다. 파인튜닝은 독립 train/validation/final-Test 근거가 없으면 하지 않는다.

1. 자산 감사: 기존75원본/84ROI·5확정/17pending, 영상11개/기존CSV400행,
   Drive업로드 SHA 매핑, CO3D metadata/후보/동일ROI RGB-Mask9개, 합성ZIP의 실제 존재를 조사한다.
2. 과거 영상 평가: test4/test5가 사용자 확인14/15와 동일 SHA로 연결되는지 확인하고,
   점수는 그대로 두고 오라벨8개를 재분류한다. 과거0.79는 참고 고정값으로만 재집계한다.
3. 기본 Frozen 재실행: 기존 center224 처리 함수를 보존·검증해 사용한다. 같은4개 Gallery ID와
   같은7개 Query에서 letterbox/긴 축 정렬/C4 회전평균·tight/padded를 모두 보고한다.
4. 등록 구성 통제: 같은 네이비2개 ID·같은 Query5개에서 G1/G2같은면/G2다른면과 Mean/Max를 비교한다.
   작은 실물의 G2같은면은22+19, G2다른면은22+20이며 큰 실물은19+20이다(source_index).
   Gallery1개를 front/side로 고르는6개 조합도 같은 Query5개로 모두 기술하고 최선만 선택하지 않는다.
   동일 Query·동일 네이비 Gallery에서 그레이 distractor2개 추가 효과도 분리한다.
5. Open-set watch-one-bag: calibration의 known은14/15 블랙, unknown은그레이small이다.
   transfer의 known은네이비small, unknown은네이비large이다. 그레이large는같은원본의
   calibration그레이small과 source가 겹쳐 사용하지 않는다. physical/source 교집합0을 검증한다.
   G1과G2 공통 Query를 사용하려고 양쪽의2번째 등록도 먼저 제외한다.
   calibration: black54/55를 등록 pool로 예약, 나머지black4개+graySmall1개 Query.
   transfer: navySmall22/20을 등록 pool로 예약, navySmall16/18/19/21과 navyLarge17/18/19 Query.
   calibration F1 최대·동률 최고threshold 규칙만 사용하고 transfer에서는 고정한다.
   같은 원본에 있는 두 Query는 상관된 관찰이다. calibration unknown1개/transfer unknown1개 실물은
   임계값 일반화의 충분한 검증이 아니며 모든 지표를 이 제약과 함께 보고한다.
6. 오류 요인: low-res56/밝기0.65/중앙10%가림은 padded letterbox의 사전 고정 스트레스이며
   실제 독립 촬영 조건/합성 별개 실물로 계산하지 않는다. 모든 조건의 회원·정답은 동일하다.
7. CO3D: 기존 matched RGB/Mask9개만 읽어 같은ROI의 전경/배경 민감도와 pose-proxy를 조사한다.
   mask/실물 승인은pending이다. 단일시퀀스 rank1을 성능으로 부르거나 시퀀스를 다른실물로 세지 않는다.
8. 실제 Hard Negative는5확정 ID 중 기본RGB4개에서만 채굴한다. 생성형 합성은ZIP/매핑을
   실제로 확보한 경우에만 보조 스트레스로 별도 분석한다. 없으면 미실행으로 기록한다.
9. 각 실험의 CSV/로그/예상 membership/모델 revision/입력SHA를 보존한다. 모든 비교는
   탐색적 진단이며 설정 선택에 활용하면 같은 자료를 최종 독립 Test로 재사용하지 않는다.

조건부 학습 gate: unused physical ID뿐 아니라 source/capture 조건과 충분한 다중뷰가 필요하다.
현재그레이large는1장이고calibration원본과겹친다. CO3D의확정physical0과미확정17개로
학습ID를 채우지 않는다. gate가실패하면파인튜닝0회이며결론C의원인·데이터규모계획을증명한다.
# 추론 전 계획 보완 — 2026-10-15

최초 plan.json(252 views)은 results/preflight-v1에 보존했다. 새 추론 결과를 보기 전에 별도 촬영 test6-1의 실제 Query 5장(493,035 bytes)을 복원했다. 업로드 계획의 SHA 연결로 복원한 과거 Gallery 30장과 함께 center224/letterbox224 두 조건을 추가한다. 총 322 views, 상한 400, 추론 900초, 최소 잔여 공간 2GiB다. 원본 모델 추론은 아직 시작하지 않은 시점의 변경이다.

두 영상의 동일 개체 관계는 보존된 2026-09-29 보고서에 사용자의 확인으로 기록되어 있다. 현재 17개 폴더에 관한 미확인 상태는 바꾸지 않는다. test6 positive cosine과 별도 촬영의 점수 민감도는 분석하되, 나머지 폴더와의 distinctness가 미확인인 nominal 순위를 실제 독립 physical-ID 정확도로 보고하지 않는다. 과거 test4/test5는 하나로 합쳐 nominal Gallery 그룹 9개로 계산한다. 이 5프레임은 한 영상에 속하므로 독립 표본 5개로 세지 않는다. Threshold를 이 자료로 재선정하지 않는다.

