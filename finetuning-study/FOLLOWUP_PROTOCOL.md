# 첫 결과 이후의 추가 진단 — 2026-10-15

첫 322-input 추론과 88 closed-set/22 open-set 비교 후 결정한 분석이다. 원래 EVALUATION_PROTOCOL과 plan.json은 바꾸지 않는다. 모든 비교는 development이며 새 final Test는 없다.

관찰: 작은 calibration에서 F1 동률인 threshold 후보가 여러 개이며, transfer에서 오류가 발생했다. 따라서 calibration F1 최대인 후보를 **전부** 고정해 transfer 결과 범위를 보고한다. transfer 점수로 후보를 고르거나 threshold를 다시 맞추지 않는다. 이는 공식 기준이나 권장 임계값 선정을 위한 분석이 아니다.

같은 Query에 대한 G1→G2same/G2diverse, mean/max, center→letterbox/tight/C4 변화의 개선·악화·유지 수를 모두 계산한다. 그레이 distractor를 추가한 matched4와 G1도 비교한다. 이 결과에 맞춰 Gallery나 Query를 재선정하지 않는다.

전체 오류의 physical-ID별 confusion과 조건별 결과를 저장한다. 실제 Hard Negative Top10 및 동일 ID Hard Positive Top10의 새 Contact Sheet는 기존 검수용 RGB Crop만 읽어 Git 제외 디렉터리에 생성한다. 미확인 폴더와 합성 ZIP은 추가 Ground Truth로 사용하지 않는다.
