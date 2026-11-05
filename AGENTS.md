# MyCarrier Codex 작업 지침

- 작업 시작 전 저장소 루트 `projects.md`, `docs/head_only_finetuning_plan.md`, `docs/phase4_head_only_handoff_2026-11-05.md`를 읽는다.
- 완료한 구현·자동 테스트·모델 학습·독립 Test 평가를 구분해서 보고한다. 실행하지 않은 항목을 완료로 적지 않는다.
- 고정된 Proxy ID/manifest/Train·Validation·Test 분할, Holdout C09/C10+별도 3개, 모델·전처리의 변경은 검증 없이 하지 않는다.
- Test는 모델/Threshold 선택에 사용하지 않는다. Baseline과 Head는 동일 전처리·Gallery/Query·평가 프로토콜로 비교한다.
- 원본·데이터셋·모델 가중치·임베딩 캐시·체크포인트는 Git에 추가하지 않는다. 영구 저장소에 저장하고 SHA를 확인한다.
- Codex Cloud 작업 공간 간 파일 공유를 가정하지 않는다. 새 작업에서는 Git 최신 코드와 외부 데이터의 실제 복원을 검증한다.
- 중요한 단계가 끝나면 이전 내용을 지우지 말고 날짜와 근거를 붙여 `projects.md`를 갱신한다. Push·외부 백업은 실제 검증 후에만 완료로 기록한다.
- GPU/RunPod 등 비용이 드는 자원을 임의로 생성하지 않는다.
