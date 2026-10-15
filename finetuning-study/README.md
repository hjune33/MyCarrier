# MyCarrier — 파인튜닝 판단 근거 연구

**결론 C: 판단 근거 부족.** 실제 동결 모델 비교와 후속 진단은 실행했다. 독립 학습·최종 평가 자료가 부족해 파인튜닝은 하지 않았다. 현재 자료를 서비스 성능이나 독립 Test로 일반화하지 않는다.

- [최종 판단과 다음 데이터 확보 절차](FINAL_DECISION.md)
- [데이터 감사](DATASET_AUDIT.md), [사전 고정 프로토콜](EVALUATION_PROTOCOL.md), [결과 후 추가 진단](FOLLOWUP_PROTOCOL.md)
- [실제 동결 모델 수치](BASELINE_RESULTS.md), [Hard Negative/Positive](HARD_NEGATIVE_ANALYSIS.md)
- [오류 분석](ERROR_ANALYSIS.md), [학습 gate](FINETUNING_ASSESSMENT.md), [테스트 구분](TEST_RESULTS.md)

322개224×224 입력/768D CLS를 기존 DINOv2 helper로 MPS에서 추론했다. 11조건의 closed-set88개·open-set22개 비교, Gallery66개 구성, 실제 음성45쌍×11조건, CO3D 동일 ROI9쌍, 과거 별도 촬영5Query×2처리를 보존했다. 입력 수나 점수 수는 독립 실물 수가 아니다. 원본·모델·기존 평가 코드는 수정하지 않았다.

![개발 자료의 조건별 비교](results/figures/closed-set-conditions.svg)

기본4-ID/7Query와2-ID/5Query는 다른 모집단이다. 서로 직접 개선율로 비교하지 않는다. 개별 Query의 정답/오답 점수·순위·시점, 실물별 결과, 혼동행렬, calibration만으로 선택한 threshold와 모든 동률 후보는 results CSV에 있다. 생성형 합성 ZIP은 없어 미실행이다.

## 현재 macOS 환경에서 재현

기존 selfshot-reid 환경을 재사용했다. Python3.12.14, torch2.8.0, Transformers4.57.1, NumPy2.3.5, Pillow12.3.0, Matplotlib3.10.7, pandas2.2.3. 새 의존성 설치는 없었다. 코드 worktree와 이미지 asset-root를 구분한다.

```sh
cd /Users/junu/.codex/worktrees/finetuning-necessity-study/MyCarrier
STUDY_PY=/Users/junu/Documents/ChatGPT/MyCarrier/selfshot-reid/.venv/bin/python
STUDY_ASSETS=/Users/junu/Documents/ChatGPT/MyCarrier

# 최초 복원 또는 기존 다섯 파일의 SHA 확인. 외부 다운로드는 하지 않는다.
"$STUDY_PY" finetuning-study/study.py restore-archival
"$STUDY_PY" finetuning-study/study.py plan --asset-root "$STUDY_ASSETS"
"$STUDY_PY" finetuning-study/study.py extract --asset-root "$STUDY_ASSETS"
"$STUDY_PY" finetuning-study/study.py analyze --asset-root "$STUDY_ASSETS"
"$STUDY_PY" finetuning-study/report.py
"$STUDY_PY" finetuning-study/verify.py --asset-root "$STUDY_ASSETS"
"$STUDY_PY" -m unittest discover -s finetuning-study/tests -v
"$STUDY_PY" -m unittest discover -s selfshot-reid/tests -v
"$STUDY_PY" -m unittest discover -s co3dv2-reid/tests -v
node --test co3dv2-reid/tests/remote_zip.test.mjs
```

plan은 이미지 선택·정답·Gallery/Query·config·protocol SHA를 고정한다. 설정이 바뀌면 같은 plan을 덮어쓰지 않고 실패한다. 원본/입력 SHA·가중치 SHA·모델 revision도 검증한다. 252입력 최초 사전 계획은 results/preflight-v1에 보존했다. 별도 촬영 자료를 발견한 보완은 첫 추론 전에 기록했다.

extract는 배치2개마다 features.npz를 저장한다. 중단 뒤 같은 plan/입력 signature로 재실행하면 남은 입력만 처리하며, 완성 캐시 재사용322/322·추가 forward0을 실제 확인했다. 강제 중단 복구를 새 모델 실험에서 별도로 실행한 것은 아니다. 시간 상한900초/입력400개/디스크 예약2GiB다. 원본 모델 결과 execution.json과 캐시 재사용 execution-cache-reuse.json을 구분한다.

## 데이터 보존·복원

Git에는 코드·설정·소형 metadata/CSV·보고서·수치 SVG만 넣는다. 현재 연구 데이터는 이 worktree의 datasets/finetuning-study 약19MiB이며 입력 PNG322개, 특징 캐시, 원본 복구5JPG, Contact Sheet4장과 그림 PNG가 포함된다. 원래 Drive75JPG와 model-cache는 STUDY_ASSETS/datasets/selfshot-reid를 읽는다. 기존 CO3D crop도 같은 asset-root다. 원본75장/그레이4장 모두를 새 이미지 표본으로 복제하지 않았다.

로컬 재사용은 검증했지만 외부 백업·클라우드 영속성·새 호스트 복원은 미검증이다. Git만으로 이미지를 복원할 수 없다. worktree를 보관 해제하거나 삭제하기 전에 datasets/finetuning-study와 원래 datasets/selfshot-reid·CO3D 자산을 별도 저장소에 보존해야 한다. 모델 revision과 SHA는 config.json, 원본5장 복구 경로/SHA는 evidence/archival-query.json, 원본75장은 selfshot-reid/reports/source-inventory.csv에 있다. iCloud placeholder가 아직 읽히지 않으면 Finder에서 다운로드한 뒤 SHA를 확인한다. 데이터가 없으면 임의 대체하지 않고 실패한다.

현재 plan의 source_path/crop_path는 실제 실행 당시 절대 경로다. 같은 Mac에서는 위 명령으로 재현한다. 다른 호스트에서는 원본·기존 derived manifest·모델을 먼저 복원하고 경로를 재연결한 별도 버전의 plan/result-dir을 사용해야 하며, 기존 frozen plan을 조용히 수정하면 안 된다. 다른 장치의 수치 완전 일치도 검증하지 않았다.

검수용 파일: datasets/finetuning-study/contact-sheets/real-negative-{1,2}.jpg 및 positive-{1,2}.jpg. 새 그림은 AI 관찰용 자료이며 사람의 ROI 승인으로 처리하지 않는다. 17개 미확인 관계는 기존 selfshot-reid/reports/identity-review.csv의 pending을 유지한다. 05 그레이 작은/큰 동일 한 쌍과14/15 동일 실물의 기존 확인도 유지한다.
