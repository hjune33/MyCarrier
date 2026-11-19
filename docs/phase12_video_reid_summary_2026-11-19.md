# Phase 12 — 영상 기반 Re-ID 예비 실험 요약

2026-11-19, 로컬 Mac Studio M1 Max 32GiB MPS에서 지정한 영상4개에 탐지→추적→관찰물체2개의2장등록→이후 프레임의 고정Last2검색을 실제 실행했다. API/UI와 기존 학습 코드는 변경하지 않았다.

**기능 흐름은 동작했지만 오탐 개선은 확인되지 않았다.** 동일 영상의 짧은 통과 구간을 사용한 예비 기능 실험이며 독립 실물/공항 정확도가 아니다.

| 항목 | 실제 결과 |
| --- | --- |
| 원본 순차 디코딩 / 5fps 처리 | 10,461 / 1,746프레임 |
| 탐지 / 기하 Track 구간 | 746 / 125; 실물 수 아님 |
| Last2 호출 / 적격 Query / 2장 결합 창 | 481 / 477 / 298 |
| 점수 전 공통 비교 | Known3창(2대상), Unknown17창(9시각key) |
| single, mean2 공통 비교 | 두 고정 운영점 모두 Top1=3/3, mAP=1, F1=1, FPIR0/17, FNIR0/3 |
| 공통 비교 판정 개선 | 구제0, 손실0 |
| 별도 사후 수락 검토 | single19, multi14, 합집합28건의 다른 시각 물체 수락 |
| 위 single19 중 multi 창 없음 | 14건 N/A; 19→14를 개선으로 비교할 수 없음 |
| 두 방식 모두 수락 / 새 multi 수락 | 5 / 9; 새9중1개는 다른 물체 혼합 |
| 자동 테스트 | 최종197 passed, 실패/skip0 |

실제 영상과 연속 crop의 본체·구조·tag를 assistant가 시각 검토했으며 Track ID를 정답으로 사용하지 않았다. 현장 사람이 확인한 외부 실물 정답과는 다르다. 사전20창 중Known3은구성사진모두검토했고Unknown8창은endpoint만검토됐다. 사후28은 점수로 선택한 반복 프레임 사건으로 새 정확도 분모나 실물28개가 아니다. 모든 탐지/추적 구간의 완전 정답이 없어 전체 recall/IDF1을 주장하지 않는다.

원래3초 Query 간격은 짧은 물체 통과에서 충분한 뷰를 확보하지 못해 Last2점수 전에1초로 고정했다. 최소30개 원본frame과raw/pixel/pHash/dHash 근접중복 차단을 확인했지만 독립 촬영/재등장 실험은 아니다. v1정책도 보존했다. 등록 한 쌍은 영상후반에 등장한 대상의 첫 관찰부분이며 다른 두영상은 오프라인 Gallery에대한보조미등록검색이다. 파일사이 절대 촬영순서/출처독립성을 주장하지 않는다.

고정 모델은 Last2(seed42,epoch3), 체크포인트 SHA `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`다. 개발용 Score-only threshold `0.7254211227258719`/`0.7070059653125683`과v2Lock을 유지했다. cosine을 확률로 표시하지 않는다. YOLO11n COCO suitcase28, 입력960/conf0.25/5fps, IoU+Hungarian추적을 사용했다. 새 학습·보호Test추론·유료GPU·실제알림0이다.

탐지 median/p95는20.30/38.59ms, Last2 forward는21.04/24.97ms, 기존embedder호출은43.25/48.68ms였다. 탐지전체wall59.15초,crop28.36초,Last2단계34.00초다. Last2관측peakRSS0.986GiB/MPSdriver0.362GiB/swap증가0이며 기존swap은 존재했다. 별도단계의실행측정이고30fps실시간다물체서비스지연이아니다.

[집계JSON](../experiments/phase12-video-2026-11-19/aggregate-public-results.json), [공통지표CSV](../experiments/phase12-video-2026-11-19/paired-metrics.csv), [최종테스트](../experiments/phase12-video-2026-11-19/final-tests.xml), [초기정책](../experiments/phase12-video-2026-11-19/pre-inference-policy.json), [추론전수정정책](../experiments/phase12-video-2026-11-19/pre-inference-policy-v2.json)을 보존한다. 저장481×128벡터만으로1550판정을재검산했고cosine최대오차2.22e-16/모델상태전후동일이다. 원시track_failures3행의excluded_from_paired_metrics필드는실제cohort소속과다른의미여서봉인된cohort와row평가필드로검산했다.

추가소스는 `video_reid/`와 `scripts/download_phase12_sources.py`다. 기존 Phase11 FixedLast2Embedder를 재사용한다. `video_reid/requirements.txt`의 분리환경과 `python -m pytest video_reid/tests -q`를 사용한다. 기존환경과대형모델복원을추정하지않는다. YOLO 의존성은 Ultralytics AGPL-3.0이며후속배포시해당조건을확인한다.

원본영상·crop·임베딩·표시영상4개·전체JSON·상세시각검토보고서는로컬 `carrier-runs/phase12-video-2026-11-19`와 `experiments/phase12-video-2026-11-19`에보존했다. 상세로컬보고서는 `docs/phase12_video_reid_2026-11-19.md`다. 비공개영상파생프레임/크롭별상세검토전송은자동승인검토에서거절되어, 이GitHub브랜치에는일반코드와집계결과만참조한다. 초기전송시생긴일부비참조Git객체와최종브랜치내용은publication검증기록에서구분한다. 새영상외부백업완료를주장하지않는다.

기존792파일SHA+문서2개원문prefix,보호10개SHA,앱HEAD/clean을검증했다. 기존별도모델패키지미커밋작업도보존했다. 다음은ROI잘림/다중물체/Track전환을다룬새사전프로토콜과다른촬영세션·사람실물정답·다양한미등록영상평가다. 현재결과에맞춘튜닝이나API/UI확장은진행하지않았다.
