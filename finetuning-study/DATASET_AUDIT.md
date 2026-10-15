# 데이터 자산 감사

2026-10-15. 모든 새 비교는 이미 검토한 development 자료다. ROI human accept 0, 나머지17개 폴더 identity pending이다. 실제 공항 성능·독립 final Test·파인튜닝 개선을 검증하지 않았다.

| 자산 | 실제 확보/확인 | 이번 사용과 한계 |
| --- | --- | --- |
| Drive 자체 촬영 | 원본 JPG75, ROI84, 후보22, 사용자 확정5/pending17 | SHA·디코딩75/75; AI ready12(네이비S6/L4·그레이S1/L1), 블랙 partial6 진단 |
| 05 그레이 | 네 장 모두 같은 작은/큰 한 쌍이라는 사용자 답변 | 네이비와 다른 실물; 품질 통과로 확대 해석하지 않음 |
| 14/15 | 같은 실물 사용자 확인 | 합친 하나의 ID; 음성·unknown 분리 금지 |
| 과거 회전 자료 | 영상11개, 명목10개 라벨, 기존 Query40·CSV400행 | 영상/Query는 iCloud placeholder; 새 원본영상 추론 없음. Gallery30은 기존 Drive와 SHA 일치 복구 |
| 별도 촬영 test6-1 | 실제5 JPG, 493,035 bytes, 디코딩/SHA 확인 | 과거 보고서에 두 영상 동일 실물 확인 기록. 하나의 Query 영상, 다른 폴더 distinctness pending |
| CO3D | 승인후보14seq×13=182 RGB/mask + focus추가6pair; physical 승인0 | 같은 ROI RGB/Mask9pair만 민감도 진단. raw 파일 전체 재수집 없음 |
| 합성 후보4 | 지정 ZIP 없음, 원본-합성 매핑 없음 | 실험 미실행; 실물/성공 표본으로 대체하지 않음 |
| 중고거래 | 사용 가능 이미지0/실물 관계0 | 기존 접근·권리 조사 재사용; 새 수집 없음 |

원본 SHA는 results/source-verification.csv, 과거-Drive 매핑33개는 legacy-drive-bridge.csv와 evidence/upload-plan.json이다. 원래 업로드 계획 SHA는 해당 evidence에 기록했다. 33개 모두 실제 원본 SHA와 맞았다. 기존 test4/test5의6장 연결은14/15와 같아서 과거 점수의8개 음성 라벨이 실제로 양성이다. 점수를 변경하지 않은 재분류일 뿐, 미확인 나머지 그룹까지 정답을 확정한 재평가는 아니다.

자체 촬영5개 ID 중 기본 retrieval Gallery4/Query2 ID, black partial 진단1이다. 세션 독립성이 확인된 self-shot 주평가 개체0. archived test6 관계는 별도 증거로 분리하며 새 확정ID에 합산하지 않는다. confirmed5개 중 다중뷰 train·calibration·미사용 final Test를 동시에 확보할 수 없고, 남는 grayLarge1장은 graySmall calibration과 원본 SHA도 같다.

기존 CO3D 공식 release co3dv2_231130의 metadata ZIP26,545,940 bytes를 이번 검증에서 SHA로 다시 확인했다. Phase1 기대값과 같은3e4d31bf46ff1458600a8a598855b959dbdc29dc91ccc5879996ced6973c330c이며, 기존 감사의742시퀀스/136,667프레임과 중앙 디렉터리 캐시7개를 확인했다. 새 서버 다운로드나 프레임 전체 품질 승인을 뜻하지 않는다. results/CO3D-metadata-verification.json에 분리했다.

환경은 로컬 macOS Apple M1 Max/32GiB이며 클라우드 GPU가 아니다. 추론 전 잔여 약6.58GiB/예약2GiB, 새 외부 모델·데이터 다운로드0. MPS 실제 사용. managed worktree 데이터는 로컬에만 있고 외부 백업·다른 호스트 복원은 검증하지 않았다. 원본75장과 기존 모델은 기존 asset-root를 읽기 전용으로 재사용했다. Git만으로 이미지나 임베딩은 복원되지 않는다.
