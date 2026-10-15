# MyCarrier

DINOv2 기반 공항 수하물 재식별 캡스톤 프로젝트입니다. 2026-10-14에 iCloud `Mycarrier`의 소스와 연구 기록을 가져왔습니다.

- [프로젝트 정의와 진행 기록](projects.md)
- [DINOv2 베이스라인 코드·사용 방법](dinov2-carrier-baseline/README.md)
- [자체 촬영 RGB · 확인된 실물 부분집합의 Frozen DINOv2 실험](selfshot-reid/README.md)
- [파인튜닝 판단 근거 연구: 동결 비교·오류 분석·결론 C](finetuning-study/README.md)
- [기존 회전 영상 예비 실험 보고서](dinov2-carrier-baseline/outputs/video_baseline/EXPERIMENT_REPORT.md)
- [CO3Dv2 Suitcase Phase 1 보고서](CO3Dv2_Suitcase_Report.md)
- [Phase 2-A 데이터 준비 CLI·검수·복원 방법](co3dv2-reid/README.md)
- [Phase 2-A 실제 파일럿 검증 상태](co3dv2-reid/reports/PHASE2A_PILOT.md)
- [RGB 기본 평가·동일 이미지 Mask 비교 전환 및 현재 검수 상태](co3dv2-reid/reports/rgb-transition/RGB_TRANSITION.md)
- [Phase 2-A 사용자 검수 반영·신규 18개 후보](co3dv2-reid/reports/review-round2/REVIEW_ROUND2.md)
- [2차 검수 제안 병합·보류 품질 탐색·추가 완료 조건](co3dv2-reid/reports/review-round3/REVIEW_ADOPTION.md)
- [승인 후보 14개 정밀 분석·등록/Query 제안·사용자 검수 안내](co3dv2-reid/reports/approved-inspection/APPROVED_CANDIDATES.md)
- [최종 준비: 원본 113프레임 검토·두 AI 제안 통합·남은 검수](co3dv2-reid/reports/final-preparation/FINAL_PREPARATION.md)
- [업로드 파일·원본 해시·제외 목록](IMPORT_INVENTORY.json)

베이스라인의 소스·의존성·실험 CSV와 히스토그램을 보존했습니다. 회전 영상 예비 실험은 촬영 조건이 공유된 소규모 실험이며, 실제 공항 환경의 일반화 성능을 입증하지 않습니다. Phase 2 데이터셋 구축과 새로운 모델 실행은 이번 업로드에서 수행하지 않았습니다.

## 데이터와 기록 보존

원본 영상, 등록·Query 이미지, 추출 프레임, 마스크, Evidence ZIP, 원본 메타데이터 ZIP, 전체 ZIP 중앙 디렉터리 목록, IDE 설정은 Git에 포함하지 않습니다. iCloud 원본은 변경하거나 삭제하지 않았습니다. 데이터 폴더 구조는 `.gitkeep`으로 남겼으므로 이미지는 별도로 복원해야 합니다.

`CO3Dv2_Suitcase_Evidence/`는 Evidence ZIP에서 보고서·재현 코드·라이선스·배포 링크·시퀀스 통계·샘플 선정 기록·검증 요약을 추출한 부분 사본입니다. 내부 `README.md`와 `EVIDENCE_README.md`는 원본 자료 그대로이며, 완전한 증빙 묶음에 대한 설명입니다. 특히 `audit_metadata.py`의 전체 오프라인 재현에는 제외된 메타데이터 ZIP과 중앙 디렉터리 JSON이 필요합니다. 저장소 사본만으로 해당 재현 명령이 완료되지는 않습니다. iCloud의 원본 Evidence ZIP을 별도 폴더에 압축 해제해 사용하세요.

`video_baseline_data/manifest.csv`의 개인 절대 경로 70개를 `dinov2-carrier-baseline/` 기준 상대 경로로 바꾸고, `projects.md`의 비공개 다운로드 추출 코드 한 개를 가렸습니다. 원본과 업로드 사본의 SHA-256 및 변경 이유는 `IMPORT_INVENTORY.json`에 기록했습니다. 나머지 가져온 파일의 내용은 변경하지 않았습니다.

## Git 이력과 라이선스

가져오기 전 iCloud 원본과 베이스라인 폴더에는 `.git`이 없었고, 대상 GitHub 저장소에도 커밋·브랜치가 없었습니다. 이 업로드를 최초 `main` 커밋으로 기록합니다. 기존 연구 날짜와 실험 기록은 원래 문서에 유지했습니다.

CO3D 공식 자료의 출처와 CC BY-NC 4.0 라이선스는 [증빙 설명](CO3Dv2_Suitcase_Evidence/EVIDENCE_README.md)과 [원본 LICENSE](CO3Dv2_Suitcase_Evidence/LICENSE)에 보존했습니다. ABO 문서의 출처와 라이선스는 해당 문서와 증빙 설명을 따릅니다. 이 저장소는 별도의 데이터 이용 권한을 부여하지 않습니다.

## Phase 2-A 진행 상태 — 2026-10-14

최초 업로드 이후 별도 작업 브랜치에서 데이터 준비 파이프라인을 구현했습니다. 로컬 자동 테스트 20개와 공식 서버의 12개 시퀀스 RGB 72장·mask 72장 선택 다운로드, 무결성·중단 복구·동일 manifest 재생성·로컬 복원을 확인했습니다. **사람 검수는 대기 중이며 실제 최종 Gallery/Query·split은 아직 생성하지 않았습니다.** Phase 2-A 전체 완료 또는 최종 평가 데이터셋 구축 완료를 의미하지 않습니다. 기존 Evidence·베이스라인 결과는 보존했고 DINOv2는 실행하지 않았습니다.

후속 사용자 검수에서 후보 5개 승인·5개 제외·2개 보류를 반영했습니다. 품질·마스크·실물 동일성의 미확인 항목은 pending으로 유지했습니다. 신규 18개 시퀀스의 RGB 108장·mask 108장과 보류 후보 대체 12쌍을 확보·검증했으며 새 Contact Sheet의 사용자 검수를 기다립니다. 후보 승인과 최종 선정 가능한 실물 그룹은 구분합니다.

2차 제안 CSV·근거를 병합해 전체 후보 승인 14·제외 10·보류 6을 기록했습니다. 실물 동일성은 전부 pending이며 그룹·Hard Negative는 미지정입니다. 보류 6개에서 72쌍을 추가 탐색해 비교 sheet와 개별 검수 양식을 제공했습니다. 로컬 자동 테스트 30개가 통과했으며 최종 Gallery/Query·split은 검수 조건 미충족으로 생성하지 않았습니다.

승인 후보 14개에서 기존 84쌍을 재사용하고 98쌍을 추가 확보해 총 182쌍의 무결성과 후보 구성 가능성을 분석했습니다. 42페이지의 정밀 Contact Sheet·유사 개체 비교·사람 검수 CSV를 제공했습니다. 별도 AI 제안은 제외 권고 69장·재검수 113장이며 운영 판정에 자동 반영하지 않았습니다. 로컬 Python 25개·Node 9개 테스트가 통과했습니다. **최종 승인 실물 그룹은 0개이고 Phase 2-A는 사람 검수 대기 상태입니다.**
