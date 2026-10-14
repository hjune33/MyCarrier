# Phase 2-A 실제 구현·파일럿 검증 기록

기록일: 2026-10-14. 상태: **파이프라인 구현·자동 테스트·선택 다운로드 파일럿 검증 완료, 사람 검수 대기**. Phase 2-A 전체 완료 및 Phase 2 데이터셋 구축 완료로 보고하지 않습니다.

## 실제 실행 환경

- 실행 위치: 로컬 macOS arm64. Codex 클라우드에서 실행하지 않았습니다.
- Python 3.12.14, Node v22.22.3, Pillow 12.3.0, NumPy 2.3.5.
- preflight 가용 공간: 10,515,132,416 bytes, 약 9.8GiB.
- 기본 sandbox DNS 접근 제한이 있어 승인된 네트워크 실행으로 공식 서버를 확인했습니다.
- GitHub main 기준: `bd3a8756ee5cbdceb27c7e308cd1a0cf34c6f3b6`. 작업 브랜치: `phase2/co3dv2-reid-dataset`.
- 기존 Phase 1 Evidence·베이스라인 62개 파일의 SHA-256이 모두 유지됐습니다.

## 구현 결과

공식 metadata 복원, Range/ZIP64 목록과 멤버 추출, CRC32·SHA-256·디코딩, 제한된 재시도, 중단·재사용·손상 복구, 결정적 후보·시점 선정, mask 기반 crop·Contact Sheet, 사람 검수 CSV import, 품질·유사 중복 제안, Gallery/Query·개체 split·미등록 구성, 누출 검증, 보존 export·증빙 snapshot, CI를 구현했습니다.

현재 다운로드는 한 worker로 직렬 실행합니다. 공식 링크·release와 설정은 고정하며 원본 변경 시 중단합니다. 전체 이미지 ZIP은 다운로드하지 않습니다. 메타데이터 ZIP만 소용량 전체 복원해 원래 SHA-256과 대조했습니다.

## 실제 데이터 검증

| 항목 | 실제 결과 |
|---|---|
| 메타데이터 ZIP | 26,545,940 bytes, Phase 1 SHA-256과 일치 |
| metadata 수량 | 136,667 프레임, 742 시퀀스, 비공개 제외 136,515 기록 |
| 원본 경로 대응 | RGB 경로 차이 0개, mask 136,667개 경로 존재 |
| 설정 기준 후보 | 해상도·프레임·파일 경로 조건을 만족한 680개 시퀀스 |
| 파일럿 | 12개 시퀀스 × 대표 6쌍 |
| 실제 확보 파일 | RGB 72장, mask 72장 |
| 원본 파일 논리 크기 | RGB 6,482,367 bytes, mask 3,716,059 bytes |
| 무결성·디코딩 | 72쌍 전부 CRC32·SHA-256·전체 디코딩·크기 대응 통과 |
| Contact Sheet | 시퀀스별 12개 + overview 1개, 전경 crop 72개 |
| 카메라 상대 방향 | 시퀀스별 최대 쌍 각도 약 52.1°~122.6°. 실제 정면·측면 다양성은 사람 검수 대기 |
| 검수 CSV 반영 | pending 12개, accept 0개, reject 0개 |
| 실제 최종 Gallery/Query·split | 사람 검수 전이므로 미생성 |
| 전송량 | metadata·목록·RGB/mask 합계 109,568,612 bytes, 약 104.5MiB |

preview manifest의 실물 동일성은 전부 `false`, split은 `null`입니다. 해당 값은 동일 실물이 아니라는 판단이 아니라 **사람의 동일성 확인이 아직 없다는 뜻**입니다.

## 실제 중단·복원·재현 시험

1. `preview --stop-after 8`: 검증된 8개 파일의 checkpoint 뒤 의도한 exit 1 발생.
2. `preview`: 8개 재사용, 나머지 136개만 다운로드. CRC·SHA·디코딩 완료.
3. `preview` 재실행: 144개 재사용, 이미지 전송 0 bytes, archive HEAD 4회.
4. 첫 manifest와 재실행 manifest의 바이트가 일치. SHA-256: `3b2e398d183d0861bdc9bfbdffee0d851ceb97994dd7ab18a1fe103f7660de0e`.
5. 검수 CSV import 후 `select`: `human review pending; final split blocked`로 종료. 의도한 보호 동작.
6. 새 로컬 폴더로 export: 401개 파일, 207,874,403 bytes 복사·SHA-256 대조 통과.
7. 별도 프로세스에서 복원 폴더의 RGB/mask 72쌍 재검증 통과.

복사·복원은 같은 Mac의 같은 디스크에서 확인했습니다. 외부 백업·클라우드 mount 지속성·세션 종료 후 다음 실행에서의 보존은 확인하지 않았습니다. Git의 manifest·설정으로 서버 재확보를 재현할 수 있지만, 서버가 영구 보존된다는 보장은 없습니다.

## 자동 테스트

- `node --test co3dv2-reid/tests/remote_zip.test.mjs`: **9/9 통과**.
- `python -m unittest discover -s co3dv2-reid/tests -v`: **11/11 통과**.
- 로컬 HTTP 서버로 Stored/Deflate·ZIP64·data descriptor·CRC·HTTP 오류·timeout·재시도·예산·복구를 검증했습니다.
- Python 합성 fixture에서 검수 입력·Gallery/Query 150쌍·개체 split·미등록·누출 차단·동일 manifest 재생성을 검증했습니다.
- 합성 fixture의 승인 상태를 실제 12개 후보의 승인으로 사용하지 않았습니다.
- GitHub Actions 결과는 PR의 Checks를 확인합니다. 로컬 통과만으로 Linux CI 통과를 주장하지 않습니다.

## 남은 작업과 Phase 2-B 준비 상태

- 실제 여행용 여부·흐림·가림·mask 정확도·시점·실물 중복·Hard Negative는 사용자가 검수해야 합니다.
- Contact Sheet는 후보별 6쌍입니다. 검수 합격 후 추가 선정된 등록·Query 프레임도 다시 검수해야 합니다.
- 최소 10개 검수 실물 그룹이 확보되지 않으면 후보를 보충합니다. 후보 수를 실제 개체 수로 보고하지 않습니다.
- 실제 Gallery/Query·개체 분할·누출 시험은 검수 후 수행해야 합니다. 현재 기능 검증은 합성 데이터 결과입니다.
- 데이터는 `datasets/co3dv2-pilot/`, 복원 시험 사본은 `datasets/co3dv2-pilot-restored/`에 있으며 둘 다 Git에서 제외됩니다.
- Phase 2-B 진입 전 검수·최종 파일럿 구성·지속 보존을 마쳐야 합니다. 50개 목표는 초기 규모이며 Validation·Test의 미등록·Hard Negative 부족과 동일 촬영 세션 공유를 재평가해야 합니다.
- DINOv2 추론·파인튜닝·모델 다운로드는 실행하지 않았습니다.

소용량 실제 증빙은 [pilot/](pilot/)에 보존합니다. 원본 이미지·mask·Contact Sheet·metadata ZIP·전체 ZIP 목록은 GitHub에 올리지 않습니다.
