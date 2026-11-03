# Phase 1 구현·실제 데이터 Audit 결과

실행일: 2026-11-02 (Asia/Seoul)  
상태: **Audit 시스템 구현 및 실제 전체 파일 검사 완료. 실물 라벨·출처의 사람 검수는 미완료이며 다음 분할 단계 진입 불가.**

## 실제 입력과 검사 결과

Google Drive 직접 목록을 다시 조회해 174개 ID/175개 세션/850개 파일이 기존 조사 snapshot과 일치함을 확인했다. 원본을 변경하지 않고 저장소 밖 `/workspace/datasets/carrier-source`에 로컬 사본을 확보했다. 850개 모두 Drive 목록의 예상 크기와 일치하며 로컬 파일 모드는 0444다. C21의 동명 파일 두 장은 file ID를 덧붙여 별개로 보존하고 원래 이름을 manifest에 기록했다.

| 항목 | 실제 결과 |
| --- | ---: |
| ID / 세션 | 174 / 175 |
| 파일 / 전체 디코딩 성공 | 850 / 850 |
| 검사한 전체 프레임 | 872 |
| 확장자 JPG / PNG / WebP / HEIC | 75 / 89 / 654 / 32 |
| 손상·decoder 차단·미복원 파일 | 0 / 0 / 0 |
| 승인 / 제외 / 검토 필요 | 0 / 2 / 848 |
| 검토가 남은 ID | 전체 174개 |
| byte SHA / RGB pixel SHA 고유 값 | 각각 850개 |
| 바이트 완전 중복 / 픽셀 완전 중복 쌍 | 0 / 0 |
| pHash 거리 ≤6 후보 | 12쌍, 이미지 23개 |
| 다른 ID 사이 후보 | C98–C103 1쌍, 거리 4 |
| Contact Sheet / 셀 / 렌더 실패 | 174 / 850 / 0 |
| 원본 내용·폴더 상태 보존 | 검사 전후 일치 |
| 무결성 검사 / CLI 종료 코드 | 통과 / 0 |
| next_stage_ready | **false** |

정상 디코딩은 학습에 승인된 이미지라는 의미가 아니다. 같은 제품·판매 게시물 라벨과 검증된 동일 실물 ID는 별도 필드로 구분한다. 현재 검증된 실물 ID 승인 수는 0이다.

## 제외 이미지

다음 두 장만 이전 육안 관찰과 이번 SHA-256의 일치를 확인해 제외했다. 원본 파일은 그대로 보존했다.

- C05/session01/`캐리어05_네이비_2사이즈_정면_01.jpg`
- C06/session01/`캐리어05_그레이_2사이즈_정면_01.jpg`

두 사진에는 크기가 다른 두 대의 캐리어가 한 프레임에 함께 있다. 나머지 사진 전체의 육안 검수를 완료했다는 뜻이 아니며, 중복 후보나 알려진 폴더명이라는 이유로 추가 자동 제외하지 않았다.

## 우선 검토 항목

| 대상 | 남은 판단 |
| --- | --- |
| C05 / C06 | 크기별 다른 실물과 다중 대상 사진의 분리, 원본 ID의 의미 확인 |
| C15 | session01의 캐리어14/test4와 session02의 캐리어15/test5가 같은 물리적 실물인지 확인 |
| C21 | 동명 HEIC 두 개가 별도로 보존됨. 서로 다른 사진의 실물 동일성 확인 |
| C06~C12 중 7 ID | JPG 확장자 중 22개가 2프레임 MPO로 감지됨. 두 프레임 모두 정상이나 주프레임 사용 정책 확인 필요 |
| C98 / C103 | pHash 후보이나 두 사진의 패턴·손잡이에 외관 차이가 보임. 배경/구도 유사도만으로 실물 병합 금지 |
| C28, C31, C37, C74, C80, C82, C83, C94, C146, C155 | 10개 ID 내부의 나머지 11쌍 후보 검토 |
| 전체 174 ID | 실제 촬영/판매 게시물/제품 모델/검증 실물의 구분, 실사 출처·AI 생성 여부와 실물 근거 입력 |

MPO 22개는 C06 4개, C07 3개, C08 2개, C09 1개, C10 3개, C11 5개, C12 4개다. C06 표본의 두 번째 프레임은 해상도가 작은 L 모드 보조 이미지다. 손상이나 별도 실물 사진 두 장으로 간주하지 않는다. 현재 승인 규칙은 다중 프레임을 막고 있으며, 정책 확정 없이 조용히 첫 프레임을 학습에 편입하지 않는다. Contact Sheet는 각 파일의 첫 프레임을 보여주고 다중 프레임 사유는 CSV에 보존한다.

pHash 후보는 자동 병합/자동 제외하지 않았다. 바이트·픽셀 완전 중복이 없다는 결과도 재압축·다른 뷰·같은 실물의 재게시가 전혀 없다는 보장은 아니다.

## 구현 범위

- `audit_dataset.py`: 원본 경로/환경변수, 기준 수량 174/850, source manifest와 SHA 기반 검수 입력을 받는 CLI.
- `audit_core.py`: ID/sessionXX 탐색, verify 후 모든 프레임 load, EXIF/RGB/alpha 정책, SHA-256/pixel hash/표준 ImageHash pHash, 중복 후보와 검수 CSV·보고서·진입 게이트.
- `audit_contacts.py`: 전체 ID별 Contact Sheet, 파일·세션·판정 표시, 실패 placeholder, 셀↔원본 매핑과 정적 HTML.
- 승인에는 `verified_physical`, 실물 ID, `verified_real` 출처, 검수자/날짜/근거가 필요하다. `provisional_listing`/같은 product model만으로 승인할 수 없다.
- 경로 부재·수량/구조 불일치·손상·decoder 차단·심볼릭 링크·누락 Contact Sheet·변경된 원본·오래된 판정 SHA는 실패로 처리한다.
- 새 Audit 의존성과 테스트를 Baseline에서 분리했다. 기존 `main.py`, 영상 준비/추출 코드, 기존 `requirements.txt`는 HEAD와 바이트가 같음을 확인했다.
- 이미지/HEIC/WebP, 캐시·대형 가중치·검수 산출물용 Git 제외 규칙을 보완했다. 원본·시각화·전체 개인 경로 manifest는 저장소 밖에 있다.

## 실행한 검증과 미검증

**자동 테스트: 41 passed, 0 skipped.** HEIC fixture의 실제 인코딩/디코딩도 실행했다. inherited AnyIO pytest 플러그인 deprecation 경고 1개가 있었고 테스트 실패는 없었다.

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
/workspace/scratch/carrier-audit-venv/bin/python -m pytest tests/test_audit_contacts.py tests/test_audit_core.py -q
```

형식/EXIF/RGBA, 해시·재압축 후보, 승인/제품·실물 분리, 결측·손상·decoder 차단·빈/단일 사진, 구조/심볼릭 링크, source mutation, 오래된/잘못된 CSV, Contact Sheet 누락/오류/전체 셀·Unicode/페이지·재현성, 정상·실패 readiness를 검증했다. 실제 Audit 산출물도 850개 inventory와 850개 셀의 일대일 대응, 174개 PNG, 렌더 오류 0개, 판정 수 합계를 별도로 대조했다. C05/C15/C21 시트는 각각 8/6/6개 셀의 실제 표시를 확인했다.

실행 환경: Linux x86_64, Python 3.12.14, Pillow 12.3.0, NumPy 2.3.5, pillow-heif 1.8.1, ImageHash 4.3.2, pytest 9.2.0.

미실행: macOS Apple Silicon에서 설치/실행, 전체 사진의 사람에 의한 실물/출처 승인, 데이터 분할, DINOv2 모델 추론, Head 학습, 최종 Test. Linux 검사 통과를 Mac 검증이나 모델 성능 검증으로 기록하지 않는다.

## 실제 명령과 산출물

```bash
cd /workspace/MyCarrier/dinov2-carrier-baseline
/workspace/scratch/carrier-audit-venv/bin/python audit_dataset.py \
  --data-root /workspace/datasets/carrier-source \
  --source-manifest /workspace/datasets/carrier-source-manifest.json \
  --decisions /workspace/datasets/prior_visual_decisions.csv \
  --output-dir /workspace/carrier-runs/phase1-audit-2026-11-02
```

- [검수용 Contact Sheet 전체 목록](/workspace/carrier-runs/phase1-audit-2026-11-02/index.html)
- [Contact Sheet·CSV·실행 기록 ZIP (약 72.4 MiB)](/workspace/carrier-runs/phase1-audit-2026-11-02.zip)
- [자동 생성 보고서](/workspace/carrier-runs/phase1-audit-2026-11-02/report.md)
- [전체 inventory](/workspace/carrier-runs/phase1-audit-2026-11-02/inventory.csv)
- [검수 필요 CSV](/workspace/carrier-runs/phase1-audit-2026-11-02/review_required.csv)
- [제외 CSV](/workspace/carrier-runs/phase1-audit-2026-11-02/excluded.csv)
- [수동 검수 양식](/workspace/carrier-runs/phase1-audit-2026-11-02/review_decisions_template.csv)
- [중복 후보](/workspace/carrier-runs/phase1-audit-2026-11-02/duplicate_candidates.csv)
- [실행 명령·구현 SHA·테스트 기록](/workspace/carrier-runs/phase1-audit-2026-11-02/execution_record.json)
- [설치·일반 실행·CSV 판정 방법](phase1_dataset_audit_usage.md)

원본 경로는 이 클라우드 환경의 실제 경로다. 다른 기기에서는 별도로 원본을 복원하고 실제 경로를 설정해야 한다. 대용량 결과와 원본은 클라우드 작업 공간 밖의 장기 저장소에 별도 보관이 필요하다.

Source manifest SHA-256: `32ff7097fb7f22c17d4c3558d9b5a5751f766b05ecf0c13d8ce5ab9b6d13e89e`  
적용한 판정 CSV SHA-256: `a49faeeb89d6b01c1bd018c2a6bd274204b39c1d56d7a8cd9a2accad0c01cd88`

## 다음 단계 진입 여부

**분할/학습으로 진입하지 않는다.** 기계적 무결성 검사는 완료했지만 승인된 실물이 없다. 사람이 Contact Sheet와 출처를 확인해 판매 게시물/제품 모델/물리적 실물을 구분하고, C05/C06/C15·MPO 22개·중복 후보의 판정을 기록해야 한다. 그 후 새 출력 폴더로 검수 CSV를 적용해 재검사하고, 다음 Phase에서 그룹 누출·실물당 최소 사진 수와 분할 가능성을 검증한다.
