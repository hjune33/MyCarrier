# 비공개 GitHub Release로 복원 — 2026-11-03

연결 계정 `wnsdn822`, 저장소 `wnsdn822/MyCarrier`의 비공개 상태와 admin 권한을 확인했다. 코드 브랜치 `codex/phase2-phase3-restore-20261103`의 커밋 `01e0594c29b75c9858b8d8d6df2065d0ae4a5aff`는 실제 push를 완료했다.

**이 문서 작성 시점에 Release는 아직 생성되지 않았다.** 예정 태그는 `carrier-restore-2026-11-03`이다. 현재 환경에서 `api.github.com`, `uploads.github.com`이 proxy CONNECT 403으로 차단되어 생성·업로드가 대기 중이다. 최종 완료 보고에서 실제 생성·업로드·검증 여부를 확인한 뒤 아래 명령을 사용한다.

## 새 Codex Cloud에서 다운로드

기존 GitHub 인증을 유지하고 `gh auth status`로 `wnsdn822/MyCarrier`에 접근 가능한 계정인지 확인한다. 비공개 저장소를 읽을 수 있는 인증이 필요하다. 인증 정보가 없으면 사용자 계정으로 GitHub CLI 인증을 설정해야 한다. 토큰을 채팅이나 명령 출력에 표시하지 않는다.

환경 네트워크 정책에서 다음 도메인 접근이 필요하다. 허용 목록 저장 후 실제 실행 환경에도 적용됐는지 확인한다.

- `github.com`: Git 접근
- `api.github.com`: Release 조회·다운로드 API
- `uploads.github.com`: Release 파일 업로드
- `release-assets.githubusercontent.com`: 실제 Release 파일 전송

Release 게시 완료 후 비어 있는 다운로드 디렉터리에서 실행한다.

```bash
gh auth status
gh release download carrier-restore-2026-11-03 \
  --repo wnsdn822/MyCarrier \
  --dir /workspace/carrier-transfer
cd /workspace/carrier-transfer
sha256sum -c RELEASE_SHA256SUMS
```

macOS에서는 체크섬 명령을 `shasum -a 256 -c RELEASE_SHA256SUMS`로 바꾼다. 새 `RELEASE_SHA256SUMS`는 Release에 업로드된 루트 파일 이름을 기준으로 검증한다. 기존 `SHA256SUMS`는 `data-parts/parts-index.json`도 참조하므로 평탄한 Release 다운로드 폴더에 그대로 적용하지 않는다.

## 원본과 코드 복원

Python 3.10 이상과 POSIX 파일 권한을 지원하는 파일시스템을 사용한다. ZIP·복원본을 위한 수 GB의 여유 공간이 필요하다. 원본과 기존 결과를 덮어쓰지 않도록 별도의 빈 루트로 추출한다.

```bash
python3 restore_package.py extract \
  --archive carrier-code-2026-11-03.zip \
  --destination /workspace/restored \
  --sha256 0b390f353d615ee353e146e2f5a082932232cbe827bc16557890bcf3ad7bd6b8
python3 restore_package.py extract \
  --archive carrier-data-2026-11-03.zip \
  --destination /workspace/restored \
  --sha256 6b8daa6fa107e303745c0095ebf23541dcfa9b11783e8856ead73f8e43aa52a7
python3 restore_package.py verify-tree \
  --archive carrier-code-2026-11-03.zip --destination /workspace/restored
python3 restore_package.py verify-tree \
  --archive carrier-data-2026-11-03.zip --destination /workspace/restored
```

복원 루트에는 `MyCarrier/`, `datasets/`, `carrier-runs/`가 생긴다. 후속 CLI의 `--data-root`, `--phase2-dir`를 이 루트에 맞춰 지정한다. 기존 manifest/protocol/contract의 역사적 절대 경로와 SHA를 수정하거나 데이터를 재분할하지 않는다.

## 보존한 상태와 한계

- 원본 174 ID·850장, source manifest, Phase 1 Audit 전체, Phase 2 r08 검수 입력·manifest·protocol·training contract, 실제 Phase 3 코드·테스트·실패 기록을 보존한다.
- Proxy 고정 분할은 Train 73 / Validation 24 / Test 24 ID이며 사용 사진은 378 / 119 / 128장이다. Holdout 5개(C09/C10, 사진 대기 aux03~05)는 Proxy 분할에서 제외한다.
- `proxy_ready=true`이며 실물 Re-ID 및 독립 보조 평가 준비와 구분한다. 저신뢰 Proxy 성능을 실제 공항 재식별 성능으로 해석하지 않는다.
- 공식 DINOv2 가중치·실제 CLS cache·Validation 지표·threshold는 아직 없어 패키지에 포함하지 않았다. 이번 전송 작업에서 모델 추론·Head 학습·Test 평가·RunPod를 실행하지 않는다.
- 기존 패키지의 `RESTORE_GUIDE.md`, `RESTORE_VERIFICATION.json`과 코드 문서에 있는 원격 push 미완료·로컬 다운로드 경로는 패키지 생성 당시 기록이다. GitHub 전송 상태와 다운로드 방법은 이 안내 및 최종 업로드 검증 보고를 우선한다.

비공개 Release가 실제 생성되고 업로드된 파일 크기·SHA-256까지 확인된 경우에만 GitHub 전송 완료로 처리한다. 현재 로컬 원본과 기존 패키지는 그대로 보존한다.
