# Last2 추가 파인튜닝 결과 — 2026-12-01

**추가 학습 epoch 4를 개발 후보로 보존했다.** 같은 신규 Proxy에서 기준 모델 대비 FNIR이 46.34%에서 26.83%로 낮아졌고, 관측 FPIR은 두 모델 모두 5% 이하였다. 독립 실물 Test는 대기 중이며 기존 배포 모델을 유지한다.

| 모델 · 평가 | Top-1 | mAP | FPIR | FNIR | Score-only 임계값 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기존 Last2 · Validation | 87.23% | 0.906669 | 5.00% | 37.23% | 0.7254211227258719 |
| 추가 학습 4 · Validation | 92.55% | 0.940757 | 5.00% | 27.66% | 0.7319944576447217 |
| 기존 Last2 · 신규 Proxy | 90.24% | 0.947154 | 2.78% | 46.34% | 0.7254211227258719 |
| 추가 학습 4 · 신규 Proxy | 100.00% | 1.000000 | 0.00% | 26.83% | 0.7319944576447217 |

Validation의 동일 Gallery 64 ID와 Known 94 / Unknown 60에서 정답 수락이 59→68건으로 늘었고 Unknown 오수락은 3→3건이었다. 신규 Proxy의 동일 Gallery 16 ID와 Known 41 / Unknown 36에서 정답 수락은 22→30건, Unknown 오수락은 1→0건이었다. 짝지어 비교하면 정답 수락을 회복한 사례는 9건, 잃은 사례는 1건이다. 신규 후보는 Known 41장 모두에서 정답이 1위였고 그중 11장은 임계값에서 거절했다.

## 분할과 입력

- 학습 전에 분할 SHA-256 `d3d7c8d40c641ff0d72a658a0508d67aac3ba31d4e40c41ab22ee77dab1faf18`로 봉인했다. Train은 300 ID·1,472장(기존 v2 1,250장, 신규 47 ID·222장), 기존 v2 Validation은 81 ID·282장이다. 신규 Proxy는 24 ID·109장으로, 등록용 32장과 Known Query 41장, Unknown Query 36장이다. Gallery 사진은 ID별 raw SHA 순서의 두 장을 사용했다.
- 기존 검수에서 표시한 신규 33개 폴더 및 변형 중복·반복 의심의 관련 ID를 제외했다. 기존 v2 Train에서 실제로 빠진 것은 C94의 4장이다. 보호 목록은 기존 평가와 사전 배정을 포함하는 194 ID 폴더와 연결 해시를 사용했다. 원본/대표 RGB/뷰/소속 연결 성분의 알려진 중복을 검사했다. 실물 예약의 미매핑 3개와 상품 사진의 외부 촬영 출처는 여전히 확인되지 않았다.
- EXIF/RGB·resize 256·center crop 224·ImageNet 정규화를 유지했다. 배경이 큰 C295 Train 1장만 이전의 본체 박스를 육안 검토해 적용했다. Validation과 Proxy는 전체 입력을 동일하게 처리했다. 자동 ROI를 일괄 실행하지 않았다.
- Proxy 라벨은 사진의 육안 검수 및 원본 폴더 그룹에 기반한다. 독립 실물·촬영 세션을 뜻하지 않는다. 미등록 36장에는 8개 폴더가 포함되므로 0/36을 운영 FPIR 보장으로 해석할 수 없다.

## 학습과 선택

Last2 seed42 epoch3의 40개 학습 tensor를 복원했고, AdamW는 새로 시작했다. Mac Studio MPS에서 마지막 두 블록·최종 LayerNorm·128차원 Head를 SupCon, LR 1e-5, temperature 0.07, P4×K2로 5 epoch 학습했다. 기존 마스킹으로 불확실 쌍을 제외했다. 추가 cross-ID hard label은 사용하지 않았다. 각 epoch의 Train 1,472장 coverage와 대상 그룹 gradient를 확인했다. optimizer 갱신 1,010회, 총 234.8초, 학습 중 관측 MPS driver 최대 1.45 GiB, swap 증가 0이다. 샘플의 archive 경로에 대한 최초 읽기 오류는 optimizer 갱신 전에 해결했고, 고친 로더에서 분할 구성원이 동일함을 확인했다.

각 epoch의 운영점은 Validation에서 Unknown 오수락을 최대 3/60으로 제한하고 FNIR을 최소화했다. 기준 모델의 기존 Validation 임베딩을 검증해 재사용했다. 체크포인트는 Validation FNIR을 우선하고 동률이면 mAP, Top-1, 이른 epoch 순서로 선택했다. epoch 3의 mAP가 가장 높았지만 같은 FPIR에서 FNIR은 epoch 4보다 높았다. 두 체크포인트와 각 임계값을 봉인한 뒤 두 모델로 새 Proxy를 한 번 비교했다.

| 추가 epoch | Top-1 | mAP | FPIR | FNIR | Validation 임계값 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 88.30% | 0.915785 | 5.00% | 30.85% | 0.7647138690876295 |
| 2 | 90.43% | 0.925441 | 5.00% | 40.43% | 0.7584065697200203 |
| 3 | 92.55% | 0.943429 | 5.00% | 40.43% | 0.7665234042733003 |
| 4 | 92.55% | 0.940757 | 5.00% | 27.66% | 0.7319944576447217 |
| 5 | 88.30% | 0.927938 | 3.33% | 35.11% | 0.7393384772514549 |

## 공항 회귀, 검증 및 전달

기존 공항 영상 4개의 고정 20개 검수 창에서 Known 3건 정답 수락, Unknown 17건 거절이 기존과 후보에서 같았다. single과 mean2 모두 같은 판정이었다. 기존 임베딩은 재사용하고 후보의 확정 크롭 44개만 추론했다. 이 결과의 분모는 검출·검수된 과거 창에 한정된다.

관련 자동 테스트 69개가 통과했다. 동결 prefix와 원래 모델 SHA를 확인했고, 새 MPS 모델로 선택 checkpoint를 복원해 Validation 벡터가 비트 단위로 일치했다. 후보 SHA-256은 `33bb8f5b8f478f1305f935c8f7ed624db1b925c9ba4dff938eb23e497719e87d`이다.

팀원용 `MyCarrier_Last2_Continuation_Candidate.zip`은 480,543,474 bytes, SHA-256 `94650b7e89755cb1305f358d7dccc8d165db5e397997f1e9403e416a76295188`이다. ZIP CRC와 추출 16개 파일을 대조했고 격리된 CPU 추론으로 128차원 float32 unit 벡터를 확인했다. ZIP에는 선택 체크포인트 하나, Base 모델, 훈련/추론 config와 개발용 threshold 및 사용법을 담았다. 후보 임베더로 Gallery도 다시 계산한다.

실행은 `scripts/last2_continuation_split.py`로 split을 봉인하고, Mac MPS에서 `scripts/train_last2_continuation.py train` 및 `proxy`에 같은 split 경로와 SHA를 넘겼다. 이후 `scripts/last2_continuation_airport.py`, `scripts/package_last2_continuation.py`를 실행했다. 원본과 가중치·상세 분할·개별 영상 증거는 로컬 run에 보존한다. [집계와 SHA](../experiments/last2-continuation-study-2026-12-01/results.json)
