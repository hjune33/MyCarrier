# Phase 2-A 후속 검수·후보 확보 기록

2026-10-14. 상태: 기존 후보 승인 5·제외 5·보류 2를 반영했고, 새 시퀀스 18개와 보류 후보 대체 12쌍을 확보했습니다. **새 후보·대체 프레임 사람 검수 대기이며 최종 Gallery/Query·split은 생성하지 않았습니다.**

## 기존 12개 판정과 필드 근거

| 후보 | 판정 | 확인한 근거 | 미확인/다음 검수 |
|---|---|---|
| 31_1262_4177 | accept | 사용자: 공항용 여행 캐리어 형태·다중 시점 확인 | 품질·mask 별도 pass 미제공, 실물 중복 미확인, 최종 프레임 재검수 |
| 31_1359_4114 | reject | 사용자: 바퀴 달린 여행용이 아니거나 대상 조건 확인 어려움 | 개별 비해당/불확실의 상세 구분 미제공. mask·동일성을 추측하지 않음 |
| 387_46785_93116 | reject | 사용자: 바퀴 달린 여행용이 아니거나 대상 조건 확인 어려움 | 개별 비해당/불확실의 상세 구분 미제공. mask·동일성을 추측하지 않음 |
| 400_51412_101057 | pending | 사용자: 비닐·받침대 영향 | 대체 이미지에도 영향이 남는다는 관찰. 재검수 전 승인하지 않음 |
| 402_52476_102859 | accept | 사용자: 공항용 여행 캐리어 형태·다중 시점 확인 | 품질·mask 별도 pass 미제공, 실물 중복 미확인, 최종 프레임 재검수 |
| 404_53724_104759 | reject | 사용자: 바퀴 달린 여행용이 아니거나 대상 조건 확인 어려움 | 개별 비해당/불확실의 상세 구분 미제공. mask·동일성을 추측하지 않음 |
| 422_58640_113583 | accept | 사용자: 공항용 여행 캐리어 형태·다중 시점 확인 | 품질·mask 별도 pass 미제공, 실물 중복 미확인, 최종 프레임 재검수 |
| 428_60182_117245 | pending | 사용자: 가림·흐림·mask 품질 문제 | 현재 대표 프레임 quality/mask는 fail, 대체 프레임 개선 여부는 사용자 재검수 필요 |
| 430_60659_118436 | reject | 사용자: 바퀴 달린 여행용이 아니거나 대상 조건 확인 어려움 | 개별 비해당/불확실의 상세 구분 미제공. mask·동일성을 추측하지 않음 |
| 48_2727_7938 | accept | 사용자: 공항용 여행 캐리어 형태·다중 시점 확인 | 품질·mask 별도 pass 미제공, 실물 중복 미확인, 최종 프레임 재검수 |
| 50_2927_8635 | reject | 사용자: 바퀴 달린 여행용이 아니거나 대상 조건 확인 어려움 | 개별 비해당/불확실의 상세 구분 미제공. mask·동일성을 추측하지 않음 |
| 50_2955_8874 | accept | 사용자: 공항용 여행 캐리어 형태·다중 시점 확인 | 품질·mask 별도 pass 미제공, 실물 중복 미확인, 최종 프레임 재검수 |

- 승인 5개는 후보의 형태·다중 시점 승인입니다. CSV의 quality/mask/identity를 임의로 pass로 승격하지 않았습니다.
- 실제 physical_group은 전부 빈칸, identity_status는 pending입니다. 현재 완전 검수 그룹 수 0개는 승인 후보 5개가 취소됐다는 뜻이 아닙니다.
- 기존 검수 전 CSV/JSON은 [history/](history/)에 보존했습니다. CSV의 줄바꿈만 Git용 LF로 정규화했고 원래 source SHA는 JSON에 남습니다. 기존 초기 다운로드·테스트 보고서는 삭제하지 않았습니다.
- CSV 상세 근거: [기존 12개 검수 CSV](../pilot/review.csv). 실제 원본 입력도 datasets/co3dv2-pilot/review.csv에 반영했습니다.

## 신규 18개 Contact Sheet

아래 이미지는 Git에서 제외됩니다. 링크는 로컬 checkout에 데이터가 있을 때 열립니다. 신규 CSV는 [pilot/review.csv](pilot/review.csv) 또는 datasets/co3dv2-round2/review.csv 중 한 곳을 수정하고 경로를 알려 주세요.

[신규 전체 후보](../../../datasets/co3dv2-round2/contact-sheets/overview.jpg) · [기존 승인 5개와 신규 후보 비교](../../../datasets/co3dv2-round2/contact-sheets/cross-batch-overview.jpg)

| 새 시퀀스 | 6장 RGB·mask·crop | 최대 상대 카메라 각도 | 상태 |
|---|---|---|---|
| 188_20330_37693 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/188_20330_37693.jpg) | 120.2° | pending |
| 188_20349_38443 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/188_20349_38443.jpg) | 144.3° | pending |
| 247_26504_52260 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/247_26504_52260.jpg) | 107.6° | pending |
| 253_27196_53613 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/253_27196_53613.jpg) | 163.4° | pending |
| 378_44315_88276 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/378_44315_88276.jpg) | 122.4° | pending |
| 399_50983_100007 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/399_50983_100007.jpg) | 46.5° | pending |
| 403_52904_103279 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/403_52904_103279.jpg) | 144.1° | pending |
| 404_53665_104661 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/404_53665_104661.jpg) | 96.2° | pending |
| 407_54888_105736 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/407_54888_105736.jpg) | 95.4° | pending |
| 407_54893_105739 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/407_54893_105739.jpg) | 69.1° | pending |
| 420_58281_112667 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/420_58281_112667.jpg) | 81.7° | pending |
| 422_58736_114285 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/422_58736_114285.jpg) | 137.4° | pending |
| 428_60218_117493 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/428_60218_117493.jpg) | 140.4° | pending |
| 480_68481_133013 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/480_68481_133013.jpg) | 108.7° | pending |
| 482_68946_133920 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/482_68946_133920.jpg) | 110.4° | pending |
| 501_72095_140314 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/501_72095_140314.jpg) | 77.2° | pending |
| 50_2977_9019 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/50_2977_9019.jpg) | 81.7° | pending |
| 575_84524_166982 | [Contact Sheet](../../../datasets/co3dv2-round2/contact-sheets/575_84524_166982.jpg) | 123.2° | pending |

대표 6장으로 여행용 여부·시점·가림·흐림·mask·본체와 바퀴/손잡이 보존을 확인하세요. 기존 승인 후보 및 신규 후보 서로 간의 실물 중복도 비교하세요. 후보 accept는 travel_suitcase/view_diversity 근거만 제공하며 quality/mask/identity는 확인하지 못했다면 pending으로 남길 수 있습니다.

## 보류 후보의 대체 프레임

- [400 대체 6장](../../../datasets/co3dv2-pilot/reconsideration/contact-sheets/400_51412_101057.jpg): 비닐과 받침대가 계속 보이고 일부 crop에는 받침대가 포함됩니다. 보류 유지, 사람 재검수 필요.
- [428 대체 6장](../../../datasets/co3dv2-pilot/reconsideration/contact-sheets/428_60182_117245.jpg): 다른 시간·시점의 대체 후보입니다. 가림·흐림·mask 문제가 충분히 개선됐다는 pass 판정은 하지 않았습니다.
- 이전 6개 프레임과 시간 범위의 5% 이상 떨어진 6쌍씩을 선정했고 RGB 12장·mask 12장 전부 무결성·디코딩을 통과했습니다. 원본 preview·sheet는 보존했습니다.

## 실제 검증·예산

- 새 배치: RGB 108장·mask 108장, 원본 RGB 6,163,296 bytes·mask 4,337,531 bytes. 모든 CRC32·SHA-256·디코딩·크기 대응 통과.
- 기존 12개 시퀀스 ID 전부 제외: 교집합 0개. 이전 RGB와 동일 SHA-256 0쌍, difference hash 임계 6 이하 제안 0쌍. **실물 중복 없음의 증명은 아닙니다.**
- 공식 metadata·7개 ZIP 목록은 기존 cache를 SHA-256 대조로 복사해 재사용했고 7개 archive 서버 식별자를 다시 확인했습니다. metadata ZIP SHA-256·경로 대응도 재검증했습니다.
- 신규 배치 네트워크 수신 본문 10,419,989 bytes, 보류 대체 다운로드 2,494,353 bytes. 전체 이미지 ZIP 다운로드 없음.
- 신규 preview 재실행: 216개 파일 재사용, 이미지 전송 0 bytes. 최초/재실행 manifest 바이트 일치.
- preview manifest SHA-256: `84939815c7c4208faf05c1789b7dc793ff60f9623c960567156971628d9161d6`.
- 최초 원본·derived·Contact Sheet·cache·preview manifest 240개 파일의 SHA-256 유지. Phase 1 Evidence·베이스라인 62개 파일도 유지.
- 새 배치 preflight 공간 10,067,705,856 bytes, 로컬 macOS arm64. cloud 접근·지속성·외부 백업은 미확인. 이전 실행의 로컬 파일이 이번 실행에도 남아 있어 재사용한 사실은 확인했습니다.
- 여러 배치 검수를 합산하면 현재 후보 accept 5·reject 5·pending 20, 완전 검수 그룹 0개입니다. 새 18개를 실제 서로 다른 실물 18개로 보고하지 않습니다.
- Python 자동 테스트 18/18, Node 9/9 통과. 부분 accept와 legacy CSV의 잘못된 동일성 승격 차단, 제외 목록·대체 프레임 재현, cache 재사용, 배치 간 검수 합산·중복 제안·기존 sheet 보존을 검증했습니다. Gallery/Query 테스트는 합성 fixture입니다.

## 다음 단계

1. 사용자 검수 결과를 기다립니다. 새 18개·보류 대체 프레임·기존 승인 후보의 mask/동일성 근거를 확인합니다.
2. CSV를 재import하고 완전 검수된 실제 그룹이 총 10개 이상일 때 등록 3장·Query 8~12장을 선정합니다. 배치 간 동일 실물은 한 그룹으로 묶습니다.
3. 추가 선정한 개별 프레임을 다시 사람이 검수한 후 split·누출 검증을 진행합니다.
4. 미등록·Hard Negative 및 표본 규모는 Phase 2-B/3에서 재평가합니다. DINOv2 실행·자동 Merge는 하지 않습니다.

명령과 필드 정의: [CLI README](../../README.md). 소용량 증빙: [pilot/](pilot/)와 [alternatives/](alternatives/).
