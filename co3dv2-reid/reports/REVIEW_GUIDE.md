# Phase 2-A 사용자 검수 안내

현재 12개 후보는 모두 pending입니다. 실물 개체 및 최종 split을 아직 확정하지 않았습니다.

이미지는 GitHub에 업로드하지 않았습니다. 아래 링크는 현재 로컬 checkout에 데이터가 있을 때만 열립니다.

[전체 후보 overview](../../datasets/co3dv2-pilot/contact-sheets/overview.jpg)

| 시퀀스 | 6장 RGB·mask·crop | 상대 카메라 최대 각도 |
|---|---|---|
| 31_1262_4177 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/31_1262_4177.jpg) | 81.5° |
| 31_1359_4114 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/31_1359_4114.jpg) | 105.6° |
| 387_46785_93116 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/387_46785_93116.jpg) | 117.8° |
| 400_51412_101057 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/400_51412_101057.jpg) | 122.6° |
| 402_52476_102859 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/402_52476_102859.jpg) | 52.1° |
| 404_53724_104759 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/404_53724_104759.jpg) | 120.0° |
| 422_58640_113583 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/422_58640_113583.jpg) | 102.6° |
| 428_60182_117245 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/428_60182_117245.jpg) | 98.4° |
| 430_60659_118436 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/430_60659_118436.jpg) | 66.1° |
| 48_2727_7938 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/48_2727_7938.jpg) | 56.0° |
| 50_2927_8635 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/50_2927_8635.jpg) | 58.8° |
| 50_2955_8874 | [Contact Sheet](../../datasets/co3dv2-pilot/contact-sheets/50_2955_8874.jpg) | 89.0° |

1. 각 sheet의 원본에서 여행용 여부, 동일 캐리어가 이어지는지, 시점·가림·흐림을 확인하세요.
2. overlay와 crop에서 본체·손잡이·바퀴가 보존되고 불필요한 배경이 적은지 확인하세요.
3. 다른 후보와 실물 동일성·중복 의심 및 유사한 다른 실물 여부를 비교하세요. 확정 근거가 없으면 pending으로 유지하세요.
4. [원본 검수 CSV](../../datasets/co3dv2-pilot/review.csv) 또는 [Git 관리용 CSV](pilot/review.csv) 중 하나를 수정하고 경로를 알려 주세요. 판정 기준·필수 열은 [README](../README.md#사람-검수)에 있습니다.
5. 검수 후 추가 등록·Query 프레임을 확보하고 다시 검수합니다. 현재 6장만으로 최종 데이터셋이 완성된 것은 아닙니다.

같은 시퀀스의 촬영 세션 공유와 시퀀스 간 동일 실물의 불확실성은 별도로 남습니다. 최대 카메라 각도는 실제 정면·측면 판정의 대체 지표가 아닙니다.
