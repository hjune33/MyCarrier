# 실제 Hard Negative와 합성 후보

모든 새 비교는 이미 검토한 development 자료다. ROI human accept 0, 나머지17개 폴더 identity pending이다. 실제 공항 성능·독립 final Test·파인튜닝 개선을 검증하지 않았다.

실제 기본RGB12개·확정4실물에서45개 이미지쌍/6개 실물관계를 조사했다. 11조건에서495 cosine을 측정했으나 실물쌍495개가 아니다. 같은 디자인/같은 색 다른 크기 및 같은 디자인 다른 색 관계는 사용자가 확인한05 family에서만 사용했다. below는 padded letterbox 전체45개 중 Top10이다. 같은 원본 동시물체 쌍은 표시한다. query별 검색 순위·최고오답·margin은 closed-set-ranking.csv에 있으며, margin=정답−최고오답이다. threshold초과는 calibration watch G1 참고값일 뿐 이 pairwise mining의 운영오탐 판정이 아니다.

| rank | physical A | physical B | cosine | condition | same source |
| --- | --- | --- | --- | --- | --- |
| 1 | MC_005_NAVY_SMALL | MC_005_NAVY_LARGE | 0.864211 | same design/color, different size | False |
| 2 | MC_005_NAVY_LARGE | MC_005_NAVY_SMALL | 0.851029 | same design/color, different size | False |
| 3 | MC_005_NAVY_SMALL | MC_005_NAVY_LARGE | 0.842080 | same design/color, different size | False |
| 4 | MC_005_NAVY_LARGE | MC_005_NAVY_SMALL | 0.838840 | same design/color, different size | True |
| 5 | MC_005_NAVY_LARGE | MC_005_NAVY_SMALL | 0.833947 | same design/color, different size | True |
| 6 | MC_005_NAVY_LARGE | MC_005_NAVY_SMALL | 0.831939 | same design/color, different size | True |
| 7 | MC_005_GRAY_LARGE | MC_005_GRAY_SMALL | 0.809305 | same design/color, different size | True |
| 8 | MC_005_NAVY_SMALL | MC_005_NAVY_LARGE | 0.797209 | same design/color, different size | False |
| 9 | MC_005_NAVY_LARGE | MC_005_NAVY_SMALL | 0.790341 | same design/color, different size | False |
| 10 | MC_005_NAVY_SMALL | MC_005_NAVY_LARGE | 0.770475 | same design/color, different size | False |

동일실물 낮은 cosine10쌍(낮은 점수만으로 검색 실패라 단정하지 않음):

| rank | physical | cosine | partial diagnostic | image A | image B |
| --- | --- | --- | --- | --- | --- |
| 1 | MC_005_NAVY_SMALL | 0.407702 | False | 1USw_88m12QmzjwjzT7ubwcBBVw4Sx8vu:small | 1xpnXfsg2xi9Xj2NfZvFcC9LvqOoXGTE-:small |
| 2 | MC_005_NAVY_SMALL | 0.418720 | False | 1-fwBdPE9JpInUsetD9LM2eJd64cYe-qp:small | 1USw_88m12QmzjwjzT7ubwcBBVw4Sx8vu:small |
| 3 | MC_014_015_BLACK_SOFT | 0.487245 | True | 1ByGCQodpRR0-xwvfdy-LNiegJPz8r-Kc:single | 16xYKHrwQPMC84cpDQ5qT41U4Dt7DNjv0:single |
| 4 | MC_005_NAVY_SMALL | 0.488367 | False | 1y7Dx67behkrzlzKbzyJCAGYXuXh5fmBd:small | 1xpnXfsg2xi9Xj2NfZvFcC9LvqOoXGTE-:small |
| 5 | MC_005_NAVY_SMALL | 0.495491 | False | 11FPeMU7MM3XzW8W5SgHiUYuJ3a804q83:small | 1xpnXfsg2xi9Xj2NfZvFcC9LvqOoXGTE-:small |
| 6 | MC_005_NAVY_SMALL | 0.499369 | False | 1wZjeV_jtIY8x-HRzU9kkk4JvJDO6oqQs:small | 1USw_88m12QmzjwjzT7ubwcBBVw4Sx8vu:small |
| 7 | MC_005_NAVY_SMALL | 0.524128 | False | 11FPeMU7MM3XzW8W5SgHiUYuJ3a804q83:small | 1-fwBdPE9JpInUsetD9LM2eJd64cYe-qp:small |
| 8 | MC_005_NAVY_LARGE | 0.525327 | False | 1rvnL7vAUTw_UBFDpZU5uW8ezGqzuVyOW:large | 1-fwBdPE9JpInUsetD9LM2eJd64cYe-qp:large |
| 9 | MC_014_015_BLACK_SOFT | 0.538919 | True | 1yEZjosGXatjufWuVwj4gHxTj_81lL2wd:single | 16xYKHrwQPMC84cpDQ5qT41U4Dt7DNjv0:single |
| 10 | MC_014_015_BLACK_SOFT | 0.543263 | True | 1ByGCQodpRR0-xwvfdy-LNiegJPz8r-Kc:single | 1x0NTp-pWn5_os6JpGeP9BqBxtUeYX1Og:single |

자료는 real-hard-negatives.csv, positive-pairs.csv. Contact Sheet는 Git 제외 datasets/finetuning-study/contact-sheets/{real-negative,positive}-{1,2}.jpg. 부분관찰 black은 primary negative에 넣지 않았다. 미확인17개·14/15동일실물은 다른실물 음성으로 넣지 않았다.

합성 B: 지정ZIP 실재0, 4개이미지/출처 매핑0으로 **미실행**. controlled low-res/밝기/가림은 실제 사진을 변환한 민감도 분석이며 생성형 후보4개를 대신하지 않는다. ZIP 복원 시 원본 SHA·생성 파라미터·원본-합성 대응을 기록하고 같은encoder/processor로 보조 점수·순위·margin·고정 calibration threshold 비교만 실행한다. 실제 독립개체 정확도나 학습 필요성 결론에 합산하지 않는다.
