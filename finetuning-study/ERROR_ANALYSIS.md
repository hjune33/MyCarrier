# 오류 원인과 후속 진단

기본 letterbox Top1 0/7 중 예측 {'MC_005_GRAY_SMALL': 6, 'MC_005_NAVY_LARGE': 1}. 색/크기·시점에 따른 feature 혼동은 실제 관찰이다. 그러나 ROI 인간 승인0, 제한된배경/세션, 유사제품군만으로 모델 전체 문제나 학습필요성을 단정할 수 없다.

1. Crop: center224가 AI bbox 사각형 면적의 36.9–80.7%만 보존했다(36조건). 물체의 의미상 완전성 측정이 아니라 bbox기하이다. letterbox는사각형100%지만 padding/배경이 남는다. 기본4ID에서는 paddedcenter0/7→paddedletterbox0/7, tightletterbox1/7로 단순crop만으로 해결 입증 실패.
2. 회전: 현재18개의 nativeROI는 모두세로라 long_axis_CW는letterbox와 동일했다. C4는4회추론/평균의 비용이 추가되고 basic4는여전히0/7이다. 회전불변성을 운영상 확보했다는 의미가 아니다.
3. 등록구성: 고정5Query에서 paddedletterbox G1mean3/5, G2same2/5, G2diverse3/5. paddedC4는2/5→2/5→4/5이나 basic4는0/7. 가장 높은 개발 수치를 채택한 final성능으로 보고하지 않는다. 실제 paired 개선·악화는 paired-changes.csv에88개 등록/매칭/후보수 비교와11개 전처리 비교로 전부 보존했다.
4. 후보수: 같은네이비Gallery·같은5Query의g1과matched4를 비교해 그레이 distractor 영향과 입력전처리를 분리했다. Gallery조합6개 전부×11조건=66개는gallery-sensitivity.csv. 어느한조합의100%를일반성능으로 쓰지 않는다.
5. controlled stress: 저해상도56·밝기.65·가림10% 모두 같은원본의 변환이다. 가림G1 5/5처럼 좋아진 조건도 사후선택하지 않는다. 배경/특정부위feature 민감성의 후속 가설이며 자연촬영 강건성의 증거가 아니다.
6. CO3D:9sameROI RGB↔Mask cosine 0.848–0.940. Query6개중RGB와Mask gallery cosine의대소가바뀌는경우가있다. frame49는RGB0.842→Mask0.726. mask정확성/실물pending,단일시퀀스라정답검색개선율을계산하지않았다. poseproxy와점수는CSV에있고독립원인회귀/유의성은주장하지않는다.
7. 라벨: 과거test4/5음성8행은확정동일실물이었다. 기존F1.82는수정라벨에서.744인점수감사이며학습효과가아니다.
8. threshold: calibrationF1=1이어도transfer에FP/FN발생. 추가진단은FOLLOWUP_PROTOCOL.md대로calibration동률최적후보를전부비교했다. calibration-optimal-transfer-sensitivity.csv에범위를보존하며transfer최선threshold는선정하지않았다.

실제이미지인간검수·새독립세션·확정유사실물관계를우선확보해야배경/본체식별/학습문제를분리할수있다. 이미지pair나프레임을독립표본으로둔좁은CI·p-value는보고하지않았다.
