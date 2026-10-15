# 파인튜닝 필요성 평가

**C: 판단 근거 부족.** 동결 모델의 실제 실패는 확인했지만 파인튜닝 필요성/개선 가능성의 검증과는 다르다. 조건부 파인튜닝은 실행하지 않았다(optimizer0).

원본/개선 baseline을 같은 development Query에서 비교해 전처리·다른면등록이 일부 바꾸는 것을 확인했다. 그러나 basic4 대부분0/7이고 2ID 고정5Query의 개선은 조건에 민감하다. 충분한 독립 평가에서 남는 본체식별 오류라는 전제가 아직 입증되지 않아 A/B를 선택할 수 없다.

학습 gate: 확정5실물은모두이미본개발자료, 독립다중뷰train0/untouchedfinalTest0, CO3Dhumanphysical0, synthetic실제자산0, 공식서비스허용FP/FN미정. 남는grayLarge1장도calibrationgraySmall과같은원본이다. 미확인17개나archivedtest6nominal그룹을새train정답으로편입하면관계오류/누출을감추게된다. 이부족은 training-gate.json/plan.json/sourceSHA로 재현된다.

충분한 데이터 확보 뒤에는 backbone동결·metric head/작은일부층조정 등 후보를 label수·메모리·baseline실패유형에 맞춰 선정하고 사전에 고정한다. 지금 특정 loss·epoch·학습률을 최선으로 지정하지 않는다. train물리ID와validation/finalTest를분리하고 같은 source/video/session을교차배정하지않는다. hardnegative를개발/학습에채굴한뒤동일Test를독립평가로재사용하지않는다.

실물ID부터 추가검수 → 독립사진/동영상 확보 → crop승인 → calibration으로설정고정 → 새finalTest비교 순서다. 기준을만족하면A, 독립환경에서중요오류가남고전처리로설명되지않으면B의제한학습파일럿, 여전히부족하면C유지다.
