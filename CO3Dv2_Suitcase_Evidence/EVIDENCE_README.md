# CO3Dv2 Suitcase Phase 1 조사 증빙

조사일: 2026-10-14. 모델 실행·파인튜닝·평가 데이터 구축은 수행하지 않았습니다.

## 재현

이 ZIP을 폴더에 압축 해제하고 다음을 실행합니다. 네트워크·PyTorch 없이 표준 Python만 필요합니다.

```bash
python3 audit_metadata.py
```

실행 결과는 136,667개 이미지 경로, 742개 시퀀스, 평균 184.1873장, min 3/max 204,
136,515개 비공개 제외 프레임 기록, 이미지 ZIP 경로 불일치 0개,
압축 크기 119,852,595,811 bytes와 내부 파일 크기 120,735,276,609 bytes를 재현합니다.
ZIP 디렉터리 JSON은 원격 ZIP의 목록을 조회하여 저장한 것이며, 대용량 이미지 ZIP의 내용 전체를 포함하지 않습니다.

## 파일

- `CO3Dv2_Suitcase_Report.md`: 12개 항목의 최종 보고서, 출처와 한계 포함.
- `verified_summary.json`: 직접 확인한 최종 요약. 실물 개체 수는 null(미확인).
- `sequence_counts.csv`: 742개 시퀀스의 프레임 수·해상도·시각 범위·비공개 제외 프레임 수.
- `suitcase_000.zip`: 공식 전체 Suitcase 메타데이터 원본.
- `suitcase_000_singlesequence.zip`: 공식 singlesequence 메타데이터 원본.
- `suitcase_*.zip.directory.json`: 실제 Range 조회한 중앙 디렉터리 엔트리·offset·압축/비압축 크기·CRC.
- `head-probes.json`: 공식 9개 ZIP의 HEAD 응답 크기·상태·Range 지원 정보.
- `audit_metadata.py`: 오프라인 수량·용량 교차 집계.
- `remote_zip.mjs`: 실제 사용한 HTTP Range/ZIP64 중앙 목록·멤버 추출 코드. Range 206과 길이를 검사합니다.
- `sample_selection.json`, `sample_results.json`: 탐색 샘플 선정과 전송 결과.
- `samples/`: 일반 이미지 36장·마스크 12장, 비공개 이미지·마스크 예시.
- `sample_contact_sheet.jpg`, `mask_contact_sheet.jpg`: 샘플 시점 비교와 마스크 적용 확인.
- `hidden_check/`: `test_unseen` RGB 152개 전부. Pillow로 모든 RGB extrema가 0임을 직접 검사했습니다.
- `links.json`, `data_types.py`, `download_dataset.py`, `download_dataset_impl.py`, `README.md`, `LICENSE`: 공식 CO3D 저장소의 조사 시점 소규모 원본.
- `ABO_*.md`: ABO 공식 README의 조사 시점 사본. 캐리어 subset은 집계하지 않았습니다.

## 출처와 라이선스

CO3D 데이터·코드 원본은 Meta/Facebook research CO3D 배포본입니다.
원본 데이터와 수정 시각 예시는 **CC BY-NC 4.0**이며 `LICENSE`를 함께 보존합니다.
출처: https://github.com/facebookresearch/co3d 및
https://dl.fbaipublicfiles.com/co3dv2_231130/suitcase_000.zip

인용: Jeremy Reizenstein, Roman Shapovalov, Philipp Henzler, Luca Sbordone,
Patrick Labatut, David Novotny. Common Objects in 3D: Large-Scale Learning and
Evaluation of Real-life 3D Category Reconstruction. ICCV 2021.

contact sheet는 리사이즈·배치·파일 ID를 표시한 수정본이며 mask sheet에는
전경 마스크 임계값 128 및 회색 배경 합성이 적용되었습니다. 원본 일반 샘플은 별도 보존합니다.

ABO 문서의 저작권은 Amazon.com에 있으며 현행 라이선스는 CC BY 4.0입니다.
공식 credit: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora,
Jasmine Collins, Jitendra Malik. 출처: https://registry.opendata.aws/amazon-berkeley-objects/

이 묶음은 대학 캡스톤 비상업 조사 재현용입니다. 원본 데이터의 상업 사용이나
학습 가중치 배포 권한을 추가로 부여하는 자료가 아닙니다.
