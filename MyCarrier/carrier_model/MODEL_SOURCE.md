# 고정 모델 출처와 upstream 라이선스

확인일: 2026-11-19 (Asia/Seoul).
이 문서는 모델 출처·파일 식별과 공식 upstream 라이선스 근거를 기록한다.
패키지의 동등성·실행 검증 결과는 별도 검증 영수증을 따른다.

## 사용 모델

- Base: `facebook/dinov2-base`
- Hugging Face 고정 revision: `f9e44c814b77203eaa57a6bdbbd535f21ede1415`
- Base safetensors SHA-256: `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`
- Base config SHA-256: `f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70`
- MyCarrier fine-tuning: Last2, seed42, 선택 epoch3
- 원래 checkpoint SHA-256: `97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973`
- 출력: 이미지별128차원 L2 단위 임베딩

원래 checkpoint는 `mycarrier-image-training-v1` 형식으로 마지막2개 block·최종 LayerNorm·Linear Head의
40개 tensor(14,278,784 parameter)를 담는다. Base의 나머지 가중치는 별도 공식 safetensors에서 복원한다.
optimizer·RNG·Validation 기록은 학습 checkpoint의 부가 정보이며 standalone 추론에 필요하지 않다.
추론용 파생 파일을 만들더라도 원래 checkpoint는 변경하지 않고, 파생 파일의 SHA는 원본 SHA와 구분한다.

원래 학습/서비스 경로는 최종 LayerNorm 뒤 CLS → L2 정규화 → Linear(768→128, bias 포함) → L2 정규화다.
기존 서비스는 반환 직전128차원 벡터를 한 번 더 정규화한다.
Base config의 `image_size=518`, `patch_size=14`를 입력 crop224에 맞춘다는 이유로 바꾸지 않는다.

## 공식 라이선스 확인

실제 사용한 HF 고정 revision의 [모델 API](https://huggingface.co/api/models/facebook/dinov2-base/revision/f9e44c814b77203eaa57a6bdbbd535f21ede1415)와
[모델 카드](https://huggingface.co/facebook/dinov2-base/blob/f9e44c814b77203eaa57a6bdbbd535f21ede1415/README.md)의 metadata에서
`apache-2.0`을 확인했다. 해당 HF revision의 파일 목록에는 별도 `LICENSE`/`NOTICE` 파일이 없었다.

공식 `facebookresearch/dinov2`의 commit
`7764ea0f912e53c92e82eb78a2a1631e92725fc8`에서 다음 원문을 확인했다.

- [README의 License 절](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/README.md)은 DINOv2 코드와 모델 가중치에 Apache License 2.0을 명시한다.
- [LICENSE 원문](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/LICENSE)을 바이트 그대로
  [third_party/DINOV2_LICENSE.txt](third_party/DINOV2_LICENSE.txt)에 보존했다.
- LICENSE SHA-256: `600cc67cc4cb2f5ea317dcfc687ad1c74dc4bec8782bbe9db0afd83513b935b7`
- 그 commit의 root 목록에서 별도 `NOTICE`는 확인되지 않았다. 없는 NOTICE를 임의 작성하지 않았다.
- 현재 upstream의 CELL/XRAY 모델용 별도 라이선스 파일은 이 고정 `dinov2-base`를 사용하는 근거와 구분한다.

두 repository의 revision은 서로 다른 식별자다. GitHub License 수집 commit을 HF 가중치 revision과 같다고 표시하지 않는다.
공식 API URL·원문 SHA·파일 목록 확인 범위는
[third_party/UPSTREAM_MODEL_LICENSE_METADATA.json](third_party/UPSTREAM_MODEL_LICENSE_METADATA.json)에 기록했다.
이 확인에는 새 가중치 다운로드나 모델 추론을 사용하지 않았다.

## 배포 범위의 구분

- 위 Apache 원문은 확인한 upstream DINOv2 코드/모델의 근거다. 이 문서가 MyCarrier 전체 코드에 새 라이선스를 부여하지 않는다.
- 프로젝트 자체 코드·fine-tuning 산출물과 학습 사진의 사용 권리는 별도 항목이다. upstream 모델 라이선스로 사진 권리·실물 동일성·촬영 출처를 승인한 것으로 표시하지 않는다.
- `requirements.txt`로 별도 설치하는 PyTorch·Transformers·NumPy·Pillow 등의 라이선스/고지는 각 설치 배포물을 따른다. 이 문서가 그 배포물의 고지를 대체하지 않는다.
- 모델·전처리·파생 가중치의 변경 여부와 출처는 패키지 manifest에 남긴다. 원본 모델이나 보호된 Phase 5/10 Test·실물 평가 사진은 이 라이선스 확인을 위해 수정하거나 읽지 않았다.
