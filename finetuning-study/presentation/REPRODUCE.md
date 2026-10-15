# 재검증과 재생성

기존 실험 CSV·weights·프로토콜을 수정하지 않는다. 이번 결과는 별도 `presentation/`에 생성했다. `presentation_build.py`는 Phase A 최초 생성용이며 최종 통합 문서를 재생성하는 도구가 아니다. 다시 실행하면 Phase A 문서·HTML이 덮어써지므로 최종 발표 폴더를 보존하고 별도 checkout에서 실행한다.

```sh
MPLCONFIGDIR=/private/tmp/mycarrier-mpl selfshot-reid/.venv/bin/python -m unittest discover -s finetuning-study/tests -v
MPLCONFIGDIR=/private/tmp/mycarrier-mpl selfshot-reid/.venv/bin/python -m unittest discover -s selfshot-reid/tests -v
```

ABO 원본은 Git 제외 `datasets/abo-pilot-20261015/`에 보존했다. 공식 메타데이터 전체 16 shard를 category/type와 상품명으로 조사하고, item ID 정렬·조건 필터 후 main+처음 3개 other를 검수했다. `abo/metadata-audit.json`, `selected-products.json`, `download-ledger.json`, `image-manifest.csv`, 점수 확인 전 고정한 `plan.json`에 재확인 근거가 있다. 원본 다운로드 URL과 SHA는 manifest에 있으며 공식 라이선스를 함께 확인해야 한다.

재추론이 필요한 경우 기존 결과를 덮어쓰지 않도록 반드시 새로운 `--out` 경로를 사용한다. cached weights는 이 Mac의 기존 selfshot 저장소에서 읽는다. 모델을 재실행하지 않는 수치 재검증은 `pairs.csv`, `ranking.csv`, 원본 baseline CSV를 사용한다.

```sh
MPLCONFIGDIR=/private/tmp/mycarrier-mpl selfshot-reid/.venv/bin/python finetuning-study/abo_pilot.py \
 --repo . --plan finetuning-study/presentation/abo/plan.json \
 --source-root datasets/abo-pilot-20261015 \
 --out /private/tmp/mycarrier-abo-repeat
```

이번에 실제 사용한 전처리는 `selfshot-reid/prepare.py::letterbox`: RGB·종횡비 유지·BICUBIC·224×224·배경(128,128,128)·ImageNet mean/std다. CLS 768차원을 L2 정규화하여 cosine을 구했다. 자체 crop과 ABO 전체 카탈로그 이미지는 같은 전처리 계약이지만 ROI 조건 자체는 다르다.

발표 자료 `deck-source.mjs`는 bundled `@oai/artifact-tool`를 사용한 원본이다. 인수 1은 저장소 경로, 인수 2는 새 임시 build 경로다. `deck-chart-data.json`에 실제 histogram 및 ROC 편집 좌표가 있다. 파일 내 runtime/skill 경로는 이 Mac 기준이며 다른 환경에서는 해당 경로를 먼저 맞춰야 한다. charts/tables are native; 원본 이미지 증거의 ID·해시는 각 evidence CSV에서 추적한다.
