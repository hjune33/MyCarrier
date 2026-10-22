import csv
import io
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def read(p): return json.loads(p.read_text())
summary=read(HERE/'results/summary.json')
execution=read(HERE/'results/execution.json')
verification=read(HERE/'results/verification.json')
selection=read(HERE/'selection.json')
rows=list(csv.DictReader((HERE/'results/retrieval-results.csv').open()))
index={r['query_id']:r for r in rows}
reviews=read(HERE/'visual-review.json')
sources=selection['records']
assert verification['csv_recomputed_identically']
assert len(rows)==45 and len(sources)==15
def output_csv(name,items):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0])); w.writeheader(); w.writerows(items)
output_csv('source-manifest.csv',[{
    'source_id':r['selection_id'],'group_id':r['group_id'],'source_folder':r['source_folder'],
    'source_filename':r['source_filename'],'drive_id':r['drive_id'],'drive_url':r['drive_metadata']['url'],
    'source_type':r['source_type'],'physical_identity_confirmed':r['physical_identity_confirmed'],
    'original_sha256':r['sha256'],'reference_crop_sha256':r['crop_sha256']} for r in sources])
output_csv('visual-review.csv',[{
    'query_id':r['id'],'condition':r['condition'],'roi_norm':json.dumps(r['roi_norm']),
    'apparent_view_change':r['apparent_view_change'],'actual_view_degrees':'',
    'source_hand_removed':r['source_hand_removed'],'human_quality_approved':False,
    'included_in_evaluation':True,'observation':r['observation']} for r in reviews])
condition_names={'A':'배경·조명 변경 의도','B':'작은 각도 변경 의도','C':'배경·조명 + 작은 각도 변경 의도','ALL':'전체'}
condition_table=[]
for c in ('A','B','C','ALL'):
    s=summary[c]
    condition_table.append(f"| {c} {condition_names[c]} | {s['source_top1_count']}/{s['n']} | {s['source_top1_rate']*100:.2f}% | {s['source_cosine_mean']:.6f} | {s['source_cosine_min']:.6f}–{s['source_cosine_max']:.6f} |")
source_table=[]
for r in sources:
    sid=r['selection_id']
    cells=[f"{float(index[sid+'-'+c]['source_cosine']):.6f} / {index[sid+'-'+c]['source_rank']}위" for c in 'ABC']
    source_table.append('| '+sid+' '+r['group_id']+' | '+' | '.join(cells)+' |')
source_links='\n'.join(f"- {r['selection_id']}: [{r['source_filename']}]({r['drive_metadata']['url']}) — {r['source_type']}; 실물 ID {'확인' if r['physical_identity_confirmed'] else '잠정'}" for r in sources)
review_lines='\n'.join(f"- {sid}: "+next(r['observation'] for r in reviews if r['source_id']==sid) for sid in [r['selection_id'] for r in sources])
previews='\n\n'.join(f"![S{n:02d}–S{n+2:02d}: 원본 / A / B / C](previews/comparison-{n:02d}-{n+2:02d}.webp)" for n in (1,4,7,10,13))
fence=chr(96)*3
report=f"""# 원본 참조 캐리어 AI 재생성 15×3 및 Frozen DINOv2 평가

작업일: 2026-10-22, Asia/Seoul. **이미지 생성·AI 시각 검수·실제 추론·수치 재계산 검증 완료.**

## 결과

원본 15장을 Gallery로 등록하고, 각 원본에서 생성한 3개 조건의 이미지 45장을 Query로 검색했다. 대응 원본을 1위로 찾은 것은 **44/45장(97.78%)**, Top-3는 **45/45장**이었다. 전체 원본 cosine 평균은 **0.872435**다. 이 수치는 이 후보 구성에서의 **원본 대응 검색률**이며 실물 동일성 수락률이나 공항 정확도가 아니다.

| 생성 조건 | 대응 원본 Top-1 | 비율 | 원본 cosine 평균 | 최소–최대 |
|---|---:|---:|---:|---:|
{chr(10).join(condition_table)}

조건별 수치는 각각 15개 원본을 공유한다. 45개 Query를 45개 독립 실물 표본으로 세지 않는다. Cosine 0.872435를 인식률 87.24%로 해석하지 않는다.

## 실험 질문과 범위

원본의 주요 캐리어 디자인을 유지하도록 AI에 전체 사진 재생성을 지시하고, 배경·조명 및 작은 시점 변화 후에도 원본과 특징이 연결되는지 확인했다. 학습·파인튜닝은 하지 않았다.

- A: 원본과 비슷한 구도에서 공항 도착 홀 형태의 배경·조명으로 변경.
- B: 원래 배경 유형·조명을 유지하도록 하며 약 30도 수평 시점 변화를 지시.
- C: A의 배경·조명과 B의 시점 변경을 함께 지시.
- 사용자가 고른 15–45도 범위의 작은 변화를 목표로 했지만, **실제 회전각을 측정하거나 이 범위를 충족했다고 검증하지 않았다.** 일부 B/C는 변화가 작거나 불분명하다. 조건명은 생성 의도다.
- 생성 도구는 image_gen.imagegen. 원본 픽셀을 잘라 붙이는 후처리는 하지 않았고 전체를 새로 그리도록 프롬프트에 명시했다. 도구 내부의 픽셀 보존 방식·참조 강도·모델 버전·seed는 노출되지 않아 **모든 픽셀이 100% 새로 생성됐다는 기술적 보증은 하지 않는다.**
- 원본을 참조한 생성물이므로 독립적인 실제 촬영 Test가 아니다.

## 원본 선정과 출처

Google Drive 캐리어사진 폴더의 이번 조회에서 이미지 66개가 확인됐다. 기존 객체 manifest와 연결하고, 미니케이스 MC_020 및 한 변 224px 미만의 객체 crop을 제외했다. 남은 **{selection['eligible_group_count']}개 잠정/확정 개체 그룹**에서 Python Random({selection['seed']})으로 15개 그룹을 뽑고, 각 그룹에서 적합 이미지 한 장을 무작위로 선택했다. 14·15번 폴더는 기존 사용자 확인에 따라 같은 실물 그룹으로 합쳤다. 다중 캐리어 사진은 기존 개별 객체 ROI를 사용했다.

선정 결과는 실제 사진 7장과 영상 추출 이미지 8장이다. 기존 기록에서 실물 ID가 확인된 그룹 4개와 잠정 그룹 11개가 포함되며, **서로 다른 실물 15개를 새로 확정한 것은 아니다.** 입력 선정과 45개 생성 프롬프트는 DINO 점수 계산 전에 고정했다.

현재 Drive ID·파일명·크기·수정시각을 조회해 이전 다운로드 기록과 대조하고, 기존 로컬 원본과 참조 crop의 SHA-256을 기존 manifest와 확인해 재사용했다. 새 다운로드는 0장이다. 요청한 원격 md5Checksum은 커넥터가 반환하지 않아 원격 파일 바이트의 신규 checksum 검증은 수행하지 않았다.

{source_links}

## 생성 및 검수

각 작업을 1회씩 실행해 총 **45회 생성, 45개 결과**를 얻었다. 재시도·점수 기반 선별·점수 이후 재생성은 0회다. 45장 모두 주 평가에 포함했다. 생성 원본 PNG는 수정하지 않고 보존했다. 프롬프트 전문은 [generation-plan.json](generation-plan.json), 결과 SHA·경로는 [generation-receipts.json](generation-receipts.json)에 있다.

AI가 전체 원본·생성 이미지와 비교판을 확인하고, 추론 전에 각 생성 이미지의 사각형 ROI와 관찰 기록을 고정했다. 사람의 최종 품질 승인이나 정밀 브랜드·3D 일관성 검증은 수행하지 않았다. 손·이웃 캐리어를 제외하도록 생성 지시했으므로 일부 사례에는 각도·배경 외 변화도 있다.

{review_lines}

## 동일 전처리와 실제 추론

- 모델: {execution['model']}, revision {execution['revision']}.
- 가중치 SHA-256: {execution['weights_sha256']}.
- 원본은 기존 검수 ROI, 생성 이미지는 점수 전에 지정한 ROI를 적용했다. EXIF 보정 RGB → 직사각형 객체 ROI → 객체 최대 변 80%를 차지하는 회색128 정사각 패딩 → 기존 BICUBIC 짧은 변256 → center224 → ImageNet 정규화 → CLS 768D → L2 정규화 → cosine이다.
- 직사각형 안 배경과 가림은 남는다. 전경 mask 분리는 하지 않았다. 잘린 원본의 실제 미관찰 부위를 복원했다고 처리하지 않는다.
- 원본 15장과 생성 45장 **모두 새로 추론**했다. 이전 임베딩 재사용은 0개다. 실제 장치 {execution['device']}, Python {execution['python']}, PyTorch {execution['torch']}, Transformers {execution['transformers']}.
- eval·전체 파라미터 동결·inference_mode를 15개 배치의 forward hook에서 확인했다. 모델 forward 측정 {execution['model_seconds']:.3f}초이며 모델 로드·준비 시간은 제외했다. optimizer 0회, 학습/파인튜닝 0회.
- 검증된 운영 threshold가 없어 threshold fitting 및 최종 같은 개체 수락/거절은 실행하지 않았다. CSV의 관련 필드는 공란이다.

## 원본별 결과

각 칸은 원본 cosine / 원본 순위다. 후보 수는 모든 검색에서 15개다.

| 원본/그룹 | A 배경·조명 | B 각도 의도 | C 복합 의도 |
|---|---:|---:|---:|
{chr(10).join(source_table)}

전체 45개 순위·Top1/Top2·margin은 [retrieval-results.csv](results/retrieval-results.csv), 모든 Query×Gallery 675개 점수는 [all-scores.csv](results/all-scores.csv)에 있다.

## 원본을 1위로 찾지 못한 사례

**S08-B**는 라벤더 캐리어 뒷면을 가로 방향으로 생성한 이미지다.

- 대응 원본 S08 cosine **0.660172, 3위**.
- 1위는 블루그레이 지그재그 캐리어 S06, **0.746640**.
- 2위는 가로 방향 그레이 캐리어 S05, **0.685251**.
- 원본 점수 − 최고 비대응 후보 점수는 **−0.086469**.
- S08의 A/C도 각각 0.741916/0.718085로 비교적 낮은 군에 속했다. 시점·홈 재표현·조명·배경·ROI가 함께 영향을 줄 수 있으며, 이번 결과만으로 실패 원인을 분리하지 않았다. 결과를 본 뒤 ROI나 이미지를 변경하지 않았다.

## 해석과 다음 검증

**확인된 사실:** 이 15개 후보 구성에서 원본을 참조해 생성한 이미지 45장 중 44장이 대응 원본을 1위로 찾았다. 디자인 보존을 의도한 생성 이미지가 DINO 특징 공간에서도 대체로 원본과 연결됐다.

**가능성에 대한 해석:** 촬영 조건을 보충하는 합성 데이터 또는 등록 이미지 보충 후보로 검토할 근거다. 생성기와 특징 모델의 영향은 함께 포함된다.

**아직 확인하지 않은 것:** AI 이미지로 실제 촬영을 대체했을 때의 독립 실제 사진 검색 성능, 학습 데이터 증강 효과, 보지 못한 개체·미등록 캐리어·실제 수취대 일반화, 같은 제품의 서로 다른 실물 구별 능력, 정밀 시점/디자인 보존이다. C가 15/15이고 B가 14/15라는 결과만으로 배경 변경이 시점 문제를 개선했다고 결론 내리지 않는다.

다음 작업은 생성에 사용하지 않은 별도 실제 촬영 사진을 준비하고, 원본만 등록한 경우와 원본+AI 이미지를 등록한 경우를 동일 실제 Query에서 비교하는 것이다. 학습용 효용은 실데이터만 학습한 경우와 실데이터+AI 학습을 별도 독립 실제 Test에서 비교해야 한다. S08의 원인 분리는 별도 고정 프로토콜로 수행한다.

## 실제 검증 결과

- 원본/참조 SHA 대조 15쌍, 현재 Drive 메타데이터 대조 15개.
- 생성 45개 파일 디코딩·SHA 기록, 15개 source ID와 3개 조건의 매핑·수량 확인.
- 저장한 실제224 픽셀과 processor tensor **60/60 완전 일치**.
- 추론 후 동결 입력 파일 SHA 180개 재확인.
- 저장한 임베딩에서 CSV 2개를 다시 계산해 **바이트 동일**.
- 별도 행렬 연산으로 cosine **675개 검산**, 최대 절대차 **{verification['max_absolute_error']:.3e}**.
- 순위·요약 JSON 동일 재계산 통과. 재검산은 추가 모델 추론이 아니다.
- 별도 fixture 단위 테스트는 새로 작성하지 않았다. 실제 입력·수치 검증과 구분한다.

실행 증거: [input-freeze.json](results/input-freeze.json), [execution.json](results/execution.json), [verification.json](results/verification.json), [source-verification.json](source-verification.json), [visual-review.csv](visual-review.csv).

## 원본 / A / B / C 비교 미리보기

아래 미리보기는 표시용으로만 축소했다. 모델에는 위에서 동결한 개별 입력을 사용했다.

{previews}

## 재현 및 보존

이번 작업 전용 경로에 입력·출력을 저장하고 기존 원본 저장소의 미커밋 작업과 프로젝트 소스 참조 파일은 수정하지 않았다. Git에는 코드·선정/생성/검수 기록·CSV/JSON·보고서와 작은 비교 미리보기를 반영한다. 원본/생성 PNG·가중치·임베딩·전체 준비 이미지는 기존 데이터 제외 규칙에 따라 datasets/ai-regeneration-20261022/에 보존한다.

가중치는 기존 로컬 model-cache 경로가 필요하고 새로 다운로드하지 않았다. 현재 입력/캐시를 갖춘 환경에서 아래 검산 명령을 실행할 수 있다.

{fence}sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \\
/Users/junu/Documents/ChatGPT/MyCarrier/selfshot-reid/.venv/bin/python \\
experiments/ai-regeneration-20261022/evaluate.py verify
{fence}

생성 도구의 동일 픽셀 재생산은 보장하지 않는다. 보존한 생성 파일과 임베딩으로 수치 검산이 가능하다. 기존 실행 결과에 재추론을 덮어쓰는 extract는 거부하도록 구현했다.
"""
(HERE/'REPORT.md').write_text(report)
entry=f"""
## 2026-10-22 — 원본 참조 AI 재생성 15×3 및 Frozen DINOv2 평가

**상태: 이미지 생성 45장·AI 시각 검수·실제 CPU 추론 60장·675개 점수 및 CSV 재계산 검증 완료. 실사용 대체 효과/학습 효용/실물 동일성 검증은 미완료.**

- Google Drive의 현재 이미지 조회와 기존 manifest를 대조하고, seed 20261022로 적합 18개 잠정/확정 개체 그룹 중 15개를 선택했다. 기존 확인에 따라 14·15번은 같은 실물 그룹으로 묶었다. 원본 사진 7장·영상 추출 8장, 실물 ID 확인 4개·잠정 11개다. 새로 15개 실물을 확정한 것은 아니다.
- 원본당 A 배경·조명 / B 작은 각도 / C 두 조건 동시 변경을 의도해 총 45회 생성했다. 각도 목표 약30도지만 실제 15–45도 범위 충족은 미측정이다. 전체 재생성을 지시했으나 도구 내부의 픽셀 보존 여부는 검증할 수 없다. 손 제거·새 부품/미관찰 면·반사·미세 문자 재표현 등도 관찰했다.
- 기존 다운로드 원본·crop SHA를 확인하고 현재 Drive ID/이름/크기/수정시각을 대조해 재사용했다. 원격 md5Checksum이 반환되지 않아 신규 원격 바이트 checksum 검증은 미실행이다. 새 다운로드 0장, 점수 기반 선별/재생성 0회, 생성 45장 모두 평가했다.
- 고정 facebook/dinov2-base revision {execution['revision']} 및 기존 가중치를 사용했다. 점수 전 ROI 고정→80% 회색패딩→기존256/224/ImageNet 전처리로 원본15+생성45를 현재 로컬 CPU에서 모두 새로 추론했다. 기존 임베딩 재사용0, 학습/파인튜닝/threshold fitting0회다.
- 원본 Gallery15 기준 대응 원본 Top-1: **A 15/15(100%), B 14/15(93.33%), C 15/15(100%), 전체44/45(97.78%)**. 원본 cosine 평균 A0.871800/B0.894595/C0.850910/전체0.872435. Top-3는45/45다. 실제 실물 정답률·공항 성능·최종 수락률로 해석하지 않는다.
- 유일한 원본1위 실패 S08-B: 부모S08 0.660172/3위, 1위S06 0.746640, 2위S05 0.685251. 원인을 시점/배경/패턴 중 하나로 확정하지 않았다. 점수 후 입력 수정0회다.
- 실제224 tensor60개 완전일치, 입력 파일SHA180개 확인, 저장 임베딩에서CSV2개 바이트 동일 재계산, 별도 행렬 연산675개 검산 최대차 {verification['max_absolute_error']:.3e}. 실제 forward15배치·동결/inference_mode 확인. 검산을 추가 추론/학습으로 세지 않았다.
- 결과: experiments/ai-regeneration-20261022/REPORT.md, results/ CSV·JSON, selection/generation/visual-review 기록 및 비교 미리보기. 기존 실험과 원본 저장소 미커밋 작업은 보존했다.
- 기술적 결정: 기준 모델·독립 실제 평가 우선 원칙 유지. 이번 수치는 원본 참조 합성의 검색 유지 가능성을 보여주는 보조 결과로 사용한다. 합성 데이터의 실제 촬영 대체/등록 보충/학습 효용은 아직 확정하지 않는다.
- 다음 작업(예정): 생성에 쓰지 않은 별도 실제 Query를 확보하고 원본만 등록 vs 원본+AI 등록을 같은 실제 Query에서 비교한다. S08 실패 요인과 실제 시점 변화 검증을 별도 실험으로 분리한다.
"""
(HERE/'PROJECTS_ENTRY.md').write_text(entry)
projects=ROOT/'projects.md'; previous=projects.read_bytes()
if entry.strip() not in previous.decode():
    projects.write_bytes(previous+b'\n'+entry.encode())
assert projects.read_bytes().startswith(previous)
print(json.dumps({'report':str(HERE/'REPORT.md'),'report_lines':len(report.splitlines()),'progress_entry':str(HERE/'PROJECTS_ENTRY.md'),'previous_project_records_preserved':True}))
