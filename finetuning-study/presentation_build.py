#!/usr/bin/env python3
"""Recompute presentation evidence from immutable study CSVs. No model inference."""
import argparse,csv,hashlib,html,json,math,textwrap
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image,ImageOps,ImageDraw,ImageFont

FONT='/System/Library/Fonts/Supplemental/AppleGothic.ttf'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT).get_name(),'axes.unicode_minus':False,'font.size':13,'savefig.facecolor':'white'})
ARM='padded__letterbox224'
IDS=['MC_005_NAVY_SMALL','MC_005_NAVY_LARGE','MC_005_GRAY_SMALL','MC_005_GRAY_LARGE']
SHORT=['NAVY SMALL','NAVY LARGE','GRAY SMALL','GRAY LARGE']

def read_csv(p):
 with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def auc(pos,neg):
 if not len(pos) or not len(neg):raise ValueError('both classes required')
 if not np.isfinite(np.r_[pos,neg]).all():raise ValueError('nonfinite score')
 a=np.asarray(pos)[:,None];b=np.asarray(neg)[None,:]
 return float(np.mean((a>b)+.5*(a==b)))
def roc(pos,neg):
 auc(pos,neg) # validate classes and scores before building the threshold curve
 scores=np.r_[pos,neg];labels=np.r_[np.ones(len(pos),bool),np.zeros(len(neg),bool)]
 thresholds=np.r_[np.inf,np.unique(scores)[::-1]]
 return np.array([np.mean(np.asarray(neg)>=t) for t in thresholds]),np.array([np.mean(np.asarray(pos)>=t) for t in thresholds])
def binary(labels,scores,t=.79):
 if not len(labels) or len(labels)!=len(scores) or not np.isfinite(scores).all():raise ValueError('invalid labels or scores')
 y=np.asarray(labels,bool);p=np.asarray(scores)>=t
 tp=int(np.sum(y&p));fp=int(np.sum(~y&p));fn=int(np.sum(y&~p));tn=int(np.sum(~y&~p))
 return {'TP':tp,'FP':fp,'FN':fn,'TN':tn,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}
def canonical(s):return 'same_test4_test5' if s in ('test4','test5') else s
def savefig(fig,p):
 fig.savefig(p,dpi=180,bbox_inches='tight');plt.close(fig)
 # Palette quantization bounds deck/repository size; labels remain at high pixel resolution.
 with Image.open(p) as im:im.convert('RGB').quantize(colors=256).save(p,optimize=True)
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def write_csv(p,rows):
 with Path(p).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def build(repo):
 repo=Path(repo);study=repo/'finetuning-study';r=study/'results';out=study/'presentation';out.mkdir(exist_ok=True)
 positive=read_csv(r/'positive-pairs.csv');negative=read_csv(r/'real-hard-negatives.csv');ranking=read_csv(r/'closed-set-ranking.csv')
 pp=[x for x in positive if x['arm']==ARM and x['partial_diagnostic']=='False']
 nn=[x for x in negative if x['arm']==ARM]
 pos=np.array([float(x['cosine']) for x in pp]);neg=np.array([float(x['cosine']) for x in nn]);ind=[x for x in nn if x['same_original_photo']=='False']
 nind=np.array([float(x['cosine']) for x in ind]);physical={tuple(sorted([x['physical_a'],x['physical_b']])) for x in nn}
 assert (len(pp),len(nn),len(physical),len(ind))==(21,45,6,41)
 assert abs(auc(pos,neg)-.4804232804232804)<1e-12
 assert abs(auc(pos,nind)-.5121951219512195)<1e-12
 base=[x for x in ranking if x['arm']==ARM and x['design']=='basic4' and x['matching']=='mean']
 assert len(base)==7 and sum(x['correct']=='True' for x in base)==0
 assert Counter(x['prediction'] for x in base)=={'MC_005_GRAY_SMALL':6,'MC_005_NAVY_LARGE':1}
 plan=json.loads((r/'plan.json').read_text());by={x['image_id']:x for x in plan['rows']}
 assert not {x['sha256'] for group in plan['basic_gallery'].values() for x in group}&{x['sha256'] for x in plan['basic_queries']}
 original=read_csv(repo/'dinov2-carrier-baseline/outputs/video_baseline/similarity_results.csv')
 scores=[float(x['similarity']) for x in original]
 old=binary([x['is_same']=='True' for x in original],scores)
 fixed=binary([canonical(x['true_bag_id'])==canonical(x['reference_bag_id']) for x in original],scores)
 assert abs(old['F1']-.8205128205128205)<1e-12 and abs(fixed['F1']-.744186046511628)<1e-12
 figures={}
 fig,ax=plt.subplots(figsize=(11,6));bins=np.linspace(0,1,21)
 for values,label,color in [(pos,'Positive: 21 이미지쌍','#197d9b'),(neg,'Negative: 45 이미지쌍','#ef855b')]:
  ax.hist(values,bins=bins,alpha=.55,label=label,color=color)
  ax.axvline(np.median(values),color=color,ls='--',lw=2,label=f'{label.split(":")[0]} 중앙값 {np.median(values):.6f}')
 ax.set(xlabel='Cosine similarity',ylabel='이미지 쌍 수',title='동일·다른 실물의 유사도가 겹친다')
 ax.legend(fontsize=11);fig.text(.5,.005,'A 기존 실측 재집계 · 4개 실물/동일 제품군 · Positive는 네이비 2개 ID에서만 존재 · 개발 표본',ha='center',fontsize=10)
 savefig(fig,out/'similarity_distribution.png')
 fig,ax=plt.subplots(figsize=(8,7))
 for n,label in [(neg,'전체 음성 45쌍'),(nind,'동일 원본 음성 제외 41쌍')]:
  fpr,tpr=roc(pos,n);assert abs(float(np.trapezoid(tpr,fpr))-auc(pos,n))<1e-12
  ax.plot(fpr,tpr,lw=2,label=f'{label} | AUC {auc(pos,n):.6f}')
 ax.plot([0,1],[0,1],'k--',alpha=.6,label='Random reference: AUC 0.5');ax.legend(fontsize=10)
 ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False Positive Rate (이미지쌍 기준)',ylabel='True Positive Rate',title='Pairwise ROC: 소규모 개발 표본')
 fig.text(.5,.005,'상관된 이미지 쌍의 사후 기술 통계 · 독립 Test AUC/유의성 검증 아님',ha='center',fontsize=10);savefig(fig,out/'roc_curve.png')
 cm=np.zeros((4,4),int)
 for x in base:cm[IDS.index(x['physical_id']),IDS.index(x['prediction'])]+=1
 fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(cm,cmap='OrRd',vmin=0,vmax=max(1,cm.max()))
 for i in range(4):
  for j in range(4):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=24,color='white' if cm[i,j]>2 else '#222')
 ax.set(xticks=range(4),yticks=range(4),xticklabels=SHORT,yticklabels=SHORT,xlabel='예측 실물 ID',ylabel='정답 실물 ID',title='기본 Gallery 4개 · Query 7장 · Top-1 0/7')
 ax.tick_params(axis='x',labelrotation=15);fig.colorbar(im,ax=ax,label='Query 수')
 fig.subplots_adjust(bottom=.27)
 fig.text(.5,.005,'GRAY SMALL로 6장 오인 · 회색 두 ID는 Gallery distractor만 존재(Query 0장)',ha='center',fontsize=10);savefig(fig,out/'confusion_matrix.png')
 comparisons=[]
 fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True)
 expected={x['image_id'] for x in plan['paired_queries']}
 for ax,arm,label in zip(axes,['padded__center224',ARM],['Center crop224','Letterbox224']):
  for offset,method,color in [(-.18,'mean','#197d9b'),(.18,'max','#ef855b')]:
   acc=[]
   for design in ['g1','g2same','g2diverse']:
    rr=[x for x in ranking if (x['arm'],x['design'],x['matching'])==(arm,design,method)]
    assert len(rr)==5 and {x['image_id'] for x in rr}==expected
    correct=sum(x['correct']=='True' for x in rr);acc.append(correct/5*100)
    comparisons.append({'arm':arm,'design':design,'method':method,'correct':correct,'queries':5,'query_ids':';'.join(sorted(expected))})
   bars=ax.bar(np.arange(3)+offset,acc,width=.34,color=color,label='Mean embedding' if method=='mean' else 'Max similarity')
   ax.bar_label(bars,labels=[f'{int(v/20)}/5' for v in acc],padding=4,fontsize=12)
  ax.set(xticks=range(3),xticklabels=['등록 1장','2장: 같은 면 조건','2장: 다른 면 조건'],ylim=(0,110),title=label,ylabel='Top-1 (%)');ax.legend(fontsize=10,loc='upper left')
 fig.suptitle('같은 네이비 2개 ID·같은 Query 5장으로 통제한 비교',fontsize=17)
 fig.text(.5,.005,'같은/다른 면은 작은 실물의 등록 구성 기준 · 큰 실물의 등록 2장은 두 조건에서 동일 · 전체 11조건 중 사전 기준 2조건',ha='center',fontsize=10)
 savefig(fig,out/'gallery_comparison.png');write_csv(out/'gallery_comparison.csv',comparisons)
 top=sorted(nn,key=lambda x:-float(x['cosine']))[:5]
 def sheet(rows,name,positive=False):
  fig,axes=plt.subplots(len(rows),2,figsize=(14,len(rows)*3.2),squeeze=False)
  manifest=[]
  for i,row in enumerate(rows):
   for j,key in enumerate(['a','b']):
    rr=by[row[key]];p=Path(rr['crop_path']);assert p.exists() and sha(p)==rr['crop_sha256']
    with Image.open(p) as image:axes[i,j].imshow(ImageOps.contain(image.convert('RGB'),(650,500)))
    physical_id=rr['physical_id'];axes[i,j].set_title(f'{physical_id}\n{rr["view_label"]} · {rr["image_id"][-10:]}',fontsize=11);axes[i,j].axis('off')
    manifest.append({'case':i+1,'side':key,'image_id':rr['image_id'],'physical_id':physical_id,'crop_path':str(p),'crop_sha256':rr['crop_sha256'],'identity_evidence':rr['identity_evidence'],'cosine':row['cosine']})
   note='동일 실물·낮은 cosine (검색 실패와는 별개)' if positive else '동일 디자인·같은 색·다른 크기 | '+('동일 원본의 두 ROI' if row['same_original_photo']=='True' else '다른 원본 사진')
   axes[i,0].text(0,-.10,f'#{i+1} cosine={float(row["cosine"]):.6f} | {note}',transform=axes[i,0].transAxes,fontsize=11)
  fig.suptitle('Hard Positive: 같은 실물의 낮은 유사도' if positive else 'Hard Negative Top 5: 실제 다른 실물의 높은 유사도',fontsize=19,y=.995)
  fig.tight_layout(rect=(0,.015,1,.98));fig.text(.5,.002,'실물 관계: 사용자 확인 · ROI: AI 검토/사람 최종 승인 0 · A 기존 실측 재집계 · 반복되는 실물 관계를 독립 사례로 세지 않음',ha='center',fontsize=10)
  savefig(fig,out/name);write_csv(out/(Path(name).stem+'-evidence.csv'),manifest)
 sheet(top,'hard_negative_examples.png');sheet(sorted(pp,key=lambda x:float(x['cosine']))[:2],'hard_positive_examples.png',True)
 f1rows=[{'label_version':'original','threshold':.79,**old},{'label_version':'test4_test5_same_physical','threshold':.79,**fixed}];write_csv(out/'f1_correction.csv',f1rows)
 evidence={'date':'2026-10-15','source_arm':ARM,'evidence_class':'A_existing_measurements','operation_this_run':'B_recalculation_no_model_forward',
 'positive_image_pairs':len(pp),'negative_image_pairs':len(nn),'negative_physical_pairs':len(physical),'physical_ids':IDS,'positive_physical_ids':sorted({x['physical_id'] for x in pp}),
 'positive_median':float(np.median(pos)),'negative_median':float(np.median(neg)),'pairwise_auc':auc(pos,neg),'exclude_same_original_negative_auc':auc(pos,nind),'same_original_negative_count':4,
 'gallery_ids':IDS,'query_images':7,'query_physical_ids':2,'correct':0,'confusion_matrix':cm.tolist(),'gallery_query_source_sha_intersection':[],
 'f1_original':old,'f1_label_corrected':fixed,'f1_changed_labels':8,'new_model_inputs_phase_A':0,'new_image_downloads_phase_A':0,
 'historical_model_inputs':322,'historical_tests':99,'human_ROI_accept':0,'independent_final_test_physical_ids':0,
 'source_csv_sha256':{n:sha(r/n) for n in ['positive-pairs.csv','real-hard-negatives.csv','closed-set-ranking.csv','open-set-transfer.csv']}}
 dump(out/'recalculated-results.json',evidence)
 results=f'''# MyCarrier 중간발표 핵심 결과

2026-10-15 · A=기존 검증 실측, B=이번 추가 계산/실행, C=가설, D=미검증.

## 연구 목적

사전학습 Frozen DINOv2가 외형이 유사한 실제 캐리어를 구별하는지 평가하고, Metric Learning 후속 비교의 근거와 남은 조건을 분리한다.

## 데이터·프로토콜

기본 05 제품군 **4개 사용자 확인 실물 / RGB ROI12개 / Gallery4개 ID / Query7장(2개 ID)**. Positive21이미지쌍은 네이비2개 ID에서만 존재하고 Negative45이미지쌍은4개 ID/6개 실물 관계다. 촬영 세션 독립성 미확인·ROI 사람 최종 승인0·독립 final Test0이다. 322는 기존 전처리별 모델 입력 수이며 실물 수가 아니다.

모델 facebook/dinov2-base revision f9e44c814b77203eaa57a6bdbbd535f21ede1415, Frozen CLS768 L2/cosine. 기준 padded letterbox224. threshold를 이 pairwise 분석에서 새로 고르지 않았다.

## A 기존 실측을 B 이번에 재검증한 수치

| 항목 | 직접 재계산 |
|---|---:|
| Top-1 | 0/7 |
| Positive/Negative 이미지쌍 | 21 / 45 |
| Negative 실물 관계 | 6 |
| Positive 중앙값 | {np.median(pos):.6f} |
| Negative 중앙값 | {np.median(neg):.6f} |
| 개발 표본 Pairwise ROC-AUC | {auc(pos,neg):.6f} |
| 동일 원본 음성4쌍 제외 AUC | {auc(pos,nind):.6f} |
| GRAY_SMALL 오인 | 6/7 |

원본 CSV·필터·SHA·재계산은 recalculated-results.json과 build.py로 추적한다. 독립 Test-AUC나 통계적 유의성으로 해석하지 않는다.

## 실패 사례·조건 통제

실제 다른 네이비 SMALL↔LARGE의 최고 cosine **{float(top[0]['cosine']):.6f}**. 동일 디자인·색상에서 크기만 다르다는 사용자 확인이 있다. Resize가 절대 크기를 약화시키거나 촬영 거리/각도가 크기를 모호하게 만들 수 있다는 설명은 **C 가설**이다. 원인으로 입증하지 않았으며 파인튜닝만으로 해결된다는 보장도 없다.

동일 실물 네이비 SMALL의 다른 사진에서는 cosine **{min(pos):.6f}**도 관찰했다. 낮은 cosine 자체가 항상 검색 실패를 뜻하지는 않는다. 같은 네이비2ID·Query5개 통제에서 letterbox Mean의 등록1/2같은면/2다른면은3/5·2/5·3/5다. 등록 수만 늘려 일관된 개선을 입증하지 못했다. 다른 Query 모집단의0/7과 직접 개선율로 비교하지 않는다.

## 라벨 정정

과거 고정 점수·threshold0.79에서 F1 **{old['F1']:.6f} → {fixed['F1']:.6f}**. test4/test5가 같은 실물이어서 음성8행을 양성으로 바로잡은 결과다. 모델이 새로 나빠진 것이 아니며 모델/점수/threshold는 그대로다. 남은 과거 영상 그룹의 실물 관계까지 전부 검증됐다고 주장하지 않는다.

## 결론과 다음 연구

Frozen DINOv2는 유사 캐리어가 포함된 **이 소규모 개발 표본**에서 특징 유사도를 충분히 분리하지 못하는 사례를 보였다. 유사 실물·독립 촬영 자료의 평가를 확대하고, 충분한 별도 학습 자료와 고정 평가 조건을 확보한 뒤 Metric Learning 파인튜닝의 효과를 비교할 근거가 된다. **파인튜닝 필수성·개선 효과는 D 미검증**이며 기존 결론C(판단 근거 부족)를 유지한다.

Phase B는 DATASET_COMPARISON.md에 별도 기록한다. 추가 데이터 실패 여부와 무관하게 위 Phase A 발표 결과는 완성됐다.
'''
 (out/'PRESENTATION_RESULTS.md').write_text(results)
 (out/'EXPERIMENT_LIMITATIONS.md').write_text('''# 발표에서 반드시 함께 설명할 한계

- 4실물은 같은05제품군이다. Positive21쌍은 네이비2개ID에만 있고 그레이는 각1뷰라 균형 잡힌 네 개체 실험이 아니다.
- 이미지12개, 이미지쌍66개, 실물4개, 음성 실물관계6개, 모델입력322개는 서로 다른 단위다. 이미지 쌍은 상관되어 독립66표본으로 CI/p-value를 계산하지 않는다.
- 촬영 세션 독립성 미확인, 사람 ROI 최종승인0. 같은 원본의 음성4쌍이 있으며 이들을 제외한AUC도 함께 보고한다. Gallery/Query 동일 원본 SHA 교집합은0이지만 촬영 조건 공유를 해소한 것은 아니다.
- 이 자료는 이미 여러 진단에 사용한 development 데이터다. 전처리·등록·threshold 선택에 사용하면 같은 자료를 untouched final Test로 재사용할 수 없다. 독립 train/final Test 확보0이다.
- 기본4Gallery/7Query와 등록 비교2Gallery/5Query는 모집단이 달라 직접 개선율로 비교하지 않는다. gray 두ID는 기본에서Query0이다.
- 높은 negative cosine, 낮은 positive cosine과 실제 검색 실패는 구분한다. 규모·시점·색·배경·ROI 원인을 독립적으로 분리하지 못했다.
- F1 정정은 고정 점수의 정답 라벨 감사다. 새로운 추론·merged Gallery 재평가·학습 효과가 아니며 나머지 과거 그룹의 정답을 모두 검증한 것은 아니다.
- 크기정보 감소·배경 민감도는 후속 가설이다. 파인튜닝이 문제를 해결한다거나 운영 threshold가 검증됐다는 주장은 하지 않는다.
- ABO item_id는 상품 ID이며 개별 소유 실물ID가 아니다. CO3D sequence_id와 탐지 클래스도 physical_id로 자동 승격하지 않는다.
''')
 if not (out/'DATASET_COMPARISON.md').exists():(out/'DATASET_COMPARISON.md').write_text('# 추가 데이터셋 비교\n\nPhase A 완료. Phase B의 현재 접근·권한·상품/실물ID 구분은 조사 중이다. 새 이미지 다운로드0/새 모델추론0.\n')
 if not (out/'EXECUTION_SUMMARY.md').exists():(out/'EXECUTION_SUMMARY.md').write_text('# 실행 요약\n\nPhase A 원본 CSV 재계산·필수 그래프 생성 완료. 기존실측 재사용/신규 모델입력0. Phase B·PPTX·최종 검증·Git 반영은 진행 중.\n')
 (out/'PRESENTATION_SCRIPT.md').write_text('''# 발표 원고 및 예상 질문

## 1분 프로젝트 소개

안녕하세요. MyCarrier는 사용자가 등록한 캐리어와 수하물 수취대 영상 속 캐리어를 연결하는 재식별 프로젝트입니다. 먼저 사전학습 DINOv2를 동결한 상태에서 특징을 추출하고 cosine similarity로 비교했습니다. 연구 질문은 같은 제품처럼 보이는 실제 다른 캐리어까지 구별할 수 있는가입니다. 이번에는 좋은 수치를 만드는 것보다 실물 정답과 평가 조건을 확인하고 실패를 분석하는 데 집중했습니다.

## 2~3분 실험 설명·결과

기본 실험은 같은05제품군의 사용자 확인 실물4개입니다. Gallery는4개ID이지만 Query7장은 네이비 작은/큰 두 실물에서만 나옵니다. 회색 두 실물은 방해 후보로만 들어갑니다. 이 구성의Top1은0/7이었고7장 중6장이GRAY_SMALL로 검색됐습니다. 이 수치는 공항의 일반 정확도가 아니라 작은 개발 표본의 관찰입니다.

동일 실물Positive21이미지쌍과 다른 실물Negative45이미지쌍을 비교했습니다. 중앙값은 각각0.5853과0.6176이고 개발 표본의Pairwise AUC는0.4804입니다. 동일 원본 사진의 음성4쌍을 제외하면0.5122입니다. 66이미지쌍이 독립66실물을 뜻하지 않으며 Positive는네이비2ID에서만 존재합니다.

대표 사례는 같은 디자인·색상에 크기가 다른 네이비 두 실물입니다. 최고 cosine이0.8642였습니다. 반대로 같은 작은 네이비의 다른 사진에서는0.4077도 관찰했습니다. 크기정보나 시점이 영향을 줬을 가능성은 있으나 원인으로 입증하지 않았습니다. 동일Query5장으로 등록 구성을 통제했을 때letterbox Mean은등록1장3/5,같은면2장2/5,다른면2장3/5여서 단순 등록 수 증가만으로 일관된 개선은 없었습니다.

과거F1도 정정했습니다. test4와test5가 같은실물임을 확인해 기존 음성8행을양성으로 바꿨습니다. 같은점수와threshold0.79에서F1은0.8205에서0.7442가 됐습니다. 모델이 새로 나빠진 것이 아니라 정답 라벨이 달라진 것입니다. Physical ID의 정확성이 평가에 중요하다는 사례입니다.

## 결론·향후 계획

현재 소규모 개발 표본에서는Frozen DINOv2의 유사실물 구별이 충분하지 않은 사례를 확인했습니다. 이는 평가자료를 확대하고Metric Learning 파인튜닝을 후속 비교할 근거입니다. 다만 파인튜닝이 효과적이라는 결과는 아직 없습니다. 다른날·배경·거리에서촬영한 유사한 별개실물과 독립train/validation/final Test를 먼저 확보해 비교하겠습니다.

## 교수님 예상 질문과 답변

- **DINOv2가 안 된다고 결론 내릴 수 있나요?** 이 모델 전체가 아니라 이4개실물·촬영·ROI 구성의실패입니다. 일반화할 수 없습니다.
- **AUC가0.5보다 낮으면 점수를 뒤집으면 되나요?** 여러시점·불균형·상관쌍이 얽힌작은표본입니다. 결과를보고방향을뒤집어독립성능이라고할수없고새자료에서검증해야합니다.
- **파인튜닝하면 해결되나요?** 아직검증하지않았습니다. 독립학습자료와고정평가프로토콜이필요하고,사진에식별단서가없으면학습만으로복원할수없습니다.
- **크기만 다른데 왜 구별이 어렵나요?** Resize와촬영거리로절대크기단서가약해질수있다는가설입니다. 현재원인으로입증한것은아닙니다.
- **322개를 평가했는데 왜 표본이 작나요?** 322는전처리별모델입력수입니다. 독립실물수와다릅니다.
- **왜F1이떨어졌나요?** 고정점수에서test4/test5동일실물라벨을정정해양성8쌍이추가됐기때문입니다. 모델변경이아닙니다.
- **추가공개데이터는같은실물정답이있나요?** 상품ID·시퀀스ID·탐지클래스를실물ID로간주하지않습니다. DATASET_COMPARISON의현재확인범위만설명합니다.
''')
 figures=['similarity_distribution.png','roc_curve.png','confusion_matrix.png','gallery_comparison.png','hard_negative_examples.png','hard_positive_examples.png']
 cards=[('Top-1','0 / 7','Gallery 4 ID · Query 2 ID'),('Pairwise AUC',f'{auc(pos,neg):.4f}','Positive21 / Negative45'),('중복원본 음성 제외',f'{auc(pos,nind):.4f}','음성41쌍'),('라벨 정정 F1','0.8205 → 0.7442','같은점수·threshold0.79')]
 sections=''.join('<section><h2>'+html.escape(Path(n).stem.replace('_',' '))+'</h2><a href="'+n+'"><img src="'+n+'"></a><p>A 기존 실측 · B 이번 CSV 재집계. 이미지 쌍과 실물 수를 구분합니다.</p></section>' for n in figures)
 cards_html=''.join('<article><small>'+a+'</small><strong>'+b+'</strong><span>'+c+'</span></article>' for a,b,c in cards)
 links=''.join('<a href="'+n+'">'+n+'</a>' for n in ['PRESENTATION_RESULTS.md','PRESENTATION_SCRIPT.md','DATASET_COMPARISON.md','EXPERIMENT_LIMITATIONS.md','EXECUTION_SUMMARY.md','recalculated-results.json'])
 (out/'index.html').write_text('''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MyCarrier 중간발표</title><style>body{margin:0;background:#f3f5f8;color:#182636;font:17px/1.7 system-ui,-apple-system,sans-serif}main{max-width:1160px;margin:auto;padding:40px 24px}header{border-top:5px solid #197d9b}h1{font-size:38px;line-height:1.3}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}article,section{background:white;border-radius:12px;padding:24px;margin:20px 0}article strong{display:block;font-size:30px;color:#155f78}article span,small{display:block;font-size:14px}img{width:100%;height:auto}a{color:#155f78}nav a{display:inline-block;margin:5px 18px 5px 0}.note{border-left:5px solid #ef855b;padding:16px;background:#fff1e8}@media(max-width:800px){.cards{grid-template-columns:1fr 1fr}h1{font-size:29px}}</style><main><header><p>중앙대학교 소프트웨어학부 캡스톤디자인 · 2026-10-15</p><h1>비슷한 캐리어를<br>Frozen DINOv2는 구별할 수 있는가?</h1><p>유사 실물4개의 소규모 개발자료에서 관찰한 실패와 다음 검증 조건</p></header>'''+
 '<div class="cards">'+cards_html+'</div><div class="note"><b>발표 핵심:</b> 현재 개발 표본에서 유사도 분리 실패를 관찰했습니다. 파인튜닝의 필요성·개선 효과를 입증한 것은 아닙니다. 66이미지쌍·4실물·322모델입력은 서로 다른 수량입니다.</div>'+sections+
 '<section><h2>발표에서 그대로 사용할 결론</h2><p>Frozen DINOv2는 유사 캐리어가 포함된 소규모 개발 데이터에서 특징 유사도를 충분히 분리하지 못하는 사례를 보였습니다.</p><p>유사 실물과 독립 촬영 자료의 평가를 확대하고, Metric Learning 기반 파인튜닝의 효과를 후속 연구에서 검증하고자 합니다.</p><p>크기정보 감소·배경·시점 영향은 가설이며, 실제 학습 효과와 공항 성능은 아직 검증하지 않았습니다.</p></section><section id="additional"><h2>추가 데이터 실험</h2><p>Phase A 필수 결과 완성. Phase B 현재 상태는 DATASET_COMPARISON.md 및 EXECUTION_SUMMARY.md에서 확인할 수 있습니다. 새 모델입력0을 초기값으로 기록하며 실제 실행 시만 갱신합니다.</p></section><nav>'+links+'</nav></main></html>')
 dump(out/'phase-a-manifest.json',{'status':'phase_A_complete','figures':{n:{'sha256':sha(out/n),'bytes':(out/n).stat().st_size,'evidence_class':'A','source_arm':ARM if n!='gallery_comparison.png' else 'padded center vs letterbox; identical paired5Queries'} for n in figures},'required_report_written':True,'new_model_inputs':0,'new_download_images':0})
 print(json.dumps(evidence,ensure_ascii=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);build(p.parse_args().repo)
