"""Generate reports/plots from measured embeddings, never fit on transfer."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import numpy as np
import study as s


def markdown(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
        *['| '+' | '.join(str(v).replace('|','/') for v in r)+' |' for r in rows]])


def run(args):
    result=args.result_dir;out=s.HERE;f=s.read(result/'plan.json')
    rows=lambda name:s.d.rows_csv(result/name)
    metric=rows('closed-set-metrics.csv');rank=rows('closed-set-ranking.csv');watch=rows('open-set-transfer.csv')
    neg=rows('real-hard-negatives.csv');pos=rows('positive-pairs.csv');co=rows('CO3D-background-sensitivity.csv')
    archive=rows('archival-cross-recording.csv');legacy=s.read(result/'legacy-audit.json');execution=s.read(result/'execution.json')
    views=rows('input-views.csv');vectors=dict(np.load(args.data_root/'features.npz'));arms,_=s.arm_embeddings(f,views,vectors)
    paired=[];ties=[];individual=[];confusion=[]
    def compare(arm_a,design_a,method_a,arm_b,design_b,method_b,label):
        aa={r['image_id']:r['correct']=='True' for r in rank if (r['arm'],r['design'],r['matching'])==(arm_a,design_a,method_a)}
        bb={r['image_id']:r['correct']=='True' for r in rank if (r['arm'],r['design'],r['matching'])==(arm_b,design_b,method_b)}
        if set(aa)!=set(bb):raise ValueError('paired Query mismatch')
        paired.append({'comparison':label,'arm_A':arm_a,'design_A':design_a,'method_A':method_a,
            'arm_B':arm_b,'design_B':design_b,'method_B':method_b,'same_Query_count':len(aa),
            'correct_A':sum(aa.values()),'correct_B':sum(bb.values()),
            'improved':sum(not aa[k] and bb[k] for k in aa),'worsened':sum(aa[k] and not bb[k] for k in aa),
            'unchanged':sum(aa[k]==bb[k] for k in aa)})
    for arm,emb in arms.items():
        for method in ('mean','max'):
            for design in ('g2same','g2diverse'):compare(arm,'g1',method,arm,design,method,'registration')
        compare(arm,'g1','mean',arm,'matched4','mean','add gray distractors, same Query and navy Gallery')
        for design in ('g1','g2same','g2diverse'):compare(arm,design,'mean',arm,design,'max','matching')
        for n in (1,2):
            cg=f['watch_cal_gallery'][:n];tg=f['watch_transfer_gallery'][:n]
            def scores(qq,gg):
                p=s.e.unit(np.stack([emb[g['image_id']] for g in gg]).mean(axis=0))
                return [float(s.e.unit(emb[q['image_id']])@p) for q in qq]
            cs=scores(f['watch_cal_queries'],cg);cl=[r['physical_id']==cg[0]['physical_id'] for r in f['watch_cal_queries']]
            chosen,curve,_=s.fit_threshold(cl,cs)
            ts=scores(f['watch_transfer_queries'],tg);tl=[r['physical_id']==tg[0]['physical_id'] for r in f['watch_transfer_queries']]
            for c in curve:
                if c['F1']!=chosen['F1']:continue
                ties.append({'arm':arm,'Gallery_count':n,'threshold':c['threshold'],'calibration_F1':c['F1'],
                    **s.binary_metrics(tl,ts,c['threshold']),'selected_by_original_rule':c['threshold']==chosen['threshold'],
                    'scope':'ALL calibration-optimal candidates, no transfer selection'})
            for split,qq,ss,ll in [('calibration',f['watch_cal_queries'],cs,cl),('transfer',f['watch_transfer_queries'],ts,tl)]:
                for q,score,label in zip(qq,ss,ll):individual.append({'arm':arm,'Gallery_count':n,'split':split,
                    'image_id':q['image_id'],'physical_id':q['physical_id'],'source_sha256':q['sha256'],
                    'known':label,'score':score,'threshold':chosen['threshold'],'accepted':score>=chosen['threshold']})
    for arm in arms:
        compare('padded__letterbox224','basic4','mean',arm,'basic4','mean','preprocessing, same basic4 Query')
    cc=Counter((r['arm'],r['design'],r['matching'],r['physical_id'],r['prediction']) for r in rank)
    confusion=[dict(zip(('arm','design','method','truth','prediction','count'),(*k,v))) for k,v in sorted(cc.items())]
    s.table(result/'paired-changes.csv',paired);s.table(result/'calibration-optimal-transfer-sensitivity.csv',ties)
    s.table(result/'watch-query-scores.csv',individual);s.table(result/'confusion.csv',confusion)
    primary='padded__letterbox224';nn=[r for r in neg if r['arm']==primary];pp=[r for r in pos if r['arm']==primary]
    nn.sort(key=lambda r:-float(r['cosine']));pp.sort(key=lambda r:float(r['cosine']))
    by={r['image_id']:r for r in f['rows']};boards=args.data_root/'contact-sheets';boards.mkdir(parents=True,exist_ok=True)
    for name,rr in [('real-negative',nn[:10]),('positive',pp[:10])]:
        s.e.boards(boards,name,[(r['a'],r['b'],f"{name} cosine={float(r['cosine']):.6f}; development diagnostic") for r in rr],by)
    def write(name,text):(out/name).write_text(text.strip()+'\n',encoding='utf-8')
    caveat='모든 새 비교는 이미 검토한 development 자료다. ROI human accept 0, 나머지17개 폴더 identity pending이다. 실제 공항 성능·독립 final Test·파인튜닝 개선을 검증하지 않았다.'
    write('DATASET_AUDIT.md',f'''# 데이터 자산 감사

2026-10-15. {caveat}

| 자산 | 실제 확보/확인 | 이번 사용과 한계 |
| --- | --- | --- |
| Drive 자체 촬영 | 원본 JPG75, ROI84, 후보22, 사용자 확정5/pending17 | SHA·디코딩75/75; AI ready12(네이비S6/L4·그레이S1/L1), 블랙 partial6 진단 |
| 05 그레이 | 네 장 모두 같은 작은/큰 한 쌍이라는 사용자 답변 | 네이비와 다른 실물; 품질 통과로 확대 해석하지 않음 |
| 14/15 | 같은 실물 사용자 확인 | 합친 하나의 ID; 음성·unknown 분리 금지 |
| 과거 회전 자료 | 영상11개, 명목10개 라벨, 기존 Query40·CSV400행 | 영상/Query는 iCloud placeholder; 새 원본영상 추론 없음. Gallery30은 기존 Drive와 SHA 일치 복구 |
| 별도 촬영 test6-1 | 실제5 JPG, 493,035 bytes, 디코딩/SHA 확인 | 과거 보고서에 두 영상 동일 실물 확인 기록. 하나의 Query 영상, 다른 폴더 distinctness pending |
| CO3D | 승인후보14seq×13=182 RGB/mask + focus추가6pair; physical 승인0 | 같은 ROI RGB/Mask9pair만 민감도 진단. raw 파일 전체 재수집 없음 |
| 합성 후보4 | 지정 ZIP 없음, 원본-합성 매핑 없음 | 실험 미실행; 실물/성공 표본으로 대체하지 않음 |
| 중고거래 | 사용 가능 이미지0/실물 관계0 | 기존 접근·권리 조사 재사용; 새 수집 없음 |

원본 SHA는 results/source-verification.csv, 과거-Drive 매핑33개는 legacy-drive-bridge.csv와 evidence/upload-plan.json이다. 원래 업로드 계획 SHA는 해당 evidence에 기록했다. 33개 모두 실제 원본 SHA와 맞았다. 기존 test4/test5의6장 연결은14/15와 같아서 과거 점수의8개 음성 라벨이 실제로 양성이다. 점수를 변경하지 않은 재분류일 뿐, 미확인 나머지 그룹까지 정답을 확정한 재평가는 아니다.

자체 촬영5개 ID 중 기본 retrieval Gallery4/Query2 ID, black partial 진단1이다. 세션 독립성이 확인된 self-shot 주평가 개체0. archived test6 관계는 별도 증거로 분리하며 새 확정ID에 합산하지 않는다. confirmed5개 중 다중뷰 train·calibration·미사용 final Test를 동시에 확보할 수 없고, 남는 grayLarge1장은 graySmall calibration과 원본 SHA도 같다.

기존 CO3D 공식 release co3dv2_231130의 metadata ZIP26,545,940 bytes를 이번 검증에서 SHA로 다시 확인했다. Phase1 기대값과 같은3e4d31bf46ff1458600a8a598855b959dbdc29dc91ccc5879996ced6973c330c이며, 기존 감사의742시퀀스/136,667프레임과 중앙 디렉터리 캐시7개를 확인했다. 새 서버 다운로드나 프레임 전체 품질 승인을 뜻하지 않는다. results/CO3D-metadata-verification.json에 분리했다.

환경은 로컬 macOS Apple M1 Max/32GiB이며 클라우드 GPU가 아니다. 추론 전 잔여 약6.58GiB/예약2GiB, 새 외부 모델·데이터 다운로드0. MPS 실제 사용. managed worktree 데이터는 로컬에만 있고 외부 백업·다른 호스트 복원은 검증하지 않았다. 원본75장과 기존 모델은 기존 asset-root를 읽기 전용으로 재사용했다. Git만으로 이미지나 임베딩은 복원되지 않는다.
''')
    mb=[[r['arm'],r['design'],r['method'],r['Query'],f"{float(r['top1'])*100:.1f}",f"{float(r['top3'])*100:.1f}",f"{float(r['mean_margin']):.4f}"] for r in metric]
    wb=[[r['arm'],r['Gallery_count'],f"{float(r['chosen_threshold']):.6f}",r['TP'],r['FP'],r['FN'],r['TN'],f"{float(r['F1']):.3f}",f"{float(r['FMR']):.3f}",f"{float(r['FNMR']):.3f}"] for r in watch]
    ab=[]
    for mode in ('center','letterbox'):
        rr=[r for r in archive if r['processor']==mode];values=[float(r['positive_cosine']) for r in rr]
        ab.append([mode,len(rr),sum(r['nominal_rank']=='1' for r in rr),f'{min(values):.6f}–{max(values):.6f}',sum(r['historical_0_79_exceeded']=='True' for r in rr)])
    write('BASELINE_RESULTS.md',f'''# 동결 DINOv2 실제 측정 결과

{caveat}

실행 모델 facebook/dinov2-base, revision {execution['revision']}, weights SHA {execution['weights_sha256']}. 322개 입력/768D, {execution['device']}, frozen/eval/inference mode, optimizer0. 모델 로드+배치 특징/체크포인트 단계 {execution['elapsed_seconds']:.3f}초(원본 읽기·변환 시간 제외). 기존 processor와36개 tensor 완전 일치, 기존 letterbox18개 embedding 최대차0. 전체88개 비교를 아래에 빠짐없이 보고한다. 이 반복 결과88개는 독립 표본88개가 아니다.

basic4는4 Gallery ID·7Query(네이비S4/L3); matched4는 같은4Gallery에 paired Query5개; g1/g2는네이비2Gallery ID·동일Query5개다. Top3는2개 Gallery에서는 항상1이므로 판별력이 없다. per-ID/per-view는 CSV의 JSON 열과 confusion.csv를 참고한다.

고정5Query는 전부 현재 AI 시점 라벨상 상단이다. 기본7Query도 상단5/측면2이며 사람의 시점 승인은 아직 없다. 정면·후면을 포함한 보편적 시점 성능이나 자연 촬영의 전체 분포를 검증한 것이 아니다. 각 조건의 실물·시점 분모를 유지해 해석해야 한다.

{markdown(['arm','design','match','Q','Top1%','Top3%','mean margin'],mb)}

## Open-set: calibration만으로 threshold 결정

calibration known4/unknown1 Query(각1physical); transfer known4/unknown3(각1physical). physical/source 교집합0. black partial과그레이에서 정한 threshold를네이비에 고정했다. FMR=FP/(FP+TN), FNMR=FN/(FN+TP); watch-one knownness 과제라 accepted known은 해당 단일 Gallery ID다. 상관된3 unknown Query를3개 독립 실물로 계산하지 않는다. Precision/recall/rejection은 open-set-transfer.csv에 있다.

{markdown(['arm','G','threshold','TP','FP','FN','TN','F1','FMR','FNMR'],wb)}

## 별도 촬영 추가 실험

{markdown(['processor','Q','nominal rank1','positive cosine range','>=old .79'],ab)}

Gallery30장을 SHA로 복구하고 과거4/5를 합친 명목9그룹이다. 두 처리 모두5/5 nominal rank1이지만, 서로 다른 실물이라는 나머지 관계가 미확인이라 **독립 physical-ID 정확도5/5가 아니다**. 한 영상5프레임이다. center 결과는 과거0.540–0.647과 일치하며0.79 수용0/5다. 새 threshold는 고르지 않았다.

## 과거 라벨 오류 감사

400개 기존 점수를 고정한 채8개 음성→양성을 재분류했다. 과거 threshold.79의 F1 {legacy['old_reference_0_79']['F1']:.6f}→{legacy['relabelled_reference_0_79']['F1']:.6f}, TP/FP/FN/TN=32/6/8/354→32/6/16/346. 예전 Top1 40/40은 명목라벨 또는 동일실물 투영 결과이며10개 독립실물의 증명이 아니다. old threshold 재최적화·merged prototype 새평가·open-set 운영성능과 구분한다.
''')
    nt=[[i+1,r['physical_a'],r['physical_b'],f"{float(r['cosine']):.6f}",r['condition'],r['same_original_photo']] for i,r in enumerate(nn[:10])]
    pt=[[i+1,r['physical_id'],f"{float(r['cosine']):.6f}",r['partial_diagnostic'],r['a'],r['b']] for i,r in enumerate(pp[:10])]
    write('HARD_NEGATIVE_ANALYSIS.md',f'''# 실제 Hard Negative와 합성 후보

{caveat}

실제 기본RGB12개·확정4실물에서45개 이미지쌍/6개 실물관계를 조사했다. 11조건에서495 cosine을 측정했으나 실물쌍495개가 아니다. 같은 디자인/같은 색 다른 크기 및 같은 디자인 다른 색 관계는 사용자가 확인한05 family에서만 사용했다. below는 padded letterbox 전체45개 중 Top10이다. 같은 원본 동시물체 쌍은 표시한다. query별 검색 순위·최고오답·margin은 closed-set-ranking.csv에 있으며, margin=정답−최고오답이다. threshold초과는 calibration watch G1 참고값일 뿐 이 pairwise mining의 운영오탐 판정이 아니다.

{markdown(['rank','physical A','physical B','cosine','condition','same source'],nt)}

동일실물 낮은 cosine10쌍(낮은 점수만으로 검색 실패라 단정하지 않음):

{markdown(['rank','physical','cosine','partial diagnostic','image A','image B'],pt)}

자료는 real-hard-negatives.csv, positive-pairs.csv. Contact Sheet는 Git 제외 datasets/finetuning-study/contact-sheets/{{real-negative,positive}}-{{1,2}}.jpg. 부분관찰 black은 primary negative에 넣지 않았다. 미확인17개·14/15동일실물은 다른실물 음성으로 넣지 않았다.

합성 B: 지정ZIP 실재0, 4개이미지/출처 매핑0으로 **미실행**. controlled low-res/밝기/가림은 실제 사진을 변환한 민감도 분석이며 생성형 후보4개를 대신하지 않는다. ZIP 복원 시 원본 SHA·생성 파라미터·원본-합성 대응을 기록하고 같은encoder/processor로 보조 점수·순위·margin·고정 calibration threshold 비교만 실행한다. 실제 독립개체 정확도나 학습 필요성 결론에 합산하지 않는다.
''')
    retention=[float(r['target_rect_retained']) for r in views if r['kind']=='center']
    query_co=[r for r in co if r['role']=='Query']
    err=Counter(r['prediction'] for r in rank if r['arm']==primary and r['design']=='basic4')
    write('ERROR_ANALYSIS.md',f'''# 오류 원인과 후속 진단

기본 letterbox Top1 0/7 중 예측 {dict(err)}. 색/크기·시점에 따른 feature 혼동은 실제 관찰이다. 그러나 ROI 인간 승인0, 제한된배경/세션, 유사제품군만으로 모델 전체 문제나 학습필요성을 단정할 수 없다.

1. Crop: center224가 AI bbox 사각형 면적의 {min(retention)*100:.1f}–{max(retention)*100:.1f}%만 보존했다(36조건). 물체의 의미상 완전성 측정이 아니라 bbox기하이다. letterbox는사각형100%지만 padding/배경이 남는다. 기본4ID에서는 paddedcenter0/7→paddedletterbox0/7, tightletterbox1/7로 단순crop만으로 해결 입증 실패.
2. 회전: 현재18개의 nativeROI는 모두세로라 long_axis_CW는letterbox와 동일했다. C4는4회추론/평균의 비용이 추가되고 basic4는여전히0/7이다. 회전불변성을 운영상 확보했다는 의미가 아니다.
3. 등록구성: 고정5Query에서 paddedletterbox G1mean3/5, G2same2/5, G2diverse3/5. paddedC4는2/5→2/5→4/5이나 basic4는0/7. 가장 높은 개발 수치를 채택한 final성능으로 보고하지 않는다. 실제 paired 개선·악화는 paired-changes.csv에88개 등록/매칭/후보수 비교와11개 전처리 비교로 전부 보존했다.
4. 후보수: 같은네이비Gallery·같은5Query의g1과matched4를 비교해 그레이 distractor 영향과 입력전처리를 분리했다. Gallery조합6개 전부×11조건=66개는gallery-sensitivity.csv. 어느한조합의100%를일반성능으로 쓰지 않는다.
5. controlled stress: 저해상도56·밝기.65·가림10% 모두 같은원본의 변환이다. 가림G1 5/5처럼 좋아진 조건도 사후선택하지 않는다. 배경/특정부위feature 민감성의 후속 가설이며 자연촬영 강건성의 증거가 아니다.
6. CO3D:9sameROI RGB↔Mask cosine {min(float(r['same_frame_RGB_mask_cosine']) for r in co):.3f}–{max(float(r['same_frame_RGB_mask_cosine']) for r in co):.3f}. Query6개중RGB와Mask gallery cosine의대소가바뀌는경우가있다. frame49는RGB0.842→Mask0.726. mask정확성/실물pending,단일시퀀스라정답검색개선율을계산하지않았다. poseproxy와점수는CSV에있고독립원인회귀/유의성은주장하지않는다.
7. 라벨: 과거test4/5음성8행은확정동일실물이었다. 기존F1.82는수정라벨에서.744인점수감사이며학습효과가아니다.
8. threshold: calibrationF1=1이어도transfer에FP/FN발생. 추가진단은FOLLOWUP_PROTOCOL.md대로calibration동률최적후보를전부비교했다. calibration-optimal-transfer-sensitivity.csv에범위를보존하며transfer최선threshold는선정하지않았다.

실제이미지인간검수·새독립세션·확정유사실물관계를우선확보해야배경/본체식별/학습문제를분리할수있다. 이미지pair나프레임을독립표본으로둔좁은CI·p-value는보고하지않았다.
''')
    write('FINETUNING_ASSESSMENT.md','''# 파인튜닝 필요성 평가

**C: 판단 근거 부족.** 동결 모델의 실제 실패는 확인했지만 파인튜닝 필요성/개선 가능성의 검증과는 다르다. 조건부 파인튜닝은 실행하지 않았다(optimizer0).

원본/개선 baseline을 같은 development Query에서 비교해 전처리·다른면등록이 일부 바꾸는 것을 확인했다. 그러나 basic4 대부분0/7이고 2ID 고정5Query의 개선은 조건에 민감하다. 충분한 독립 평가에서 남는 본체식별 오류라는 전제가 아직 입증되지 않아 A/B를 선택할 수 없다.

학습 gate: 확정5실물은모두이미본개발자료, 독립다중뷰train0/untouchedfinalTest0, CO3Dhumanphysical0, synthetic실제자산0, 공식서비스허용FP/FN미정. 남는grayLarge1장도calibrationgraySmall과같은원본이다. 미확인17개나archivedtest6nominal그룹을새train정답으로편입하면관계오류/누출을감추게된다. 이부족은 training-gate.json/plan.json/sourceSHA로 재현된다.

충분한 데이터 확보 뒤에는 backbone동결·metric head/작은일부층조정 등 후보를 label수·메모리·baseline실패유형에 맞춰 선정하고 사전에 고정한다. 지금 특정 loss·epoch·학습률을 최선으로 지정하지 않는다. train물리ID와validation/finalTest를분리하고 같은 source/video/session을교차배정하지않는다. hardnegative를개발/학습에채굴한뒤동일Test를독립평가로재사용하지않는다.

실물ID부터 추가검수 → 독립사진/동영상 확보 → crop승인 → calibration으로설정고정 → 새finalTest비교 순서다. 기준을만족하면A, 독립환경에서중요오류가남고전처리로설명되지않으면B의제한학습파일럿, 여전히부족하면C유지다.
''')
    samples=[(n,1-.05**(1/n)) for n in (10,50,100,299)]
    write('FINAL_DECISION.md',f'''# 최종 판단

**C — 파인튜닝 판단 근거 부족 판정 및 후속 계획 수립 완료.** 파인튜닝 필요성 자체가 검증 완료된 것은 아니다. 현재 서비스 배포 적합성이나 파인튜닝 개선을 주장하지 않는다.

실행한 근거는 원본75장의 SHA 검사, 과거 test4/5 라벨8행 감사, 동결 모델322입력, 11처리조건의 closed-set88회·open-set22회 비교, Gallery66개 구성, 실제 음성45쌍×11조건, CO3D 동일 ROI9쌍, 별도 촬영5Query×2처리다. 별도 촬영 자산을 발견해 추론 전에 계획을 보완했고, 첫 결과 후 calibration 동률 민감도 분석을 추가한 이유도 보존했다. 통계 단위는 실물과 촬영이다. 입력322개나 점수495개를 독립 개체로 세지 않았다.

주요 결과는 다음과 같다. 기본4-ID의 padded center/letterbox Top1은 모두0/7이다. 다른 면2장 letterbox는 같은 면2장의2/5에서3/5로 달라졌지만, 등록1장도3/5였다. 미등록 평가에서는 calibration F1=1.0이어도 letterbox 등록1장의 transfer가 TP1/FP1/FN3/TN2, 등록2장은 TP2/FP3/FN2/TN0이었다. 별도 촬영 test6는 두 처리 모두 명목 rank1이5/5였지만 한 실물·한 Query 영상이며 다른 그룹과의 실물 관계는 미확인이다. 예전 threshold0.79 수용은0/5다. 현재 관찰만으로 일반화나 학습 효과를 판단할 수 없다.

## 다음 데이터와 판단 절차

1. 미확인17개는 사용자가 확인 가능한 관계만 회신하도록 기존 identity 검수표를 유지한다. 05 그레이의 작은/큰 한 쌍과14/15 동일 실물 관계는 재질문하지 않는다. ROI의 본체·손잡이·바퀴·다른 물체 혼입·흐림은 별도로 사람이 승인한다. 미확인은 pending이다.
2. 수집 파일럿은 예를 들어3제품군×유사하지만 다른 실물2개=6개에서 시작한다. 실물마다 다른 날·배경·거리·조명에서2회 이상 촬영하고 정면/후면/측면·복합 시점을 확보한다. 이는 수집 가능성 검증을 위한 잠정 규모다. 충분한 성능 표본수나 공식 서비스 목표가 아니다. 같은 디자인의 다른 크기, 같은 색의 유사 형태, 같은 브랜드를 포함한다. 수취대 벨트·가림·움직임 흐림은 별도 환경으로 확보하고 원본·동의·실물·세션·SHA를 기록한다.
3. 학습한다면 추가 실물을 확보해 제품군·physical·원본 영상 누출 없이 train/calibration/final Test를 사전 분리한다. Gallery와 Query만 같은 평가 physical을 허용하고 촬영을 분리한다. threshold와 설정 선택은 validation에서만 한다. Unknown은 Gallery에 없는 실제 다른 실물이어야 한다. 최종 Test의 유사 미등록 개체도 별도로 확보한다.
4. 허용 오탐·미탐과 알림 기회 단위를 정한 뒤 필요한 독립 실물·세션 수를 계산한다. 예를 들어 독립 시행n에서 오류0의 단측95% 상한은1−0.05^(1/n)이다. {', '.join(f'n={n}: {p*100:.2f}%' for n,p in samples)}. 이는 계획용 수학 예시이며 현재 상관 프레임에 적용한 CI나 공식 목표가 아니다. 초기50개도 충분하다고 가정하지 않는다.
5. 새 final Test에서 먼저 고정 baseline과 전처리·등록 개선을 paired 비교한다. 사전에 합의한 FP/FN 기준과 실물별 실패·최악 조건·불확실성을 함께 보고한다. 설명되지 않는 중요한 오류가 남고 별도 train이 충분할 때만 제한적 파인튜닝을 진행한다. 학습 비교도 같은 final 프로토콜을 사용하며 Test 결과로 재선정하지 않는다.

현재 개발 조건을 더 반복해 최고값을 찾는 것은 독립 근거를 늘리지 않는다. 남은 작업은 사람의 ROI·실물 검수, 새 독립 촬영·unknown·Hard Negative 확보, 합성 ZIP 복원, 운영 기준 확정이다. Phase2 전체 데이터셋이나 공항 평가가 완료된 상태는 아니다.
''')
    os.environ.setdefault('MPLCONFIGDIR',str(args.data_root/'mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.hashsalt':'mycarrier-study-v1','font.size':9})
    figdir=result/'figures';figdir.mkdir(exist_ok=True)
    def plot(name,fig):
        fig.tight_layout();fig.savefig(figdir/(name+'.svg'),metadata={'Date':None})
        svg=figdir/(name+'.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
        fig.savefig(args.data_root/(name+'.png'),dpi=150);plt.close(fig)
    names=list(arms);matrix=np.array([[float(next(r['top1'] for r in metric if r['arm']==a and r['design']==g and r['method']=='mean')) for g in ('basic4','g1','g2same','g2diverse')] for a in names])
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues');ax.set_yticks(range(len(names)),names);ax.set_xticks(range(4),['4-ID Q7','2-ID G1 Q5','G2 same Q5','G2 diverse Q5'],rotation=30,ha='right');ax.set_title('Development only: same members within each column')
    for i in range(len(names)):
        for j in range(4):ax.text(j,i,f'{matrix[i,j]:.0%}',ha='center',va='center',color='white' if matrix[i,j]>.5 else 'black')
    plot('closed-set-conditions',fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.hist([float(r['cosine']) for r in pp if r['partial_diagnostic']=='False'],bins=12,alpha=.55,label='same physical (21 pairs)');ax.hist([float(r['cosine']) for r in nn],bins=12,alpha=.55,label='different physical (45 pairs)');ax.set_xlabel('Cosine, padded letterbox');ax.set_ylabel('Correlated image pairs');ax.legend();ax.set_title('4 confirmed IDs; not independent trials');plot('positive-negative',fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for mode in ('center','letterbox'):
        rr=[r for r in archive if r['processor']==mode];ax.plot(range(1,6),[float(r['positive_cosine']) for r in rr],marker='o',label=mode+' positive')
    ax.axhline(.79,ls='--',color='grey',label='old .79 reference only');ax.set_xlabel('5 correlated frames from ONE extra recording');ax.set_ylabel('Cosine');ax.set_title('Archived same-object relation; no threshold refit');ax.legend();plot('cross-recording',fig)
    fig,ax=plt.subplots(figsize=(7,4));x=[float(r['pose_proxy_degrees']) for r in query_co]
    for mode in ('RGB','mask'):ax.scatter(x,[float(r[mode+'_gallery_cosine']) for r in query_co],label=mode)
    ax.set_xlabel('Nearest Gallery pose proxy (degrees)');ax.set_ylabel('Cosine');ax.set_title('CO3D one sequence, mask/identity pending; sensitivity only');ax.legend();plot('CO3D-mask',fig)
    s.save(result/'followup.json',{'protocol_sha256':s.digest(out/'FOLLOWUP_PROTOCOL.md'),'paired_comparisons':len(paired),
        'calibration_optimal_candidates_all_reported':len(ties),'watch_query_scores':len(individual),'new_model_forwards':0,
        'threshold_chosen_using_transfer':False,'figures':4,'local_contact_sheets':len(list(boards.glob('*.jpg')))})
    print(json.dumps(s.read(result/'followup.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--result-dir',type=Path,default=s.HERE/'results');p.add_argument('--data-root',type=Path,default=s.CODE/'datasets/finetuning-study');run(p.parse_args())
