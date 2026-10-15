import fs from 'node:fs/promises';
import path from 'node:path';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
import {finalizePresentation,applyPresentationChartFont} from '/Users/junu/.codex/plugins/cache/openai-primary-runtime/presentations/26.1013.11914/skills/presentations/container_tools/artifact_tool_utils.mjs';

const root=process.argv[2];
const out=path.join(root,'finetuning-study/presentation');
const build=process.argv[3] || '/private/tmp/mycarrier-midterm-deck-repeat';
const skill='/Users/junu/.codex/plugins/cache/openai-primary-runtime/presentations/26.1013.11914/skills/presentations';
const font='AppleGothic';
process.env.RUNTIME_NODE_MODULES='/Users/junu/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const colors={ink:'#15283a',muted:'#526374',blue:'#197d9b',orange:'#e67e50'};
const data=JSON.parse(await fs.readFile(path.join(out,'deck-chart-data.json'),'utf8'));
const ev=JSON.parse(await fs.readFile(path.join(out,'recalculated-results.json'),'utf8'));
const plan=JSON.parse(await fs.readFile(path.join(root,'finetuning-study/results/plan.json'),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});p.theme.defaultFont=font;
function text(s,value,x,y,w,h,size=26,color=colors.ink,bold=false){const q=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=value;q.text.style={typeface:font,fontSize:size,color,bold,insets:0,wrap:'square',verticalAlignment:'top',autoFit:'none'};return q;}
function slide(title,notes){const s=p.slides.add();s.background.fill='#ffffff';text(s,title,60,42,1160,72,44,colors.ink,true);s.speakerNotes.text=notes;return s;}
function foot(s,value){text(s,value,60,645,1160,58,21,colors.muted);}
function chart(s,type,options){let c=s.charts.add(type,options);applyPresentationChartFont(c,{fontFamily:font});return c;}
function table(s,values,x,y,w,h,widths){const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});t.borders.assign({fill:'#d7e0e6',width:1});for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){const a=t.getCell(r,c);a.fill=r===0?'#e8f2f5':'#ffffff';a.text.style={typeface:font,fontSize:25,color:colors.ink,bold:r===0,verticalAlignment:'middle',insets:10};}return t;}
async function img(s,file,x,y,w,h,alt){s.images.add({blob:new Uint8Array(await fs.readFile(file)),contentType:'image/png',position:{left:x,top:y,width:w,height:h},fit:'contain',alt});}

let s=p.slides.add();s.background.fill='#15283a';
text(s,'MyCarrier',70,90,1100,80,64,'#ffffff',true);
text(s,'Frozen DINOv2의\n유사 캐리어 구별 실험',70,222,1120,190,56,'#ffffff',true);
text(s,'중앙대학교 소프트웨어학부 캡스톤디자인 중간발표\n2026년 10월 16일',74,530,1100,100,28,'#c1dbe5');
s.speakerNotes.text='핵심 질문: 사전학습 특징이 동일 실물과 외형이 비슷한 별개 실물을 구별하는가? 본 발표는 개발 표본의 실측 결과다. 파인튜닝 개선 효과는 아직 검증하지 않았다. 자료 기준일 2026-10-15. 전체 원고: PRESENTATION_SCRIPT.md.';

s=slide('유사한 4개 실물에서 기본 Top-1은 0/7', 'A 기존 실측 / B 이번 재계산. Source: finetuning-study/results/closed-set-ranking.csv, arm=padded__letterbox224, design=basic4, matching=mean. 모델 facebook/dinov2-base revision f9e44c814b77203eaa57a6bdbbd535f21ede1415. Full IDs: MC_005_NAVY_SMALL, MC_005_NAVY_LARGE, MC_005_GRAY_SMALL, MC_005_GRAY_LARGE. 사람 ROI 승인 0. 독립 Test 실물 0.');
text(s,'정답 행 / 예측 열',60,145,700,40,27,colors.blue,true);
table(s,[['','NAVY S','NAVY L','GRAY S','GRAY L'],['NAVY S','0','1','3','0'],['NAVY L','0','0','3','0'],['GRAY S','0','0','0','0'],['GRAY L','0','0','0','0']],60,205,745,330,[185,140,140,140,140]);
text(s,'6/7',870,185,340,105,80,colors.orange,true);
text(s,'GRAY_SMALL로 오인\n\nGallery: 4개 실물\nQuery: 네이비 2개 실물의 7장',870,300,340,220,28);
foot(s,'같은 05 제품군 · S/L=크기 · 회색 2개 ID는 Query 0장 · 소규모 개발 자료의 관찰');

s=slide('동일·다른 실물의 유사도 분포가 겹친다','A 기존 실측 / B 재집계. positive-pairs.csv: arm=padded__letterbox224 & partial_diagnostic=False (21). real-hard-negatives.csv: 같은 arm (45), 동일 원본 음성 제외 41. Histogram은 0.1 간격 동일 bin. 편집 차트 ROC 좌표는 Excel 호환을 위해 소수12자리 반올림, AUC 표시는 원점수 재계산. ROC는 unique score thresholds에서 empirical FPR/TPR, ties half credit. Positives only navy 2 IDs. 66 correlated image pairs, 4 physical IDs, negative relations 6.');
text(s,'Positive 21쌍 · Negative 45쌍',60,135,570,40,28,colors.blue,true);
chart(s,'bar',{position:{left:50,top:195,width:585,height:350},categories:data.histogram.categories,series:[{name:'Positive',values:data.histogram.positive,fill:colors.blue},{name:'Negative',values:data.histogram.negative,fill:colors.orange}],barOptions:{direction:'column',grouping:'clustered',gapWidth:10},hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:20}},xAxis:{textStyle:{fontSize:15},title:'Cosine'},yAxis:{min:0,title:'이미지 쌍 수',textStyle:{fontSize:19},majorGridlines:{fill:'#e2e8ee',width:1}},chartFill:'#ffffff'});
text(s,'중앙값: Positive 0.5853 / Negative 0.6176',60,565,600,45,23);
chart(s,'scatter',{position:{left:670,top:155,width:550,height:395},series:[{name:'전체 AUC 0.4804',xValues:data.roc[0].x,values:data.roc[0].y,line:{fill:colors.blue,width:3},marker:{symbol:'none'}},{name:'동일 원본 음성 제외 0.5122',xValues:data.roc[1].x,values:data.roc[1].y,line:{fill:colors.orange,width:3},marker:{symbol:'none'}},{name:'Random 0.5',xValues:[0,1],values:[0,1],line:{fill:'#89939d',width:2,style:'dashed'},marker:{symbol:'none'}}],scatterOptions:{style:'line'},hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:18}},xAxis:{min:0,max:1,majorUnit:.25,numberFormatCode:'0.00',title:'False Positive Rate',textStyle:{fontSize:18}},yAxis:{min:0,max:1,majorUnit:.25,numberFormatCode:'0.00',title:'True Positive Rate',textStyle:{fontSize:18},majorGridlines:{fill:'#e2e8ee',width:1}}});
text(s,'독립 Test AUC가 아닌 개발 표본 통계',680,565,530,45,24,colors.orange);
foot(s,'66개 이미지 쌍 ≠ 66개 실물 · 실제 4개 실물 / 음성 실물 관계 6개 · Positive는 네이비 2개 ID');

s=slide('다른 실물이 더 비슷한 사례', 'A 기존 실측. Hard Negative case1 cosine .864211: MC_005_NAVY_SMALL vs MC_005_NAVY_LARGE, 사용자 확인 별개 실물/같은 디자인·색상/다른 크기. Hard Positive case1 .407702: MC_005_NAVY_SMALL의 다른 사진. Source CSVs 및 hard_*_examples-evidence.csv의 crop SHA로 추적. RGB crops unchanged. ROI AI 검토, 사람 최종 승인 0. 크기·거리·시점 원인은 C 가설. 낮은 cosine 자체와 retrieval failure는 별개.');
text(s,'다른 실물 · cosine 0.864211',60,140,560,50,30,colors.orange,true);
text(s,'같은 실물 · cosine 0.407702',675,140,550,50,30,colors.blue,true);
const parseCsv=source=>source.trim().split('\n').slice(1).map(line=>line.split(','));
const hn=parseCsv(await fs.readFile(path.join(out,'hard_negative_examples-evidence.csv'),'utf8'));
const hp=parseCsv(await fs.readFile(path.join(out,'hard_positive_examples-evidence.csv'),'utf8'));
for(const [rows,x] of [[hn,60],[hp,680]]){for(let j=0;j<2;j++){const row=plan.rows.find(v=>v.image_id===rows[j][2]);await img(s,row.crop_path,x+j*270,210,250,310,row.physical_id);text(s,row.physical_id.replace('MC_005_','').replaceAll('_',' '),x+j*270,540,260,50,25);}}
foot(s,'실물 관계: 사용자 확인 · 동일 디자인·색상 / 크기만 다름 · 크기 단서 감소와 시점 영향은 원인 가설');

s=slide('등록 구성을 바꿔도 개선은 일관되지 않았다','A 기존 실측 / B 조건 일치 재집계. Source closed-set-ranking.csv. Same 5 Query IDs from plan.paired_queries, navy 2 Gallery IDs. Rows g1/g2same/g2diverse, matching mean/max. 큰 실물의 2장 등록은 g2same과 g2diverse에서 동일하며 조건 이름은 작은 실물의 면 구성 기준. 기본 4ID/7Query와 직접 개선율로 비교 금지. 전체11 전처리조건 중 사전 기준 center224/letterbox224 표시.');
for(const [i,title,mean,max] of [[0,'Center crop 224',[.6,.4,.4],[.6,.4,.8]],[1,'Letterbox 224',[.6,.4,.6],[.6,.4,.6]]]){text(s,title,65+i*615,140,560,45,30,colors.blue,true);chart(s,'bar',{position:{left:55+i*615,top:215,width:565,height:365},categories:['등록 1장','2장 같은 면','2장 다른 면'],series:[{name:'Mean embedding',values:mean,fill:colors.blue},{name:'Max similarity',values:max,fill:colors.orange}],barOptions:{direction:'column',grouping:'clustered'},hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:21}},dataLabels:{showValue:true,numberFormatCode:'0%',position:'outEnd',textStyle:{fontSize:18}},xAxis:{textStyle:{fontSize:21}},yAxis:{min:0,max:1,majorUnit:.2,numberFormatCode:'0%',textStyle:{fontSize:20},majorGridlines:{fill:'#e2e8ee',width:1}}});}
foot(s,'同じ Query 5장·네이비 2개 ID · 20%p=Query 1장 · 같은/다른 면은 작은 실물의 등록 구성 기준'.replace('同じ','같은'));

s=slide('F1 정정은 모델 변화가 아닌 라벨 수정','A 기존 점수 / B 재계산. Source dinov2-carrier-baseline/outputs/video_baseline/similarity_results.csv 400행. test4/test5 same physical based on user confirmation; 8 old negatives relabeled positive. Same score and threshold .79. Original positive40/negative360, corrected positive48/negative352. Other eight legacy groups physical relationships remain unverified. Not new inference, no merged-gallery recomputation.');
table(s,[['정답 라벨','TP','FP','FN','TN','F1'],['기존','32','6','8','354','0.820513'],['test4/test5 정정','32','6','16','346','0.744186']],60,175,1160,250,[330,145,145,145,145,250]);
text(s,'같은 400개 점수 · 같은 threshold 0.79',60,475,1160,50,32,colors.blue,true);
text(s,'서로 다른 것으로 표기된 8행을 동일 실물 양성으로 정정\n나머지 과거 영상 그룹의 실물 관계는 아직 전부 검증되지 않음',60,550,1160,90,26);

s=slide('평가 자료 확대와 파인튜닝 비교 조건','A 기존 연구 결론 C 유지: 파인튜닝 필요성 판단 근거 부족. C 가설: 절대 크기 단서 감소, 촬영 시점, 배경 영향. D 미검증: metric learning 효과, 공항 일반화, 독립 final Test. Phase B 실제 결과는 DATASET_COMPARISON.md와 abo/summary.json 참조. ABO B 신규 실제추론27입력, 10상품 / 27이미지 / Gallery10 / Query17 / Top1 6/17 / pairwise AUC .645644, physical IDs verified0. ABO source Amazon.com, CC BY4.0 https://amazon-berkeley-objects.s3.amazonaws.com/index.html / https://creativecommons.org/licenses/by/4.0/ . item_id is product ID not physical ID.');
text(s,'현재 확인',60,150,260,50,30,colors.blue,true);
text(s,'작은 개발 표본에서 유사 실물 구별 실패를 관찰',340,150,880,90,31);
text(s,'다음 검증',60,280,260,50,30,colors.blue,true);
text(s,'유사한 별개 실물의 독립 촬영·정답·ROI 확보\n고정 평가 조건에서 Frozen / Metric Learning 비교',340,280,880,130,30);
text(s,'미검증',60,450,260,50,30,colors.orange,true);
text(s,'파인튜닝의 실제 개선 효과와 공항 일반화',340,450,880,70,31);
text(s,'ABO 추가 탐색: 10상품 · Query 17장 · Top-1 6/17 · AUC 0.6456',60,570,1160,60,27,colors.muted);
foot(s,'판단: 후속 비교를 제안할 근거는 있으나 파인튜닝의 필수성·효과는 아직 확정할 수 없음');

await fs.mkdir(path.join(build,'.codex-finalizer'),{recursive:true});await fs.mkdir(path.join(build,'final'),{recursive:true});
for(let i=0;i<p.slides.items.length;i++){const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(build,`slide-${i+1}.png`),new Uint8Array(await blob.arrayBuffer()));}
const candidatePath=path.join(build,'.codex-finalizer/candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidatePath);
const result=await finalizePresentation({workspaceDir:build,candidatePath,finalPath:path.join(build,'final/MyCarrier_midterm_20261016.pptx'),pythonExecutable:'/Users/junu/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','2','--require-native-table-slide','6'],explicitTotalSlideCount:7,requiredNativeTableOwnerSlides:[2,6],requiredNativeChartOwnerSlides:[3,5],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(build,'.codex-finalizer/validation.json')});
console.log(JSON.stringify(result));
