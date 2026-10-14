"""Offline evidence reconciliation and provisional evaluation preparation; no promotion."""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import cli as p
import inspect_candidates as inspection

PRIORITY = ['188_20330_37693','188_20349_38443','247_26504_52260','403_52904_103279','422_58640_113583']
REPORT = p.HERE / 'reports/approved-inspection'


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);rows=list(reader)
    if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):
        raise ValueError('empty or duplicate CSV header')
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('malformed CSV; preserve source and correct a separate copy')
    return rows


def key(r):
    return r['sequence_name'],int(r['frame_number'])


def keyed(rows,records):
    expected={key(r):r for r in records};result={}
    for row in rows:
        k=key(row)
        if k not in expected or k in result:
            raise ValueError('unknown or duplicate review frame ID')
        if any(row.get(f,expected[k][f]) != expected[k][f] for f in ('image','mask')):
            raise ValueError('review frame/image/mask correspondence mismatch')
        result[k]=row
    if set(result)!=set(expected):
        raise ValueError('incomplete frame review; missing IDs cannot be inferred')
    return result


def validate_metadata_correspondence(records,frames):
    official={key(f):f for f in frames}
    for r in records:
        f=official.get(key(r))
        if not re.fullmatch(r'[A-Za-z0-9_-]+',r['sequence_name']) or f is None or any(f[kind]['path']!=r[kind] for kind in ('image','mask')):
            raise ValueError('annotation ID does not match official RGB/mask paths')
        if (f.get('meta') or {}).get('frame_type')=='test_unseen':raise ValueError('hidden frame in preparation')
        if r.get('size_hw') is not None and r['size_hw']!=f['image']['size']:
            raise ValueError('official annotation dimensions mismatch')


def mask_metrics(mask):
    a=np.asarray(mask.convert('L'));binary=a>=128
    if not binary.any():raise ValueError('empty thresholded mask')
    def box(threshold):
        y,x=np.nonzero(a>=threshold)
        return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None
    low=a>=64
    return {'foreground_fraction_128':float(binary.mean()),'soft_pixel_fraction':float(((a>0)&(a<255)).mean()),
            'bbox_64':box(64),'bbox_128':box(128),'bbox_192':box(192),
            'threshold_64_128_iou':float(binary.sum()/low.sum()),
            'border_sides_128':sum(bool(edge.any()) for edge in (binary[0],binary[-1],binary[:,0],binary[:,-1])),
            'semantic_mask_decision':'pending'}


def rois(size,bbox):
    w,h=size;x0,y0,x1,y1=bbox
    cw,ch=min(512,w),min(320,h)
    cx=(x0+x1)//2
    result=[]
    # Include upper RGB pixels even when an erroneous mask omits the entire extended handle.
    for label,cy in (('top-handle',min(y0,int(h*.1))+ch//2),('body', (y0+y1)//2),('bottom-wheels',y1-ch//2)):
        x=max(0,min(w-cw,cx-cw//2));y=max(0,min(h-ch,cy-ch//2))
        result.append((label,(x,y,x+cw,y+ch)))
    return result


def native_card(root,r,metrics,destination):
    rgb,_,_,_,_=p.pair_quality(root,r);mask,_=p.validate_file(root,r['mask'])
    binary=mask.convert('L').point(lambda v:255 if v>=128 else 0)
    fg=Image.composite(rgb,Image.new('RGB',rgb.size,(128,128,128)),binary)
    font=ImageFont.load_default(size=16)
    card=Image.new('RGB',(1872,1110),'white');d=ImageDraw.Draw(card)
    d.text((8,8),f"{r['sequence_name']} id={r['frame_number']} file={Path(r['image']).name} native={rgb.width}x{rgb.height} human=pending",fill='black',font=font)
    card.paste(ImageOps.contain(rgb,(400,900)),(4,42))
    card.paste(ImageOps.contain(mask.convert('RGB'),(400,900)),(412,42))
    d.text((8,960),'Whole RGB / original soft mask (overview scaled)',fill='black',font=font)
    crops=[]
    for i,(label,b) in enumerate(rois(rgb.size,metrics['bbox_128'])):
        y=42+i*350
        card.paste(rgb.crop(b),(836,y));card.paste(fg.crop(b),(1356,y))
        d.text((836,y+323),f'{label} RGB / binary foreground at 1:1 pixels; xyxy={b}',fill='black',font=font)
        crops.append({'label':label,'xyxy':list(b),'scale':1})
    destination.parent.mkdir(parents=True,exist_ok=True);card.save(destination)
    return {'file':str(destination.name),'sha256':p.digest(destination.read_bytes()),'rois':crops}


def audit(root,records,output,cg=None):
    metrics=[];native_inventory=[]
    for r in records:
        rgb,_,_,quality,checks=p.pair_quality(root,r);mask,_=p.validate_file(root,r['mask'])
        m=mask_metrics(mask)
        row={'sequence_name':r['sequence_name'],'frame_number':r['frame_number'],'image':r['image'],'mask':r['mask'],
             'native_width':rgb.width,'native_height':rgb.height,'integrity':'passed','files':checks,**m,
             'rgb_proxy':p.quality_proxy(rgb,mask,quality['warnings']),'rgb_semantic_decision':'pending'}
        metrics.append(row)
        if r['sequence_name'] in PRIORITY or (cg or {}).get(key(r),{}).get('visual_recommendation')=='prioritize_original_review':
            dest=output/'native-details'/r['sequence_name']/f"{r['frame_number']}.png"
            native_inventory.append({**{k:r[k] for k in ('sequence_name','frame_number','image','mask')},
                'file':str(dest.relative_to(output)),**{k:v for k,v in native_card(root,r,m,dest).items() if k!='file'}})
    p.save_json(output/'original-audit.json',metrics)
    p.save_json(output/'native-detail-inventory.json',native_inventory)
    return metrics


def reconcile(records,human,codex,cg,observations,metrics,sequence_notes):
    rows=[];by_metric={key(r):r for r in metrics}
    by_obs={key(r):r for r in observations}
    if set(by_obs)-{key(r) for r in records} or len(by_obs)!=len(observations):
        raise ValueError('unknown/duplicate original observation ID')
    for r in records:
        k=key(r);u=human[k];c=codex[k];g=cg.get(k);o=by_obs.get(k)
        rgb=o.get('rgb','pending') if o else 'pending';mask=o.get('mask','pending') if o else 'pending'
        if rgb not in ('candidate','reject','pending') or mask not in ('candidate','reject','pending'):
            raise ValueError('AI original review cannot assign accept/pass')
        level='B_rgb_mask_candidate' if rgb==mask=='candidate' else ('A_rgb_only_candidate' if rgb=='candidate' else 'C_unusable_or_pending')
        conflicts=[]
        if c['proposed_role']=='Exclude' and rgb=='candidate':conflicts.append('Codex_sheet_exclude_vs_native_RGB_candidate')
        if g and g['visual_recommendation']=='prioritize_original_review' and rgb=='reject':conflicts.append('ChatGPT_priority_vs_native_RGB_reject')
        if g and g['visual_recommendation']=='deprioritize_for_diverse_enrollment_query' and rgb=='candidate':conflicts.append('ChatGPT_deprioritize_vs_native_RGB_candidate')
        recommendation='pending'
        if rgb=='reject' or (not o and c['proposed_role']=='Exclude'):recommendation='reject'
        elif (o and o.get('near_duplicate')) or (g and g['visual_recommendation']=='deprioritize_for_diverse_enrollment_query'):recommendation='deprioritize'
        # User judgement is preserved verbatim and never inferred from either AI.
        if u['decision']=='accept' and not all(u[f].strip() for f in ('reviewer','reviewed_at','reason')):
            raise ValueError('human accept needs actual reviewer/date/evidence')
        rows.append({'sequence_name':r['sequence_name'],'frame_number':r['frame_number'],'image':r['image'],'mask':r['mask'],
            'original_role':r['proposed_role'],'timestamp':r['timestamp'],'auto_checks':json.dumps(by_metric[k],ensure_ascii=False,sort_keys=True),
            'codex_ai_role':c['proposed_role'],'codex_ai_quality':c['quality_problems'],'codex_ai_mask':c['mask_problems'],
            'codex_ai_view':c['view_label'],'codex_ai_reason':c['reason'],'chatgpt_frame_advice':json.dumps(g,ensure_ascii=False,sort_keys=True) if g else 'unavailable',
            'chatgpt_sequence_context':sequence_notes.get(r['sequence_name'],''),'human_input':json.dumps(u,ensure_ascii=False,sort_keys=True),
            'human_decision':u['decision'],'native_visual_checked':bool(o),'rgb_proposal':rgb,'mask_proposal':mask,'support_level':level,
            'quality_evidence':o.get('quality_evidence','') if o else '', 'mask_evidence':o.get('mask_evidence','') if o else '',
            'native_review_source':o.get('reviewer','') if o else '', 'native_review_scope':o.get('review_scope','') if o else '',
            'gallery_eligible':o.get('gallery_eligible',True) if o else False,
            'observed_view':o.get('view',c['view_label']) if o else c['view_label'],'near_duplicate':o.get('near_duplicate','') if o else '',
            'selection_recommendation':recommendation,'source_conflict_pending':bool(conflicts),'conflict_details':'; '.join(conflicts),'user_confirmation_required':True,
            'identity_status':'pending','physical_group':'','hard_negative_with':''})
    return rows


def suggested_configuration(records,rows):
    """Return only proposals; count and visual gaps never become final acceptance."""
    result={};proposals=[]
    by_record={key(r):r for r in records}
    for s in sorted({r['sequence_name'] for r in records}):
        rr=sorted([r for r in rows if r['sequence_name']==s],key=key)
        for modality in ('rgb','rgb_mask'):
            usable=[r for r in rr if r['rgb_proposal']=='candidate' and not r['near_duplicate'] and
                    (modality=='rgb' or r['mask_proposal']=='candidate')]
            usable.sort(key=lambda r:(not r['gallery_eligible'],by_record[key(r)]['quality_search']['score']*-1,r['frame_number']))
            separated=[]
            span=max(r['timestamp'] for r in rr)-min(r['timestamp'] for r in rr)
            for r in usable:
                source=by_record[key(r)]
                if all(abs(r['timestamp']-x['timestamp'])+1e-9>=span*.05 and
                       source['files']['image']['sha256']!=by_record[key(x)]['files']['image']['sha256'] and
                       bin(int(source['quality_metrics']['dhash'],16)^int(by_record[key(x)]['quality_metrics']['dhash'],16)).count('1')>6 for x in separated):
                    separated.append(r)
            usable=separated
            gallery=[]
            # Prefer actual different visible faces; geometry is a tie-breaker only.
            for r in usable:
                if not r['gallery_eligible']:continue
                face=r['observed_view'].split('-')[0]
                if face not in {g['observed_view'].split('-')[0] for g in gallery}:gallery.append(r)
                if len(gallery)==3:break
            if len(gallery)<3:
                for r in usable:
                    if r not in gallery and r['gallery_eligible']:gallery.append(r)
                    if len(gallery)==3:break
            query=sorted([r for r in usable if r not in gallery],key=lambda r:r['timestamp'])[:12]
            faces={r['observed_view'].split('-')[0] for r in usable}
            multi_view=len(faces)>=3 and not faces.issubset({'top','front'})
            count_ok=len(gallery)==3 and len(query)>=8
            result.setdefault(s,{})[modality]={'gallery':[r['frame_number'] for r in gallery], 'query':[r['frame_number'] for r in query],
                'available_candidate_frames':len(usable),'minimum_additional_frames_by_count':max(0,11-len(usable)),
                'three_plus_eight_count_possible':count_ok,'semantic_views':sorted(faces),'multi_view_evidence':multi_view,
                'combined_count_view_proposal':count_ok and multi_view,'human_quality_approved':False,'identity_status':'pending'}
            result[s][modality].update(final_ready=False,view_independence_human='pending',
                checked_frames=sum(r['native_visual_checked'] for r in rr),total_frames=len(rr),
                temporal_gap_seconds=span*.05,near_duplicate_dhash_threshold=6)
            for r in rr:
                role='Gallery' if r in gallery else ('Query' if r in query else ('Exclude' if r['rgb_proposal']=='reject' else 'Pending'))
                proposals.append({'sequence_name':s,'frame_number':r['frame_number'],'image':r['image'],'mask':r['mask'],
                    'modality':modality,'proposed_role':role,'observed_view':r['observed_view'],
                    'reason':r['quality_evidence']+'; '+r['mask_evidence'],'source_conflict_pending':r['source_conflict_pending'],
                    'human_confirmation':'pending','identity_status':'pending','physical_group':'','split':None})
    return result,proposals


def pair_keyed(rows,reference):
    expected={(r['sequence_a'],r['sequence_b']):r for r in reference};result={}
    for r in rows:
        k=(r['sequence_a'],r['sequence_b'])
        if k not in expected or k in result:raise ValueError('unknown or duplicate identity pair')
        if any(str(r[f])!=str(expected[k][f]) for f in ('frame_a','frame_b','image_a','image_b')):
            raise ValueError('identity pair frame/path correspondence mismatch')
        result[k]=r
    if set(result)!=set(expected):raise ValueError('incomplete identity pairs')
    return result


def reconcile_pairs(human,codex,cg):
    rows=[]
    for k,u in sorted(human.items()):
        rows.append({'sequence_a':k[0],'sequence_b':k[1],
            'human_input':json.dumps(u,ensure_ascii=False,sort_keys=True),
            'codex_ai_input':json.dumps(codex[k],ensure_ascii=False,sort_keys=True),
            'chatgpt_ai_input':json.dumps(cg[k],ensure_ascii=False,sort_keys=True) if k in cg else 'unavailable',
            'human_relation':u['human_relation'],'identity_status':u['identity_status'],
            'physical_group':'','hard_negative_with':'','split_assignment':'blocked_pending_identity',
            'user_confirmation_required':True})
    return rows


def planned_alternatives(root,records,configuration):
    """Metadata-only bounded proposal. No inference about unseen RGB/mask quality."""
    config=p.read_json(root/'run-config.json');idx=p.indexes(root)
    groups=p.candidates(p.metadata(root),idx,config);planned=[]
    for s in PRIORITY:
        need=configuration[s]['rgb_mask']['minimum_additional_frames_by_count']
        if not need:continue
        old=[r for r in records if r['sequence_name']==s]
        retained=set(configuration[s]['rgb_mask'].get('gallery',[])+configuration[s]['rgb_mask'].get('query',[]))
        keep=[r for r in old if r['frame_number'] in retained]
        # Replace unsuitable frames instead of imposing spacing against discarded ones.
        span=groups[s][-1]['frame_timestamp']-groups[s][0]['frame_timestamp']
        gap=span*config['minimum_time_fraction']
        available=[f for f in groups[s] if f['image']['path'] not in {r['image'] for r in old} and
            all(abs(f['frame_timestamp']-r['timestamp'])+1e-9>=gap for r in keep) and
            all(abs(f['frame_timestamp']-r['timestamp'])+1e-9>=span*.02 for r in old)]
        try:
            available_span=available[-1]['frame_timestamp']-available[0]['frame_timestamp'] if available else 0
            if available_span<=0:raise ValueError('no alternative time diversity')
            new=p.representative(available,min(4,need),gap/available_span)
        except ValueError:continue
        for f in new:
            rgb=f['image']['path'];mask=f['mask']['path']
            planned.append({'sequence_name':s,'frame_number':f['frame_number'],'filename':Path(rgb).name,
                'image':rgb,'mask':mask,'timestamp':f['frame_timestamp'],'frame_type':f['meta']['frame_type'],
                'camera_direction':p.camera_direction(f).tolist() if p.camera_direction(f) is not None else None,
                'compressed_payload_bytes':idx[rgb]['compressed']+idx[mask]['compressed'],
                'uncompressed_storage_bytes':idx[rgb]['uncompressed']+idx[mask]['uncompressed'],
                'quality':'unseen_pending','download_authorized':False,'action':'proposal_only'})
    return planned


def review_materials(root,records,rows,proposals,output,pairs):
    chosen={key(r):r for r in proposals if r['modality']=='rgb' and r['proposed_role'] in ('Gallery','Query')}
    source={key(r):r for r in records};sheet_records=[{**source[k],'proposed_role':v['proposed_role']} for k,v in chosen.items() if k[0] in PRIORITY]
    inventory=inspection.inspection_sheets(root,sheet_records,output/'priority-contact-sheets')
    # Only unresolved RGB edge/blur decisions and sheet/native conflicts need another close look first.
    queue=[r for r in rows if r['native_visual_checked'] and (r['rgb_proposal']=='pending' or r['source_conflict_pending'])]
    export_csv(output/'focused-human-queue.csv',queue)
    parts=['<!doctype html><meta charset="utf-8"><title>MyCarrier final preparation</title>',
           '<h1>Phase 2-A 검수 제안 · 최종 데이터셋 아님</h1><p>원본·운영 판정은 보존. 모든 실물 관계 pending. 먼저 188_20349의 구성 및 충돌을 확인하세요.</p>',
           '<p>1차 확인: 188_20349의 3페이지(11장)에서 RGB/마스크 품질과 실제 시점 독립성을 판단하세요. 13은 1의 유사 대체 사진으로 미선정, 54는 우측 경계 때문에 pending입니다. 한 번 확인한 프레임은 운영 CSV에 근거와 함께 기록하면 됩니다.</p>',
           '<h2>Gallery / Query 후보 Contact Sheet</h2>']
    for page in inventory:
        name=html.escape(page['sheet']);parts.append(f'<p><a href="priority-contact-sheets/{name}">{name}</a></p>')
    parts.append('<h2>원본과 1:1 확대</h2>')
    for r in sheet_records:
        s=r['sequence_name'];n=r['frame_number']
        parts.append(f'<p>{s} id={n} <a href="../{html.escape(r["image"])}">원본 RGB</a> <a href="../{html.escape(r["mask"])}">원본 mask</a> <a href="native-details/{s}/{n}.png">1:1 주요 부위</a></p>')
    parts.append('<details><summary>추가 판단/출처 충돌 목록 · 우선 후보 확인 후 필요한 행만 검토</summary>')
    for r in queue:
        path=f"native-details/{r['sequence_name']}/{r['frame_number']}.png"
        parts.append(f'<p><a href="{html.escape(path)}">{r["sequence_name"]} id={r["frame_number"]}</a> · {html.escape(r["quality_evidence"])} · {html.escape(r["mask_evidence"])} · {html.escape(r["conflict_details"])}</p>')
    parts.append('</details>')
    parts.append('<h2>우선 실물 비교</h2><p>외형 차이만으로 physical_group / Hard Negative를 확정하지 않습니다.</p>')
    # Three structurally similar dark soft cases: same camera session identity still unconfirmed.
    for a,b in [('188_20330_37693','188_20349_38443'),('188_20349_38443','247_26504_52260'),('188_20330_37693','247_26504_52260')]:
        selection=[]
        for s in (a,b):
            rr=[r for r in records if r['sequence_name']==s]
            selected=sorted(rr,key=lambda r:r['frame_number'])[:1]+sorted(rr,key=lambda r:abs(r['frame_number']-60))[:1]
            selection.extend(selected)
        dest=output/'identity-focus'/f'{a}--{b}.jpg'
        inspection.comparison_sheet(root,selection,[a,b],dest,all_records=True)
        parts.append(f'<p><a href="identity-focus/{dest.name}">{a} ↔ {b}</a>: 포켓 배치, 고정 손잡이, 후면/바퀴를 비교. 같음/다름/불확실 중 근거와 함께 기록.</p>')
    (output/'index.html').write_text('\n'.join(parts),encoding='utf-8')
    return inventory


def export_csv(path,rows):
    if not rows:
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('',encoding='utf-8');return
    inspection.write_csv(path,list(rows[0]),rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=p.REPO/'datasets/co3dv2-approved-inspection')
    parser.add_argument('--source-report',type=Path,default=REPORT)
    parser.add_argument('--report-dir',type=Path,default=p.HERE/'reports/final-preparation')
    parser.add_argument('--observations',type=Path)
    sources=p.HERE/'reports/final-preparation/sources'
    parser.add_argument('--chatgpt-frames',type=Path,default=sources/'MyCarrier_Phase2A_14_frame_visual_proposals.csv')
    parser.add_argument('--chatgpt-identity',type=Path,default=sources/'MyCarrier_Phase2A_91_identity_visual_proposals.csv')
    parser.add_argument('--chatgpt-report',type=Path,default=sources/'MyCarrier_Phase2A_inspection_visual_review.md')
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args();root=args.data_root.resolve();output=root/'final-preparation'
    lock=None
    try:
        if any((root/n).exists() for n in ('cli.lock','download.lock')):raise ValueError('source data is active/locked')
        if args.report_dir.resolve()==args.source_report.resolve() or args.report_dir.resolve().is_relative_to(args.source_report.resolve()):
            raise ValueError('proposal output cannot overwrite source reports')
        with (root/'cli.lock').open('x') as stream:stream.write(json.dumps({'pid':os.getpid(),'command':'offline final preparation'}))
        lock=root/'cli.lock'
        records=p.read_json(root/'inspection/proposed-frames.json')
        validate_metadata_correspondence(records,p.metadata(root))
        p.verify_records(root,records)
        human=keyed(csv_rows(args.source_report/'frame-review.csv'),records)
        codex=keyed(csv_rows(args.source_report/'frame-review.ai-proposal.csv'),records)
        cg=keyed(csv_rows(args.chatgpt_frames),records)
        pair_source=csv_rows(args.source_report/'identity-review.csv')
        human_pairs=pair_keyed(pair_source,inspection.pair_proposals(records))
        codex_pairs=pair_keyed(csv_rows(args.source_report/'identity-review.ai-proposal.csv'),pair_source)
        cg_pairs=pair_keyed(csv_rows(args.chatgpt_identity),pair_source)
        if any(g['visual_recommendation'] not in ('prioritize_original_review','deprioritize_for_diverse_enrollment_query','pending_original_review') for g in cg.values()):
            raise ValueError('unknown ChatGPT recommendation; retain input for correction')
        if any(r['identity_status']!='pending' or r['human_relation']!='pending' for r in cg_pairs.values()) or any(r['decision']!='pending' for r in cg.values()):
            raise ValueError('AI inputs must not contain promoted human decisions')
        provenance_paths=[root/'inspection/proposed-frames.json',args.source_report/'frame-review.csv',args.source_report/'identity-review.csv',
            args.source_report/'frame-review.ai-proposal.csv',args.source_report/'identity-review.ai-proposal.csv',
            args.chatgpt_frames,args.chatgpt_identity,args.chatgpt_report]
        if args.observations:provenance_paths.append(args.observations)
        provenance={str(f.resolve().relative_to(p.REPO)) if f.resolve().is_relative_to(p.REPO) else f.name:p.digest(f.read_bytes()) for f in provenance_paths}
        output.mkdir(parents=True,exist_ok=True);metrics=audit(root,records,output,cg)
        if args.audit_only:
            print(json.dumps({'pairs':len(metrics),'native_cards':len(p.read_json(output/'native-detail-inventory.json')),'network_transfer_bytes':0}));return 0
        observations=p.read_json(args.observations) if args.observations else []
        notes={}
        for line in args.chatgpt_report.read_text(encoding='utf-8-sig').splitlines():
            if line.startswith('| '):
                cells=[x.strip() for x in line.strip('|').split('|')]
                if len(cells)>=3 and cells[0] in {r['sequence_name'] for r in records}:notes[cells[0]]=' | '.join(cells[1:])
        rows=reconcile(records,human,codex,cg,observations,metrics,notes)
        configuration,proposals=suggested_configuration(records,rows)
        pairs=reconcile_pairs(human_pairs,codex_pairs,cg_pairs)
        alternatives=planned_alternatives(root,records,configuration)
        export_csv(output/'integrated-frame-proposals.csv',rows);export_csv(output/'gallery-query-proposals.csv',proposals)
        p.save_json(output/'configuration-readiness.json',configuration)
        export_csv(output/'integrated-identity-proposals.csv',pairs)
        export_csv(output/'additional-frame-plan.csv',alternatives)
        inventory=review_materials(root,records,rows,proposals,output,pairs)
        p.save_json(output/'provenance.json',{'inputs_sha256':provenance,'network_transfer_bytes':0,
            'source_frame_count':len(records),'native_observation_count':len(observations),
            'chatgpt_prioritized_count':sum(g['visual_recommendation']=='prioritize_original_review' for g in cg.values()),
            'chatgpt_priority_native_reviewed':sum(cg[key(o)]['visual_recommendation']=='prioritize_original_review' for o in observations),
            'final_approved_groups':0,'final_manifest_generated':False,'final_split_generated':False,
            'contact_sheet_pages':len(inventory),'planned_pairs':len(alternatives),
            'planned_compressed_payload_bytes':sum(r['compressed_payload_bytes'] for r in alternatives),
            'planned_uncompressed_storage_bytes':sum(r['uncompressed_storage_bytes'] for r in alternatives)})
        args.report_dir.mkdir(parents=True,exist_ok=True)
        for name in ('original-audit.json','native-detail-inventory.json','configuration-readiness.json','provenance.json'):
            p.save_json(args.report_dir/name,p.read_json(output/name))
        for name in ('integrated-frame-proposals.csv','gallery-query-proposals.csv','integrated-identity-proposals.csv','additional-frame-plan.csv','focused-human-queue.csv'):
            (args.report_dir/name).write_bytes((output/name).read_bytes())
        if any(p.digest(f.read_bytes())!=provenance[str(f.resolve().relative_to(p.REPO)) if f.resolve().is_relative_to(p.REPO) else f.name] for f in provenance_paths):
            raise ValueError('source inputs changed during run')
        print(json.dumps({'pairs':len(rows),'original_visual_observations':len(observations),'final_approved_groups':0,'network_transfer_bytes':0}))
    except (ValueError,OSError,KeyError) as exc:
        print(f'Error: {exc}',file=sys.stderr);return 1
    finally:
        if lock:lock.unlink(missing_ok=True)
    return 0


if __name__=='__main__':sys.exit(main())
