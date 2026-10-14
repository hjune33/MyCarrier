"""Focused, provisional inspection of ONE carrier. No model and no final dataset export."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import crop_evaluation as c

SEQ = '188_20349_38443'
GALLERY = [24, 73, 122]
QUERIES = [1, 43, 94, 111, 134, 155, 173, 185]
# Public metadata windows cover each requested replacement and three supporting
# gaps. Farthest-point sampling uses all previously downloaded views, not masks.
WINDOWS = [(111, 95, 121), (173, 156, 179), (185, 186, 202),
           (43, 44, 72), (155, 135, 154), (1, 25, 42)]
DIFFICULTY = {'easy_max_deg': 20, 'medium_max_deg': 60,
              'metric': 'minimum 3D camera-centre direction angle to the three Gallery views',
              'labels_are': 'geometric proxies, not recognition difficulty or human view approval',
              'rationale': '20deg separates near poses; 60deg exceeds this session upper quartile (~46deg). '
                           'Fixed exploratory bins; full public-pose quantiles are saved, not performance tuned.'}


def angle(a, b):
    x, y = c.p.camera_direction(a), c.p.camera_direction(b)
    if x is None or y is None: raise ValueError('missing/invalid camera geometry')
    return float(np.degrees(np.arccos(np.clip(np.dot(x, y), -1, 1))))


def difficulty(deg):
    return 'Easy' if deg <= DIFFICULTY['easy_max_deg'] else ('Medium' if deg <= DIFFICULTY['medium_max_deg'] else 'Hard')


def load_frames(root):
    return sorted([f for f in c.p.metadata(root) if f['sequence_name']==SEQ and
                   (f.get('meta') or {}).get('frame_type')!='test_unseen'], key=c.p.frame_key)


def existing_sources(frames, roots):
    """Read only; every existing source must pass its checkpoint before reuse."""
    found={}
    for f in frames:
        for root in roots:
            if c.p.safe_path(root,f['image']['path']).exists():
                image,check=c.p.validate_file(root,f['image']['path'])
                if list(reversed(image.size))!=f['image']['size']:raise ValueError('existing source dimensions changed')
                if f['frame_number'] in found and found[f['frame_number']]['sha256']!=check['sha256']:
                    raise ValueError('conflicting existing copies of the same official image')
                found.setdefault(f['frame_number'],{'data_root':root.name,'sha256':check['sha256'],
                                                    'image':f['image']['path']})
    return found


def choose_alternatives(frames, existing, index):
    by={f['frame_number']:f for f in frames}
    if not set(GALLERY+QUERIES).issubset(existing):raise ValueError('original11 must be reused before new downloads')
    span=max(f['frame_timestamp'] for f in frames)-min(f['frame_timestamp'] for f in frames);gap=span*.05;chosen=[]
    for target,lo,hi in WINDOWS:
        available=[f for f in frames if f['sequence_name']==SEQ and (f.get('meta') or {}).get('frame_type')!='test_unseen'
                   and lo<=f['frame_number']<=hi and f['frame_number'] not in existing
                   and f['image']['path'] in index and f['mask']['path'] in index
                   and all(abs(f['frame_timestamp']-by[g]['frame_timestamp'])+1e-9>=gap for g in GALLERY+[r['frame_number'] for r in chosen])]
        if not available:continue
        refs=[by[n] for n in sorted(existing)]+[by[r['frame_number']] for r in chosen]
        f=min(available,key=lambda f:(-min(angle(f,r) for r in refs),c.p.frame_key(f)))
        row=c.p.frame_record(f,index,'replacement_proposal',replacement_for=target)
        row.update(min_gallery_angle_deg=min(angle(f,by[g]) for g in GALLERY),
                   novelty_to_downloaded_deg=min(angle(f,by[n]) for n in existing),
                   semantic_view='unseen_pending',human_approved=False)
        chosen.append(row)
    if len(chosen)>9:raise ValueError('focused download cap exceeded')
    return chosen


def plan(args):
    source=args.source_root.resolve();out=args.data_root.resolve();report=args.report_dir.resolve()
    frames=load_frames(source);index=c.p.indexes(source)
    roots=[source]+sorted(r for r in (c.p.REPO/'datasets').glob('co3dv2-*') if r!=source and r!=out)
    existing=existing_sources(frames,roots)
    selected=choose_alternatives(frames,existing,index)
    by={f['frame_number']:f for f in frames}
    angles=[min(angle(f,by[g]) for g in GALLERY) for f in frames]
    frozen={'sequence_name':SEQ,'gallery':GALLERY,'old_queries':QUERIES,'windows':WINDOWS,
            'metadata_sha256':c.p.digest((source/'suitcase/frame_annotations.jgz').read_bytes()),
            'old_frame_review_sha256':c.p.digest((args.previous_report/'frame-review.v2.csv').read_bytes()),
            'old_roi_proposals_sha256':c.p.digest((args.previous_report/'roi-proposals.v2.csv').read_bytes()),
            'previous_focus_advice_sha256':c.p.digest((args.previous_report/'focused-11.chatgpt-proposal.csv').read_bytes()),
            'existing_sources':existing,'selected':selected}
    # JSON roundtrip normalizes integer map keys and window tuples before comparing.
    frozen=json.loads(json.dumps(frozen,sort_keys=True))
    path=report/'metadata-plan.json'
    if path.exists() and c.p.read_json(path)!=frozen:raise ValueError('focused inputs changed; use a new report/data-root version')
    out.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    c.p.save_json(path,frozen)
    payload=sum(index[r[k]]['compressed'] for r in selected for k in ('image','mask'))
    uncompressed=sum(index[r[k]]['uncompressed'] for r in selected for k in ('image','mask'))
    free=shutil.disk_usage(out).free
    budget={'public_frames':len(frames),'existing_unique_frames':len(existing),'candidate_RGB':len(selected),
            'candidate_masks':len(selected),'compressed_member_payload_bytes':payload,'uncompressed_bytes':uncompressed,
            'extra_HTTP_local_headers_retries':'not included in compressed payload; actual transfer saved after run',
            'free_bytes':free,'required_reserve_bytes':5*1024**3,'transfer_cap_bytes':4*1024**2,
            'storage_cap_bytes':256*1024**2,'execution_environment':'local_macos' if sys.platform=='darwin' else 'unconfirmed',
            'difficulty_contract':DIFFICULTY,'public_nearest_gallery_quantiles_deg':np.quantile(angles,[0,.1,.25,.5,.75,.9,1]).tolist(),
            'public_bin_counts':dict(Counter(difficulty(a) for a in angles)),
            'new_images_semantically_verified':False,'download_performed':False}
    if free<5*1024**3+uncompressed*2:raise ValueError('disk reserve insufficient; plan preserved, no download')
    c.p.save_json(report/'pre-download-budget.json',budget)
    return frozen


def validate_frozen_inputs(args):
    frozen=c.p.read_json(args.report_dir/'metadata-plan.json')
    files={'metadata_sha256':args.source_root/'suitcase/frame_annotations.jgz',
           'old_frame_review_sha256':args.previous_report/'frame-review.v2.csv',
           'old_roi_proposals_sha256':args.previous_report/'roi-proposals.v2.csv',
           'previous_focus_advice_sha256':args.previous_report/'focused-11.chatgpt-proposal.csv'}
    if any(c.p.digest(path.read_bytes())!=frozen[k] for k,path in files.items()):
        raise ValueError('focused source or human ROI inputs changed; preserve edits and use a new report/data-root version')
    return frozen


def download(args):
    source=args.source_root.resolve();root=args.data_root.resolve();report=args.report_dir.resolve()
    frozen=validate_frozen_inputs(args);frames={f['frame_number']:f for f in load_frames(source)}
    c.legacy.validate_metadata_correspondence(frozen['selected'],list(frames.values()))
    if any(r['sequence_name']!=SEQ for r in frozen['selected']) or len(frozen['selected'])>9:raise ValueError('only bounded focused sequence allowed')
    budget=c.p.read_json(report/'pre-download-budget.json')
    config={**c.p.read_json(source/'run-config.json'),'transfer_limit_bytes':budget['transfer_cap_bytes'],
            'storage_limit_bytes':budget['storage_cap_bytes'],'reserve_bytes':budget['required_reserve_bytes']}
    index=c.p.indexes(source);archives=sorted({index[r[k]]['archive'] for r in frozen['selected'] for k in ('image','mask')})
    for archive in archives:
        old=source/'cache'/f'{archive}.directory.json';dest=root/'cache'/old.name
        if dest.exists() and dest.read_bytes()!=old.read_bytes():raise ValueError('focused archive cache changed')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(old,dest)
    c.p.save_json(root/'run-config.json',config)
    try:
        result=c.p.download_records(root,config,frozen['selected'],args.stop_after)
        verified=[]
        for r in frozen['selected']:
            rgb,rc=c.p.validate_file(root,r['image']);mask,mc=c.p.validate_file(root,r['mask'])
            if list(reversed(rgb.size))!=r['size_hw'] or rgb.size!=mask.size:raise ValueError('downloaded dimensions mismatch')
            for kind,check in (('image',rc),('mask',mc)):
                e=index[r[kind]]
                if (check['crc32'],check['size'],check['archive'])!=(e['crc'],e['uncompressed'],e['archive']):raise ValueError('official member identity mismatch')
            verified.append({**r,'files':{'image':rc,'mask':mc}})
        records_path=report/'downloaded-records.json'
        if records_path.exists() and c.p.read_json(records_path)!=verified:raise ValueError('previously verified focused source files changed')
        c.p.save_json(records_path,verified)
        prior_path=report/'download-verification.json'
        previous=c.p.read_json(prior_path) if prior_path.exists() else {}
        history=previous.get('network_history',([previous['network_last_run']] if 'network_last_run' in previous else []))
        c.p.save_json(report/'download-verification.json',{'status':'passed','RGB':len(verified),'masks':len(verified),
                     'CRC_SHA_decode':'passed','network_last_run':result,'network_history':history+[result],
                     'cumulative_transfer':c.p.read_json(root/'transfer.json')})
        failure=report/'download-failure.json'
        if failure.exists():
            prior=c.p.read_json(failure)
            c.p.save_json(failure,{**prior,'recovered':True,'recovery_result':'verified checkpoints reused; all selected files validated'})
        return verified
    except (RuntimeError,OSError,ValueError) as exc:
        c.p.save_json(report/'download-failure.json',{'status':'interrupted_or_failed','error':str(exc),
                    'recovery':'same download command reuses verified checkpoints; original roots untouched'})
        raise


def source_records(args):
    records=[r for r in c.p.read_json(args.source_root/'inspection/proposed-frames.json') if r['sequence_name']==SEQ]
    roots={c.frame_id(r):args.source_root for r in records}
    path=args.report_dir/'downloaded-records.json'
    if path.exists():
        incoming=c.p.read_json(path)
        if set(c.frame_id(r) for r in incoming)&set(roots):raise ValueError('duplicate source frame')
        records+=incoming;roots.update({c.frame_id(r):args.data_root for r in incoming})
    if any(r['sequence_name']!=SEQ for r in records):raise ValueError('focused scope violation')
    return sorted(records,key=c.legacy.key),roots


def assert_points_preserved(params, points):
    """Checks containment of supplied RGB visual landmarks, not semantic completeness."""
    a,b,x,y=params['padded_xyxy'];w,h=params['source_size_wh']
    if not points:raise ValueError('RGB visual landmarks required; no mask substitute')
    if any(not 0<=px<w or not 0<=py<h or not a<=px<x or not b<=py<y for px,py in points):
        raise ValueError('proposed Crop excludes a recorded visible RGB feature point')


def native_compare(image, before, after, record, dest):
    # Native pixels in all three columns; no generated or restored object content.
    crops=[image,before,after];width=sum(im.width for im in crops)+24
    page=Image.new('RGB',(width,max(im.height for im in crops)+70),'white');draw=ImageDraw.Draw(page);x=0
    for label,im in zip(('original RGB','before ROI','proposed ROI; human pending'),crops):
        draw.text((x+3,30),label,fill='black');page.paste(im,(x,65));x+=im.width+8
    draw.text((3,5),f"annotation={record['frame_number']} path={record['image']}",fill='black')
    c.save_png(dest,page)


def geometry_report(records, by_meta, gallery=GALLERY):
    rows=[]
    for r in records:
        n=r['frame_number'];f=by_meta[n];values=[angle(f,by_meta[g]) for g in gallery]
        nearest=min(zip(values,gallery));
        rows.append({'sequence_name':SEQ,'frame_number':n,'image':r['image'],'timestamp':r['timestamp'],
            'gallery_angles_deg':dict(zip(map(str,gallery),values)),'nearest_gallery':nearest[1],
            'min_gallery_angle_deg':nearest[0],'geometry_difficulty_proposal':difficulty(nearest[0]),
            'semantic_view_approval':'pending','recognition_difficulty_validated':False})
    return rows


def duplicate_report(records,assets,by_meta):
    pairs=[]
    for a,b in itertools.combinations(records,2):
        aa,bb=assets[c.frame_id(a)],assets[c.frame_id(b)]
        dh=bin(int(aa['metrics']['dhash'],16)^int(bb['metrics']['dhash'],16)).count('1')
        deg=angle(by_meta[a['frame_number']],by_meta[b['frame_number']]);dt=abs(a['timestamp']-b['timestamp'])
        pairs.append({'a':a['frame_number'],'b':b['frame_number'],'same_image_path':a['image']==b['image'],
            'same_RGB_sha256':a['files']['image']['sha256']==b['files']['image']['sha256'],
            'same_RGB_crop_sha256':aa['rgb_sha256']==bb['rgb_sha256'],'time_gap_seconds':dt,
            'camera_angle_deg':deg,'RGB_dhash_distance':dh,'camera_near20deg':deg<=20,
            'near_view_is_not_automatic_reject':True,'human_duplicate_decision':'pending'})
    return pairs


def propose_configuration(records,observations,assets,by_meta):
    """Evaluate every 8-query subset; hard constraints are never relaxed for 3+8."""
    by={r['frame_number']:r for r in records};obs={o['frame_number']:o for o in observations}
    usable=sorted(n for n,o in obs.items() if o['rgb_proposal']=='candidate' and not o.get('near_duplicate_of'))
    if not set(GALLERY).issubset(usable):return {'status':'insufficient_gallery','human_approved':False},[]
    queries=[n for n in usable if n not in GALLERY];span=max(f['frame_timestamp'] for f in by_meta.values())-min(f['frame_timestamp'] for f in by_meta.values())
    gap=span*.05
    def valid_pair(a,b):
        return (abs(by[a]['timestamp']-by[b]['timestamp'])+1e-9>=gap and
                by[a]['files']['image']['sha256']!=by[b]['files']['image']['sha256'] and
                bin(int(assets[c.frame_id(by[a])]['metrics']['dhash'],16)^int(assets[c.frame_id(by[b])]['metrics']['dhash'],16)).count('1')>6)
    if not all(valid_pair(a,b) for a,b in itertools.combinations(GALLERY,2)):raise ValueError('duplicate Gallery')
    variants=[]
    for qq in itertools.combinations(queries,8):
        if not all(valid_pair(a,b) for a,b in itertools.combinations(GALLERY+list(qq),2)):continue
        bins=Counter(difficulty(min(angle(by_meta[q],by_meta[g]) for g in GALLERY)) for q in qq)
        # Balanced difficulty is preferred, while per-image visual suitability is mandatory.
        balance=min(bins.get(b,0) for b in ('Easy','Medium','Hard'))
        quality=sum(obs[q].get('quality_priority',0) for q in qq)
        score=(balance,quality,-max(bins.values()),-sum(q in (173,185) for q in qq),qq)
        variants.append((score,qq,bins))
    if not variants:return {'status':'insufficient_quality_time_or_duplicates','gallery_proposal':GALLERY,'query_proposal':[],
                             'human_approved':False,'minimum_time_gap_seconds':gap},[]
    variants.sort(key=lambda v:v[0],reverse=True);_,qq,bins=variants[0]
    chosen=GALLERY+list(qq);paired=[n for n in chosen if obs[n]['mask_proposal']=='candidate' and assets[c.frame_id(by[n])]['mask_integrity']=='passed']
    result={'status':'proposal_only','gallery_proposal':GALLERY,'query_proposal':list(qq),'difficulty_proposal_counts':dict(bins),
        'minimum_time_gap_seconds':gap,'valid_8query_variants':len(variants),'RGB_proposal_frames':len(chosen),
        'paired_mask_proposal_frames':len(paired),'paired_mask_ids':paired,'identity_status':'pending',
        'physical_group':None,'split':None,'human_approved':False,'final_export_permitted':False}
    result['mask_subset_gallery_count']=sum(n in GALLERY for n in paired)
    result['mask_subset_query_count']=sum(n not in GALLERY for n in paired)
    result['mask_subset_G3_Q8_count_possible']=(result['mask_subset_gallery_count']==3 and result['mask_subset_query_count']>=8)
    shortlist=[{'queries':list(q),'bins':dict(b),'score_quality':s[1]} for s,q,b in variants[:5]]
    return result,shortlist


def sheet(output, name, entries,assets,notes):
    font=ImageFont.load_default(size=15);small=ImageFont.load_default(size=11)
    page=Image.new('RGB',(1600,70+len(entries)*380),'white');d=ImageDraw.Draw(page)
    d.text((8,8),notes,fill='black',font=font)
    for i,(label,ids) in enumerate(entries):
        y=65+i*380;d.text((8,y),label,fill='black',font=font)
        for j,n in enumerate(ids):
            a=assets[f'{SEQ}:{n}'];x=j*400
            with Image.open(output/a['rgb_file']) as image:page.paste(ImageOps.contain(image,(385,282)),(x+5,y+25))
            d.text((x+5,y+307),f"id={n} {Path(a['image']).name}",fill='black',font=font)
            for line,text in enumerate(textwrap.wrap(a['image'],width=53)):
                d.text((x+5,y+325+line*14),text,fill='black',font=small)
            d.text((x+5,y+357),f"ROI={a['params']['padded_xyxy']}",fill='black',font=small)
    path=output/name;path.parent.mkdir(parents=True,exist_ok=True);page.save(path,quality=94)
    return {'file':name,'sha256':c.p.digest(path.read_bytes()),'rows':[{'label':l,'frames':ns} for l,ns in entries]}


def preserve_identity_review(path, rows):
    """This focused schema uses a source-RGB list, not the legacy pair-image fields."""
    fields=list(rows[0]);expected={(r['sequence_a'],r['sequence_b']):r for r in rows}
    if path.exists():
        previous=c.legacy.csv_rows(path)
        if not previous or list(previous[0])!=fields or len(previous)!=len(rows):raise ValueError('focused identity review schema changed')
        if {(r['sequence_a'],r['sequence_b']) for r in previous}!=set(expected):raise ValueError('focused identity pairs changed')
        for row in previous:
            if row['source_RGB']!=expected[(row['sequence_a'],row['sequence_b'])]['source_RGB']:
                raise ValueError('focused identity source images or hashes changed')
            if row['human_relation'] not in ('pending','uncertain','same','different') or row['identity_status'] not in ('pending','reviewed'):
                raise ValueError('invalid human identity decision')
        return
    c.inspection.write_csv(path,fields,rows)


def identity_materials(args, output):
    """Only the requested three pairs; reuse selected RGBs, never infer physical IDs."""
    a,b,d='188_20330_37693',SEQ,'247_26504_52260'
    chosen={a:[1,62,109],b:[1,73,122],d:[1,59,128]}
    all_records=c.p.read_json(args.source_root/'inspection/proposed-frames.json')
    by={(r['sequence_name'],r['frame_number']):r for r in all_records};images={};refs={}
    for seq,nn in chosen.items():
        for n in nn:
            r=by[(seq,n)];image,check=c.verified_rgb(args.source_root,r)
            images[(seq,n)]=image;refs[(seq,n)]={'image':r['image'],'sha256':check['sha256']}
    descriptions={
        (a,b):('첫 후보 상단 포켓 윗선/가로 지퍼는 직선에 가깝고, 대상은 작은 위 포켓과 큰 아래 포켓의 곡선형 테두리. 고정 봉제선·지퍼 경로 차이를 원본 정면에서 교차 관찰.',
               '두 배지는 가로형이나 색·내부무늬만으로 다른 실물을 확정하지 않음. 위치·부착 형태는 보조 근거.',
               '후면 외부 레일/모서리 부품과 대상의 성형 손잡이·후면 홈을 대조. 손잡이 펼침/접힘 자체는 차이 근거에서 제외. 하부는 어두워 바퀴 세부 차이를 확정하지 않음.'),
        (b,d):('대상은 작은 위쪽 곡선 포켓/큰 아래 곡선 포켓, 247은 다른 포켓 비율과 U형 테두리/지퍼 모서리가 보임. 두 개처럼 보이는 전면 포켓 수만으로는 차이가 아님.',
               '대상은 가로 직사각형 판 형태, 247은 밝은 타원형 배지 형태가 보임. 원근·345×628 해상도 한계를 함께 기록.',
               '대상의 후면 손잡이와 두 홈은 확인되지만 247 후면은 어두워 고정 부품/바퀴의 결정적 대조는 불확실. 영구 구조 차이는 전면 근거가 중심.'),
        (a,d):('첫 후보의 직선형 상단 가로 지퍼/포켓과 247의 둥근 테두리·전면 포켓 비율이 다르게 보임. 동일 방향 여러 RGB에서 봉제/지퍼 위치를 확인할 필요.',
               '가로 직사각형 배지 내부 원형 표식 vs 밝은 타원 배지로 보임. 색상이나 촬영 배경은 실물 근거로 사용하지 않음.',
               '첫 후보 후면 레일과 247 후면을 비교했지만 247 역광으로 후면/바퀴 구조는 보류. 인출 손잡이 길이·전개 상태를 영구 차이로 사용하지 않음.')}
    rows=[];inventory=[]
    for (sa,sb),(pocket,badge,back) in descriptions.items():
        canvas=Image.new('RGB',(1600,1090),'white');draw=ImageDraw.Draw(canvas);font=ImageFont.load_default(size=15)
        draw.text((8,8),f'{sa} vs {sb} | RGB only / fixed structure evidence | ALL IDENTITY PENDING',fill='black',font=font)
        paths=[]
        for side,seq in enumerate((sa,sb)):
            for j,n in enumerate(chosen[seq]):
                image=images[(seq,n)];x=j*530;y=50+side*510
                canvas.paste(ImageOps.contain(image,(515,435)),(x+5,y))
                ref=refs[(seq,n)];paths.append(ref)
                draw.text((x+5,y+440),f'{seq} annotation={n}',fill='black',font=font)
                draw.text((x+5,y+460),Path(ref['image']).name,fill='black',font=font)
        name=f'identity/{sa}--{sb}.jpg';dest=output/name;dest.parent.mkdir(parents=True,exist_ok=True);canvas.save(dest,quality=94)
        inventory.append({'file':name,'sha256':c.p.digest(dest.read_bytes()),'source_RGB':paths})
        rows.append({'sequence_a':sa,'sequence_b':sb,'ai_relation':'different_evidence','pocket_evidence':pocket,
            'badge_evidence':badge,'handle_back_wheel_evidence':back,
            'limitations':'AI 보조 고정 구조 근거; 실물 식별 확정 아님. 247 후면/하부 역광·저해상도, 사용에 따른 개조·동일 모델 중복도 사진만으로 해소 못함.',
            'source_RGB':json.dumps(paths,sort_keys=True),'identity_status':'pending','human_relation':'pending',
            'physical_group_a':'','physical_group_b':'','hard_negative_with':'','reviewer':'','reviewed_at':''})
    c.inspection.write_csv(args.report_dir/'identity-evidence-proposals.csv',list(rows[0]),rows)
    preserve_identity_review(args.report_dir/'user-identity-review.csv',rows)
    return inventory


def focused_review_template(records, previous, observations):
    """Retain actual prior human fields; AI ROI coordinates never overwrite a manual ROI."""
    human={c.legacy.key(r):{'previous_v2_review':previous.get(c.legacy.key(r)),
                           'new_frame':c.legacy.key(r) not in previous} for r in records}
    rows=c.template(records,human)
    mutable=['x0','y0','x1','y1','roi_mode','view_label','role','physical_group','reviewer','reviewed_at']
    for field in c.STATUSES:mutable.extend([f'{field}_status',f'{field}_source',f'{field}_evidence'])
    for row in rows:
        old=previous.get(c.legacy.key(row))
        if old:
            for field in mutable:row[field]=old[field]
        if not any(row[k] for k in ('x0','y0','x1','y1')):
            for key,value in zip(('x0','y0','x1','y1'),observations[int(row['frame_number'])]['proposed_roi_xyxy']):row[key]=str(value)
    return rows


def render(args):
    validate_frozen_inputs(args)
    records,roots=source_records(args);frames=load_frames(args.source_root);by_meta={f['frame_number']:f for f in frames}
    c.legacy.validate_metadata_correspondence(records,frames)
    observations=c.p.read_json(args.observations)
    if len(observations)!=len(records) or {o['frame_number'] for o in observations}!={r['frame_number'] for r in records}:raise ValueError('observations need exact focused frame IDs')
    obs={o['frame_number']:o for o in observations}
    if any(o['rgb_proposal'] not in ('candidate','pending','reject') or o['mask_proposal'] not in ('candidate','pending','reject') for o in observations):raise ValueError('AI proposals cannot approve human statuses')
    old_records=c.p.read_json(args.source_root/'inspection/proposed-frames.json')
    review=c.validate_review(c.legacy.csv_rows(args.previous_report/'frame-review.v2.csv'),old_records)
    rois=c.legacy.keyed(c.legacy.csv_rows(args.previous_report/'roi-proposals.v2.csv'),old_records)
    # Changes to human inputs/AI observations produce new derived folders. Existing versions stay intact.
    revision=c.p.digest((args.report_dir/'metadata-plan.json').read_bytes()+args.observations.read_bytes())[:20]
    output=args.data_root/'inspection'/revision;output.mkdir(parents=True,exist_ok=True);assets={};roirows=[]
    indexes={root:c.p.indexes(root) for root in set(roots.values())}
    for r in records:
        n=r['frame_number'];root=roots[c.frame_id(r)];image,check=c.verified_rgb(root,r,indexes[root])
        k=c.legacy.key(r);old=review.get(k)
        user_roi=old is not None and all(old[f] for f in ('x0','y0','x1','y1'))
        before_row=old if user_roi else rois.get(k)
        proposed={f:str(v) for f,v in zip(('x0','y0','x1','y1'),obs[n]['proposed_roi_xyxy'])}
        if before_row is None:before_row=proposed
        before,before_params=c.rgb_crop(image,before_row)
        # Preserve the active user ROI; proposed alternatives remain a separate artifact.
        after,params=c.rgb_crop(image,proposed);assert_points_preserved(params,obs[n]['visible_RGB_points'])
        name=f'frames/{n}';before_file=name+'-before.png';after_file=name+'-proposed-RGB.png'
        c.save_png(output/before_file,before);derived=c.save_png(output/after_file,after)
        native_compare(image,before,after,r,output/(name+'-native-comparison.png'))
        asset={'frame_number':n,'image':r['image'],'mask':r['mask'],'source_root':root.name,'source_checks':check,
            'params':params,'before_params':before_params,'user_ROI_exists':user_roi,'user_ROI_overwritten':False,
            'rgb_file':after_file,'before_rgb_file':before_file,'native_comparison':name+'-native-comparison.png',
            'rgb_sha256':derived['sha256'],'metrics':c.rgb_metrics(after),'mask_integrity':'unavailable',
            'rgb_proposal':obs[n]['rgb_proposal'],'mask_proposal':obs[n]['mask_proposal'],
            'visual_evidence':obs[n]['RGB_evidence'],'roi_evidence':obs[n]['ROI_evidence'],
            'feature_points_containment':'passed_for_recorded_points_only','source_boundary_issue':obs[n]['source_boundary_issue'],
            'human_status':'pending','identity_status':'pending'}
        try:
            masked,mc=c.mask_crop(root,r,image,params,indexes[root])
            asset.update(mask_integrity='passed',mask_file=name+'-proposed-Mask.png',mask_checks=mc,
                         mask_derived=c.save_png(output/(name+'-proposed-Mask.png'),masked))
        except (ValueError,OSError,KeyError) as exc:asset['mask_error']=str(exc)
        assets[c.frame_id(r)]=asset
        roirows.append({'sequence_name':SEQ,'frame_number':n,'image':r['image'],'before_roi_xyxy':before_params['source_xyxy'],
            'proposed_roi_xyxy':params['source_xyxy'],'before_padded_xyxy':before_params['padded_xyxy'],
            'proposed_padded_xyxy':params['padded_xyxy'],'changed':params!=before_params,'reason':obs[n]['ROI_evidence'],
            'source':'Codex_RGB_native_AI_proposal','human_decision':'pending','user_ROI_overwritten':False})
    geometry=geometry_report(records,by_meta);duplicates=duplicate_report(records,assets,by_meta)
    config,variants=propose_configuration(records,observations,assets,by_meta)
    c.p.save_json(args.report_dir/'configuration-proposals.json',{'preferred':config,'other_valid_subsets':variants,
                    'original_gallery':GALLERY,'original_queries':QUERIES,'identity_status':'pending','split':None,'human_approved':False})
    c.p.save_json(args.report_dir/'crop-audit.json',list(assets.values()))
    c.p.save_json(args.report_dir/'geometry-analysis.json',{'contract':DIFFICULTY,'frames':geometry,'all_pair_diagnostics':duplicates})
    c.inspection.write_csv(args.report_dir/'roi-change-proposals.csv',list(roirows[0]),roirows)
    template=focused_review_template(records,review,obs)
    c.write_review(args.report_dir/'user-frame-review.csv',template,records)
    inventory=[]
    for start in range(0,len(GALLERY+QUERIES),4):
        ids=(GALLERY+QUERIES)[start:start+4]
        inventory.append(sheet(output,f'original11-{start//4+1}.jpg',[('existing11: current proposed RGB ROIs',ids)],assets,'Existing11; ROI proposals need human approval; full-resolution comparisons linked in index'))
    comparisons=[('111 Easy alternative; 94 proximity also inspect',[122,111,103,94]),
                 ('173 opposite-front-side vs24; geometry Hard, not automatic duplicate',[24,173,162,146]),
                 ('185 vs24; geometry Hard despite same front; compare quality',[24,185,193,36]),
                 ('supporting side and old alternatives; source clipping inspect',[43,49,54,13])]
    for i,row in enumerate(comparisons,1):inventory.append(sheet(output,f'query-comparison-{i}.jpg',[row],assets,'RGB comparison; AI proposal only. Annotation IDs and actual filenames shown.'))
    if config['status']=='proposal_only':
        ids=config['gallery_proposal']+config['query_proposal']
        for start in range(0,len(ids),4):inventory.append(sheet(output,f'preferred-{start//4+1}.jpg',[('G3/Q8 proposal; identity pending',ids[start:start+4])],assets,'Proposed input images; no final roles or split approval'))
    paired_ids=[];draft=[]
    if config['status']=='proposal_only':
        for n in config['gallery_proposal']+config['query_proposal']:
            r=next(r for r in records if r['frame_number']==n);a=assets[c.frame_id(r)]
            draft.append({'image_id':c.frame_id(r),'image':r['image'],'rgb_sha256':r['files']['image']['sha256'],
                'physical_group':None,'role':'Gallery' if n in GALLERY else 'Query','split':None,'unknown':None,
                'roi':a['params'],'crop_directory':str(output.relative_to(args.data_root)),
                'rgb_crop':a['rgb_file'],'mask_crop':a.get('mask_file'),'model':c.CONTRACT['model'],
                'preprocessing':c.CONTRACT['preprocessing'],'human_approved':False,'identity_status':'pending'})
            if n in config['paired_mask_ids']:paired_ids.append(c.frame_id(r))
    matched=c.matched_comparison(draft,paired_ids) if paired_ids else {'rgb_subset':[],'mask_subset':[]}
    c.p.save_json(args.report_dir/'matched-draft-inputs.json',{'RGB_A_proposal':draft,'matched_B_proposal':matched,
                'human_approved':False,'final_export_permitted':False,'inference_executed':False})
    rows=[];geo={g['frame_number']:g for g in geometry}
    for r in records:
        n=r['frame_number'];a=assets[c.frame_id(r)]
        rows.append({'sequence_name':SEQ,'frame_number':n,'image':r['image'],'mask':r['mask'],
            'old_role':'Gallery' if n in GALLERY else ('Query' if n in QUERIES else 'Unscheduled'),
            'role_proposal':'Gallery' if n in config.get('gallery_proposal',[]) else ('Query' if n in config.get('query_proposal',[]) else 'Reserve'),
            'rgb_proposal':obs[n]['rgb_proposal'],'mask_proposal':obs[n]['mask_proposal'],
            'geometry_difficulty_proposal':geo[n]['geometry_difficulty_proposal'],'min_gallery_angle_deg':geo[n]['min_gallery_angle_deg'],
            'view_observation':obs[n]['view'],'quality_evidence':obs[n]['RGB_evidence'],
            'mask_evidence':obs[n]['mask_evidence'],'ROI_evidence':obs[n]['ROI_evidence'],
            'human_decision':'pending','identity_status':'pending','physical_group':''})
    c.inspection.write_csv(args.report_dir/'frame-proposals.csv',list(rows[0]),rows)
    comparison_rows=[]
    for new in c.p.read_json(args.report_dir/'metadata-plan.json')['selected']:
        n=new['frame_number'];old=new['replacement_for'];old_r=next(r for r in records if r['frame_number']==old)
        comparison_rows.append({'old_query':old,'candidate':n,'old_image':old_r['image'],'candidate_image':new['image'],
            'old_angle_to_Gallery_deg':geo[old]['min_gallery_angle_deg'],'candidate_angle_to_Gallery_deg':geo[n]['min_gallery_angle_deg'],
            'old_geometry_label':geo[old]['geometry_difficulty_proposal'],'candidate_geometry_label':geo[n]['geometry_difficulty_proposal'],
            'candidate_RGB':obs[n]['rgb_proposal'],'candidate_mask':obs[n]['mask_proposal'],
            'old_retained_in_proposal':old in config.get('query_proposal',[]),'candidate_selected_in_proposal':n in config.get('query_proposal',[]),
            'evidence':obs[n]['RGB_evidence'],'tradeoff':'기하 시점만으로 품질 우수/독립 Query를 확정하지 않음. 시간·해시 및 전체 8장 구성을 함께 확인.',
            'human_decision':'pending'})
    c.inspection.write_csv(args.report_dir/'query-replacement-comparison.csv',list(comparison_rows[0]),comparison_rows)
    parts=['<!doctype html><meta charset="utf-8"><title>MyCarrier first carrier review</title><style>body{font:16px system-ui;margin:24px;max-width:1200px}img{max-width:100%}td{padding:7px;border:1px solid #aaa}table{border-collapse:collapse}</style>',
           '<h1>188_20349_38443 · 첫 캐리어 정밀 검수 · 최종 승인 아님</h1>',
           '<p>최소 확인: ROI 변경 94/111/122, Query 대체 비교 3행(111/173/185), 구조 비교3쌍. 기존 판정은 보존합니다. 같은 전면이어도 다른 사선일 수 있습니다. 카메라 난이도는 proxy이며 사람이 실제 면/품질과 함께 확인해야 합니다.</p>',
           f'<p>Gallery 제안 {html.escape(str(config.get("gallery_proposal",[])))} · Query 제안 {html.escape(str(config.get("query_proposal",[])))} · 모든 identity pending.</p>']
    for item in inventory:
        file=html.escape(item['file']);parts.append(f'<p><a href="{file}">{file}</a></p>')
    parts.append('<h2>원본 확대·ROI 전후·RGB/Mask 분리</h2><table><tr><th>ID/path</th><th>자료</th><th>검수 근거</th></tr>')
    for r in records:
        a=assets[c.frame_id(r)];source_rel=os.path.relpath(roots[c.frame_id(r)]/r['image'],output)
        parts.append(f'<tr><td>{r["frame_number"]}<br>{html.escape(r["image"])}</td><td><a href="{html.escape(source_rel)}">원본</a> / <a href="{html.escape(a["native_comparison"])}">1:1 ROI 전후</a> / <a href="{html.escape(a["rgb_file"])}">RGB</a>'+
                     (f' / <a href="{html.escape(a["mask_file"])}">Mask</a>' if a.get('mask_file') else '')+
                     f'</td><td>{geo[r["frame_number"]]["min_gallery_angle_deg"]:.2f}° → Gallery {geo[r["frame_number"]]["nearest_gallery"]}, {geo[r["frame_number"]]["geometry_difficulty_proposal"]} (proxy)<br>{html.escape(obs[r["frame_number"]]["RGB_evidence"])}<br>{html.escape(obs[r["frame_number"]]["ROI_evidence"])}</td></tr>')
    parts.append('</table><h2>실물 고정 구조 비교 · 모두 pending</h2>')
    identity_inventory=identity_materials(args,output)
    for item in identity_inventory:
        parts.append(f'<p><a href="{html.escape(item["file"])}">{html.escape(item["file"])}</a></p>')
    c.p.save_json(output/'identity-inventory.json',identity_inventory)
    parts.append('<h3>기존 실물 비교 자료 재사용</h3>')
    for path in sorted((args.source_root/'final-preparation/identity-focus').glob('*.jpg')):
        parts.append(f'<p><a href="{html.escape(os.path.relpath(path,output))}">{html.escape(path.name)}</a></p>')
    (output/'index.html').write_text('\n'.join(parts),encoding='utf-8')
    c.p.save_json(output/'sheet-inventory.json',inventory)
    summary={'sequence_name':SEQ,'existing_original11_checked':11,'existing_extra_checked':2,
        'new_RGB_checked':sum(roots[c.frame_id(r)]==args.data_root for r in records),
        'new_masks_checked':sum(a['source_root']==args.data_root.name and a['mask_integrity']=='passed' for a in assets.values()),
        'RGB_candidate_proposals':sum(o['rgb_proposal']=='candidate' and not o.get('near_duplicate_of') for o in observations),
        'RGB_mask_candidate_proposals':sum(o['rgb_proposal']==o['mask_proposal']=='candidate' and not o.get('near_duplicate_of')
            and assets[f'{SEQ}:{o["frame_number"]}']['mask_integrity']=='passed' for o in observations),
        'ROI_changes_proposed':sum(r['changed'] for r in roirows),'proposed_configuration':config,
        'review_page':str(output/'index.html'),'contact_sheets':len(inventory),'human_final_approved_groups':0,
        'final_Gallery_Query_split_created':False,'inference_executed':False}
    c.p.save_json(args.report_dir/'readiness.json',summary);return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['plan','download','render'])
    parser.add_argument('--source-root',type=Path,default=c.p.REPO/'datasets/co3dv2-approved-inspection')
    parser.add_argument('--data-root',type=Path,default=c.p.REPO/'datasets/co3dv2-first-carrier')
    parser.add_argument('--previous-report',type=Path,default=c.p.HERE/'reports/rgb-transition')
    parser.add_argument('--report-dir',type=Path,default=c.p.HERE/'reports/first-carrier')
    parser.add_argument('--observations',type=Path,default=c.p.HERE/'reports/first-carrier/native-observations.json')
    parser.add_argument('--stop-after',type=int)
    args=parser.parse_args();args.data_root.mkdir(parents=True,exist_ok=True)
    lock=args.data_root/'cli.lock';owned=False
    try:
        if args.source_root.resolve()==args.data_root.resolve():raise ValueError('new focused data root required')
        if any((args.source_root/n).exists() for n in ('cli.lock','download.lock')):raise ValueError('source active; wait before inspection')
        with lock.open('x') as f:f.write(str(os.getpid()))
        owned=True;result={'plan':plan,'download':download,'render':render}[args.command](args)
        print(json.dumps(result if args.command=='render' else {'stage':args.command,'status':'passed'},sort_keys=True));return 0
    except (ValueError,OSError,KeyError,RuntimeError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 1
    finally:
        if owned:lock.unlink(missing_ok=True)


if __name__=='__main__':raise SystemExit(main())
