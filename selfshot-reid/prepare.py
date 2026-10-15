"""Read-only self-shot originals, explicit identity evidence and reviewable RGB ROIs.

This stage never loads a model. check-ready fails before inference when labels
or usable crops are unresolved. Existing CO3D files are only imported, not changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO/'co3dv2-reid'))
import crop_evaluation as crops

CONFIRMED = {
    'MC_014_015_BLACK_SOFT': 'User confirmed folders 14 and 15 depict the same physical suitcase, different angles; never negative/unknown relative to each other.',
    'MC_005_NAVY_SMALL': 'User confirmed the solo navy suitcase equals the small suitcase in the navy two-size photographs.',
    'MC_005_NAVY_LARGE': 'User confirmed the large navy suitcase is a different physical object from the small navy suitcase.',
    'MC_005_GRAY_SMALL': 'User reply2026-10-15: all four gray photographs show the same small/large physical pair; gray differs from navy.',
    'MC_005_GRAY_LARGE': 'User reply2026-10-15: all four gray photographs show the same small/large physical pair; large differs from small and navy.',
}
MANIFEST_FIELDS = ['image_id','source_folder','source_filename','source_path','source_type','physical_id',
    'candidate_physical_id','model_family','color','size_variant','view_label','capture_session','source_video_id',
    'source_video_evidence','object_count','bbox_xyxy','rgb_quality','identity_confidence','identity_evidence',
    'review_status','sha256','crop_sha256','crop_path','oriented_size_wh','exif_orientation','capture_datetime',
    'roi_source','roi_evidence','quality_evidence','incidental_carriers','crop_parameters']
IDENTITY_FIELDS = ['candidate_physical_id','physical_id','status','source_folders','evidence','reviewer','reviewed_at']
ROI_REVIEW_FIELDS = ['image_id','source_sha256','x0','y0','x1','y1','roi_status','rgb_status','evidence','reviewer','reviewed_at']
PROTOCOL = {
    'schema': 1, 'dataset': 'selfshot_drive', 'model': 'facebook/dinov2-base', 'frozen': True,
    'feature': 'L2 normalized last_hidden_state[:,0,:] CLS; cosine similarity',
    'primary_preprocessing': {'id':'selfshot_letterbox224_v1','size':224,'interpolation':'BICUBIC',
        'preserve_aspect':True,'background_rgb':[128,128,128],
        'normalization_mean':[.485,.456,.406],'normalization_std':[.229,.224,.225]},
    'baseline_comparison': 'resize short side256/center224 is a different experiment; do not mix scores',
    'gallery_order': ['registration_photo before photo_original before video_crop',
        'exact front before composite front before side before back before top',
        'single-target before multi-target at equal view rank', 'source filename then image_id'],
    'gallery_selection_before_embedding': True, 'paired_gallery_counts':[1,2],
    'paired_query_rule':'use the same eligible physical IDs and queries after removing BOTH gallery images in both arms',
    'paired_matching':['normalized mean embedding','max similarity'],
    'source_SHA_must_be_disjoint_between_gallery_and_query':True,
    'same_source_multiple_object_rois': 'may compare two IDs but never put that source SHA on both Gallery and Query sides',
    'source_video_labels': 'filename-derived provisional group, not verified independent video/session',
    'threshold': {'fit':'validation only','test':'fixed; no optimization on test','value':None},
    'hard_negative': 'confirmed different physical IDs; margin=best true-ID gallery cosine minus highest other-ID gallery cosine',
    'hard_positive': 'confirmed same physical ID with low cosine or poor true-ID rank; include14/15 if quality allows',
    'mining_bias':'post-hoc analysis only; never generalize mined subset accuracy to the full population',
    'identity_pending_is_not_ground_truth':True,'fine_tuning':False,
    'execution_evidence':'environment.json and evaluation-results.json; this file is a protocol contract',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')


def rows_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);rows=list(reader)
    if any(None in r or any(v is None for v in r.values()) for r in rows):raise ValueError('malformed CSV')
    return rows


def csv_out(path, fields, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def preserve_review(path, fields, expected, key, immutable):
    if not path.exists():csv_out(path,fields,expected);return expected
    rows=rows_csv(path);old={r[key]:r for r in rows};new={r[key]:r for r in expected}
    if not rows or list(rows[0])!=fields or len(old)!=len(rows) or set(old)!=set(new):raise ValueError('review IDs/schema changed; use new version')
    for k,r in old.items():
        if any(r[f]!=new[k][f] for f in immutable):raise ValueError('review source identity changed; preserve input and use new version')
    return rows


def identity_for(folder, size='single'):
    number=int(re.match(r'캐리어(\d+)',folder)[1])
    if number in (14,15):return 'MC_014_015_BLACK_SOFT'
    if number==5:
        color='NAVY' if '네이비' in folder else 'GRAY'
        if size not in ('small','large'):raise ValueError('05 requires explicit object size/ROI')
        return f'MC_005_{color}_{size.upper()}'
    return f'MC_{number:03d}'


def validate_identities(rows):
    if len({r['candidate_physical_id'] for r in rows})!=len(rows):raise ValueError('duplicate identity review rows')
    mapping={}
    for r in rows:
        if r['status'] not in ('pending','confirmed','exclude'):raise ValueError('invalid identity status')
        if r['status']=='confirmed':
            if not r['physical_id'] or not r['evidence'] or not r['reviewer'] or not r['reviewed_at']:raise ValueError('confirmed identity needs source/reviewer/date')
            if r['candidate_physical_id'] in CONFIRMED and r['physical_id']!=r['candidate_physical_id']:raise ValueError('user-confirmed relation cannot be silently relabeled')
            mapping[r['candidate_physical_id']]=r['physical_id']
        elif r['physical_id']:raise ValueError('pending/excluded identity cannot be ground truth')
    if mapping.get('MC_005_NAVY_SMALL')==mapping.get('MC_005_NAVY_LARGE') and 'MC_005_NAVY_SMALL' in mapping:raise ValueError('navy sizes must be different physical objects')
    navy={mapping[k] for k in mapping if k.startswith('MC_005_NAVY')}
    if any(v in navy for k,v in mapping.items() if k.startswith('MC_005_GRAY')):raise ValueError('gray/navy are different physical objects')
    if 'MC_005_GRAY_SMALL' in mapping and mapping.get('MC_005_GRAY_LARGE')==mapping['MC_005_GRAY_SMALL']:raise ValueError('co-occurring gray sizes cannot merge')
    return mapping


def normalized_roi(box, size):
    if len(box)!=4 or not all(isinstance(v,(int,float)) and np.isfinite(v) for v in box):raise ValueError('invalid normalized ROI')
    a,b,x,y=box
    if not 0<=a<x<=1 or not 0<=b<y<=1:raise ValueError('ROI outside oriented RGB')
    w,h=size;return [round(a*w),round(b*h),round(x*w),round(y*h)]


def rgb_roi(image, box, safe_region=None):
    row=dict(zip(('x0','y0','x1','y1'),box));params=crops.bbox(row,image.size)
    if safe_region is not None:
        a,b,x,y=params['padded_xyxy'];sa,sb,sx,sy=safe_region
        if not sa<=box[0]<box[2]<=sx or not sb<=box[1]<box[3]<=sy:raise ValueError('safe ROI must contain the whole proposed target bbox')
        params['padded_xyxy']=[max(a,sa),max(b,sb),min(x,sx),min(y,sy)]
        params['neighbor_exclusion_xyxy']=safe_region
    return image.crop(params['padded_xyxy']),params


def letterbox(image, size=224):
    # Freeze this before any model results. Native ROI PNGs remain unresized.
    canvas=Image.new('RGB',(size,size),(128,128,128))
    t=ImageOps.contain(image,(size,size),Image.Resampling.BICUBIC)
    canvas.paste(t,((size-t.width)//2,(size-t.height)//2));return canvas


def source_kind(name):
    return 'video_crop' if '영상크롭' in name else ('registration_photo' if '등록사진' in name else 'photo_original')


def verify_original(root, item):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',item['id']):raise ValueError('invalid source file ID')
    path=root/'originals'/(item['id']+'.jpg');data=path.read_bytes()
    if len(data)!=int(item['size']):raise ValueError('original byte size changed')
    with Image.open(io.BytesIO(data)) as original:
        original.load();exif=original.getexif();orientation=int(exif.get(274,1));capture=exif.get(36867,'')
        image=ImageOps.exif_transpose(original).convert('RGB')
    return image,sha(data),orientation,str(capture)


def import_local(root, report, source_dir=None):
    """Rebuild the ignored originals/cache from tracked metadata and verified local JPGs."""
    metadata_bytes=(report/'source-metadata.json').read_bytes();metadata=json.loads(metadata_bytes)
    expected={r['drive_file_id']:r for r in rows_csv(report/'source-inventory.csv')}
    if set(expected)!={r['id'] for r in metadata['files']}:raise ValueError('source inventory metadata mismatch')
    root.mkdir(parents=True,exist_ok=True);(root/'originals').mkdir(exist_ok=True)
    candidates={};results=[];reused=0
    # Do not scan/download MOV or copy arbitrary local files.
    if source_dir is not None:
        for p in sorted(source_dir.rglob('*')):
            if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg'):
                candidates.setdefault(unicodedata.normalize('NFC',p.name),[]).append(p)
    for r in metadata['files']:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',r['id']):raise ValueError('invalid source ID')
        dest=root/'originals'/(r['id']+'.jpg');reference=expected[r['id']]
        was_existing=dest.exists()
        if dest.exists():
            if sha(dest.read_bytes())!=reference['sha256']:raise ValueError('existing original changed; preserve it and use a new data root')
            reused+=1
        else:
            matches=[p for p in candidates.get(unicodedata.normalize('NFC',r['title']),[]) if sha(p.read_bytes())==reference['sha256']]
            if not matches:raise ValueError('missing verified original: '+r['title']+'; download the exact Drive file or give --source-dir')
            if shutil.disk_usage(root).free<int(r['size'])+512*1024**2:raise ValueError('insufficient disk reserve for import')
            part=dest.with_suffix('.part');shutil.copy2(matches[0],part)
            if sha(part.read_bytes())!=reference['sha256']:raise ValueError('source changed during copy')
            part.replace(dest)
        image,h,_,_=verify_original(root,r)
        with Image.open(dest) as raw:stored_size=list(raw.size)
        results.append({'file_id':r['id'],'bytes':dest.stat().st_size,'sha256':h,
                        'stored_size_wh':stored_size,'reused':was_existing,'retrieval':'verified local original import'})
    (root/'drive-inventory.json').write_bytes(metadata_bytes)
    save_json(root/'download-verification.json',results)
    return {'verified_JPG':len(results),'reused':reused,'MOV_imported':0}


def identity_template(items, observations):
    groups={}
    for o in observations:
        item=items[o['file_id']];candidate=identity_for(item['source_folder'],o['size_variant'])
        groups.setdefault(candidate,set()).add(item['source_folder'])
    return [{'candidate_physical_id':k,'physical_id':k if k in CONFIRMED else '',
             'status':'confirmed' if k in CONFIRMED else 'pending','source_folders':';'.join(sorted(v)),
             'evidence':CONFIRMED.get(k,'Folder is a provisional candidate only; physical uniqueness not yet confirmed.'),
             'reviewer':'user_explicit_request' if k in CONFIRMED else '',
             'reviewed_at':'2026-10-15' if k in CONFIRMED else ''} for k,v in sorted(groups.items())]


def check_ready(manifest, identities, require_all=True):
    mapping=validate_identities(identities)
    unresolved=[r['candidate_physical_id'] for r in identities if r['status']=='pending']
    if require_all and unresolved:raise ValueError(f'identity confirmation pending for {len(unresolved)} candidates; stop before model evaluation')
    usable=[r for r in manifest if r['review_status']=='ready' and r['physical_id'] in mapping.values()]
    counts=Counter(r['physical_id'] for r in usable)
    if len([k for k,n in counts.items() if n>=2])<2:raise ValueError('need at least two confirmed identities with two approved RGB crops each')
    return usable


def prepare(root, report, observations_path):
    inventory=json.loads((root/'drive-inventory.json').read_text());items={r['id']:r for r in inventory['files']}
    downloads={r['file_id']:r for r in json.loads((root/'download-verification.json').read_text())}
    observations=json.loads(observations_path.read_text())
    if {r['file_id'] for r in observations}!=set(items):raise ValueError('observations must cover every original source')
    keys=[(o['file_id'],o['size_variant']) for o in observations]
    if len(set(keys))!=len(keys):raise ValueError('duplicate object annotation')
    report.mkdir(parents=True,exist_ok=True)
    identities=preserve_review(report/'identity-review.csv',IDENTITY_FIELDS,identity_template(items,observations),
        'candidate_physical_id',['candidate_physical_id','source_folders'])
    mapping=validate_identities(identities);identity_rows={r['candidate_physical_id']:r for r in identities}
    images={};manifest=[];review_template=[];counts=Counter(o['file_id'] for o in observations)
    for item in items.values():
        image,digest,orientation,capture=verify_original(root,item)
        if digest!=downloads[item['id']]['sha256']:raise ValueError('download checkpoint SHA changed')
        images[item['id']]=(image,digest,orientation,capture)
    for o in observations:
        image,digest,_,_=images[o['file_id']];box=normalized_roi(o['bbox_norm_xyxy'],image.size)
        review_template.append({'image_id':o['file_id']+':'+o['size_variant'],'source_sha256':digest,
            **dict(zip(('x0','y0','x1','y1'),map(str,box))),'roi_status':'pending','rgb_status':'pending',
            'evidence':'AI coordinates are proposals, not human approval.','reviewer':'','reviewed_at':''})
    reviews=preserve_review(report/'rgb-review.csv',ROI_REVIEW_FIELDS,review_template,'image_id',['image_id','source_sha256'])
    reviews={r['image_id']:r for r in reviews}
    for r in reviews.values():
        if r['roi_status'] not in ('pending','accept','reject') or r['rgb_status'] not in ('pending','accept','reject'):raise ValueError('invalid RGB review')
        if any(r[k]!='pending' for k in ('roi_status','rgb_status')) and not all(r[k] for k in ('evidence','reviewer','reviewed_at')):raise ValueError('human RGB decision requires reviewer/date/evidence')
    freeze={'protocol':PROTOCOL,'inventory_sha256':sha((root/'drive-inventory.json').read_bytes()),
            'observations_sha256':sha(observations_path.read_bytes()),'identity_review_sha256':sha((report/'identity-review.csv').read_bytes()),
            'rgb_review_sha256':sha((report/'rgb-review.csv').read_bytes())}
    version=sha(json.dumps(freeze,sort_keys=True).encode())[:20];output=root/'derived'/version
    output.mkdir(parents=True,exist_ok=True)
    for o in observations:
        item=items[o['file_id']];image,digest,orientation,capture=images[o['file_id']]
        candidate=identity_for(item['source_folder'],o['size_variant']);image_id=item['id']+':'+o['size_variant']
        review=reviews[image_id];box=[int(review[k]) for k in ('x0','y0','x1','y1')]
        safe=normalized_roi(o['safe_norm_xyxy'],image.size) if o.get('safe_norm_xyxy') else None
        crop,params=rgb_roi(image,box,safe);name=item['id']+'--'+o['size_variant']
        crops.save_png(output/(name+'.png'),crop);crops.save_png(output/(name+'-letterbox224.png'),letterbox(crop))
        source_video=re.search(r'영상크롭_(test\d+)',item['title'])
        view=re.search(r'_([^_]+)_\d+\.jpg$',item['title'])[1]
        row={'image_id':image_id,'source_folder':item['source_folder'],'source_filename':item['title'],
            'source_path':str(root/'originals'/(item['id']+'.jpg')),'source_type':source_kind(item['title']),
            'physical_id':mapping.get(candidate,''),'candidate_physical_id':candidate,
            'model_family':o['model_family'],'color':o['color'],'size_variant':o['size_variant'],
            'view_label':view,'capture_session':'unverified','source_video_id':source_video[1] if source_video else '',
            'source_video_evidence':'filename_only_unverified' if source_video else 'not_verified',
            'object_count':counts[o['file_id']],'bbox_xyxy':box,'rgb_quality':o['rgb_proposal'],
            'identity_confidence':identity_rows[candidate]['status'],'identity_evidence':identity_rows[candidate]['evidence'],
            'review_status':'pending','sha256':digest,'crop_sha256':sha((output/(name+'.png')).read_bytes()),
            'crop_path':str(output/(name+'.png')),'oriented_size_wh':list(image.size),'exif_orientation':orientation,
            'capture_datetime':capture,'roi_source':'Codex_RGB_visual_proposal','roi_evidence':o['roi_evidence'],
            'quality_evidence':o['quality_evidence'],'incidental_carriers':o.get('incidental_carriers','not_assessed'),
            'crop_parameters':params}
        human_accept=review['roi_status']==review['rgb_status']=='accept'
        human_reject='reject' in (review['roi_status'],review['rgb_status'])
        # An unapproved manual coordinate edit invalidates the old AI box review.
        ai_clear=(o['rgb_proposal']=='candidate' and o['roi_confidence']=='clear'
                  and box==normalized_roi(o['bbox_norm_xyxy'],image.size))
        if human_reject:row.update(rgb_quality='human_reject',review_status='excluded')
        elif candidate in mapping and (human_accept or ai_clear):row['review_status']='ready'
        row['roi_source']='human_review' if human_accept else 'Codex_RGB_visual_proposal'
        if human_accept:row.update(roi_evidence=review['evidence'],quality_evidence=review['evidence'])
        elif box!=normalized_roi(o['bbox_norm_xyxy'],image.size):row['roi_source']='manual_pending_review'
        manifest.append(row)
    pages=contact_sheets(output,manifest,images)
    save_json(output/'manifest.json',manifest);csv_out(report/'manifest.csv',MANIFEST_FIELDS,
        [{k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in manifest])
    save_json(report/'protocol.json',PROTOCOL);save_json(report/'input-freeze.json',freeze)
    summary={'status':'awaiting_identity_and_RGB_review','source_JPG':len(items),'target_object_ROIs':len(manifest),
        'candidate_identities':len(identities),'user_confirmed_identities':len(mapping),
        'identity_pending':sum(r['status']=='pending' for r in identities),
        'RGB_human_approved':sum(r['roi_status']==r['rgb_status']=='accept' for r in reviews.values()),
        'confirmed_identity_AI_RGB_ready':sum(r['review_status']=='ready' for r in manifest),
        'source_types':dict(Counter(r['source_type'] for r in manifest)),
        'AI_quality_proposals':dict(Counter(r['rgb_quality'] for r in manifest)),
        'source_bytes':sum(int(r['size']) for r in items.values()),'source_SHA_duplicate_groups':[
            [r['id'] for r in items.values() if downloads[r['id']]['sha256']==h]
            for h,n in Counter(r['sha256'] for r in downloads.values()).items() if n>1],
        'review_page':str(output/'index.html'),'contact_sheets':pages,'model_executed':False,
        'MOV_downloaded':0,'final_Gallery_Query_split_created':False,
        'object_count_definition':'target annotations per source; incidental/background carriers are NOT counted as labeled identities'}
    save_json(report/'readiness.json',summary);return summary


def contact_sheets(output, rows, images):
    font_path=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
    font=ImageFont.truetype(str(font_path),17) if font_path.exists() else ImageFont.load_default(size=15)
    pages=[]
    for start in range(0,len(rows),6):
        page=Image.new('RGB',(1500,1180),'white');draw=ImageDraw.Draw(page)
        for j,r in enumerate(rows[start:start+6]):
            im=Image.open(r['crop_path']);thumb=ImageOps.contain(im,(480,440));x=(j%3)*500;y=(j//3)*590
            page.paste(thumb,(x+(500-thumb.width)//2,y));im.close()
            draw.text((x+5,y+443),f"{start+j+1} {r['candidate_physical_id']} / {r['view_label']}",font=font,fill='black')
            draw.text((x+5,y+470),r['source_filename'][:37],font=font,fill='black')
            draw.text((x+5,y+497),f"RGB={r['rgb_quality']} identity={r['identity_confidence']}",font=font,fill='black')
            draw.text((x+5,y+524),f"bbox={r['bbox_xyxy']}",font=font,fill='black')
        name=f'RGB-{start//6+1:02d}.jpg';page.save(output/name,quality=94);pages.append(name)
    parts=['<!doctype html><meta charset="utf-8"><title>MyCarrier 자체 촬영 데이터 검수</title>',
        '<style>body{font:17px system-ui;margin:24px}img{max-width:100%}td{border:1px solid #aaa;padding:8px}table{border-collapse:collapse}</style>',
        '<h1>자체 촬영 RGB · 실물 ID 검수 · 모델 실행 전</h1>',
        '<p>확정: 14·15 동일 실물, 05 네이비 단독=작은 실물, 네이비 작은/큰은 다른 실물. 05 그레이4장도 동일한 작은/큰 한 쌍이며 네이비와 다른 실물입니다. 나머지 ID는 미확정입니다. ROI는 AI 제안과 사람 판정을 구분합니다. 폴더 수를 실물 수로 계산하지 않습니다.</p>',
        '<p>원본은 EXIF 회전만 반영합니다. 이미지에 옆으로 누운 물체를 임의 회전시키지 않습니다. 부분 잘림은 복원하지 않습니다. 영상 test 번호는 물리 ID/독립 촬영 세션이 아닙니다.</p>']
    for name in pages:parts.append(f'<p><a href="{name}">{name}</a></p>')
    parts.append('<table><tr><th>ID / 파일</th><th>확대 자료</th><th>미확인 사항</th></tr>')
    for r in rows:
        source=os.path.relpath(r['source_path'],output);crop=Path(r['crop_path']).name
        parts.append('<tr><td>'+html.escape(r['candidate_physical_id']+' / '+r['source_filename'])+
            f'</td><td><a href="{html.escape(source)}">원본</a> · <a href="{html.escape(crop)}">RGB ROI 제안</a> · '+
            f'<a href="{html.escape(crop.removesuffix(".png")+"-letterbox224.png")}">모델 입력 제안</a></td>'+
            '<td>'+html.escape(r['roi_evidence']+' '+r['quality_evidence'])+'</td></tr>')
    parts.append('</table>');(output/'index.html').write_text('\n'.join(parts),encoding='utf-8');return pages


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['import-local','prepare','check-ready'])
    parser.add_argument('--data-root',type=Path,default=REPO/'datasets/selfshot-reid')
    parser.add_argument('--report-dir',type=Path,default=HERE/'reports')
    parser.add_argument('--observations',type=Path,default=HERE/'reports/roi-observations.json')
    parser.add_argument('--confirmed-only',action='store_true',help='Explicitly exclude every pending identity; report limited population')
    parser.add_argument('--source-dir',type=Path,help='Local downloaded Drive folder; read only, JPG hash matching')
    args=parser.parse_args()
    try:
        if args.command=='import-local':print(json.dumps(import_local(args.data_root,args.report_dir,args.source_dir)))
        elif args.command=='prepare':print(json.dumps(prepare(args.data_root,args.report_dir,args.observations),ensure_ascii=False))
        else:
            summary=json.loads((args.report_dir/'readiness.json').read_text())
            manifest=json.loads((Path(summary['review_page']).parent/'manifest.json').read_text())
            usable=check_ready(manifest,rows_csv(args.report_dir/'identity-review.csv'),not args.confirmed_only)
            print(json.dumps({'ready_RGB':len(usable),'confirmed_only':args.confirmed_only}))
    except (ValueError,OSError,KeyError) as exc:print('ERROR:',str(exc),file=sys.stderr);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
