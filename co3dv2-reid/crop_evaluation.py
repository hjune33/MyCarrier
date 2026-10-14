"""Versioned RGB-first preparation. Offline, no models, no implicit human approval."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import io
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import cli as p
import prepare_evaluation as legacy
import inspect_candidates as inspection

STATUSES = ('travel', 'rgb', 'mask', 'roi', 'view', 'duplicate', 'identity')
FIELDS = ['schema_version', 'sequence_name', 'frame_number', 'image', 'mask', 'rgb_sha256',
          'width', 'height', 'x0', 'y0', 'x1', 'y1', 'roi_mode', 'view_label', 'role', 'physical_group']
for _name in STATUSES:
    FIELDS += [f'{_name}_status', f'{_name}_evidence', f'{_name}_source']
FIELDS += ['reviewer', 'reviewed_at', 'legacy_review_json']
ROI_FIELDS = ['sequence_name', 'frame_number', 'image', 'rgb_sha256', 'x0', 'y0', 'x1', 'y1', 'source', 'evidence']
CONTRACT = {'schema_version': 2, 'protocol': 'RGB_A_with_matched_RGB_Mask_B',
            'roi': {'coordinates': 'source RGB integer xyxy, half open', 'padding_fraction': .05,
                    'padding_rule': 'ceil(max(roi_width,roi_height)*fraction), minimum 1, clamp to source',
                    'aspect_ratio': 'native ROI preserved', 'mask_bbox_used': False},
            'mask': {'threshold': 128, 'background_rgb': [128, 128, 128]},
            'model': {'id': 'facebook/dinov2-base', 'frozen': True, 'inference_executed': False},
            'preprocessing': {'id': 'phase3_proposed_letterbox224_v1', 'size': 224,
                              'resize': 'BICUBIC, preserve aspect, no center crop', 'background_rgb': [128]*3,
                              'normalization_mean': [.485, .456, .406], 'normalization_std': [.229, .224, .225],
                              'phase3_adapter_implemented': False},
            'threshold': {'fit_split': 'validation', 'apply_unchanged_to': 'test', 'value': None},
            'minimum_groups': 10, 'gallery': 3, 'query_min': 8, 'query_max': 12,
            'minimum_time_fraction': .05, 'near_duplicate_dhash_distance': 6}


def frame_id(r):
    return f"{r['sequence_name']}:{int(r['frame_number'])}"


def verified_rgb(root, r, index=None):
    """Never opens a mask. Checkpoints and frozen official member identity are mandatory."""
    image, check = p.validate_file(root, r['image'])
    if check != r['files']['image']:
        raise ValueError('frozen RGB checkpoint changed')
    if r['frame_type'] == 'test_unseen' or list(reversed(image.size)) != r['size_hw']:
        raise ValueError('hidden frame or RGB metadata dimensions mismatch')
    if index is not None:
        entry = index[r['image']]
        if (check['crc32'], check['size'], check['archive']) != (entry['crc'], entry['uncompressed'], entry['archive']):
            raise ValueError('RGB central directory identity changed')
    image = image.convert('RGB')
    if not np.asarray(image).any():
        raise ValueError('black RGB placeholder')
    return image, check


def bbox(row, size, fraction=.05):
    """Manual source-pixel ROI only. No resizing, mask-derived bbox or silent fallback."""
    try:
        box = tuple(int(row[k]) for k in ('x0', 'y0', 'x1', 'y1'))
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError('source RGB ROI must contain four integer coordinates') from exc
    w, h = size
    a, b, c, d = box
    if not 0 <= a < c <= w or not 0 <= b < d <= h or not 0 <= fraction <= .25:
        raise ValueError('ROI outside source or invalid padding')
    margin = max(1, math.ceil(max(c-a, d-b)*fraction))
    padded = (max(0, a-margin), max(0, b-margin), min(w, c+margin), min(h, d+margin))
    return {'source_xyxy': list(box), 'padded_xyxy': list(padded), 'padding_pixels': margin,
            'padding_fraction': fraction, 'source_size_wh': [w, h], 'mask_bbox_used': False,
            'transform': 'native crop; no resize or rotation', 'whole_source_roi': box == (0, 0, w, h)}


def rgb_crop(image, row):
    params = bbox(row, image.size)
    return image.crop(params['padded_xyxy']), params


def mask_crop(root, r, image, params, index=None):
    mask, check = p.validate_file(root, r['mask'])
    if check != r['files']['mask'] or mask.size != image.size or mask.mode not in ('L', '1'):
        raise ValueError('mask integrity/dimensions/mode mismatch')
    if index is not None:
        entry = index[r['mask']]
        if (check['crc32'], check['size'], check['archive']) != (entry['crc'], entry['uncompressed'], entry['archive']):
            raise ValueError('mask central directory identity changed')
    binary = mask.convert('L').point(lambda v: 255 if v >= 128 else 0)
    if binary.getbbox() is None or binary.crop(params['padded_xyxy']).getbbox() is None:
        raise ValueError('empty mask in shared ROI')
    # Identical ROI and native dimensions; the only operation added is background removal.
    composite = Image.composite(image, Image.new('RGB', image.size, (128,)*3), binary)
    return composite.crop(params['padded_xyxy']), check


def rgb_metrics(image):
    gray = np.asarray(ImageOps.grayscale(image.resize((32, 32))), dtype=float)
    small = np.asarray(ImageOps.grayscale(image.resize((9, 8))))
    dh = sum(int(x) << i for i, x in enumerate((small[:, 1:] > small[:, :-1]).flat))
    sharp = float(np.var(np.diff(gray, axis=0)))
    return {'brightness': float(gray.mean()), 'sharpness': sharp, 'dhash': f'{dh:016x}',
            'ranking_score': math.log1p(sharp), 'mask_dependent': False,
            'semantic_quality': 'pending', 'proxy_only': True}


def png_bytes(image):
    stream = io.BytesIO(); image.save(stream, format='PNG'); return stream.getvalue()


def save_png(path, image):
    data = png_bytes(image); path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.part'); part.write_bytes(data); part.replace(path)
    with Image.open(path) as decoded:
        decoded.load()
        if decoded.size != image.size or decoded.tobytes() != image.tobytes():
            raise ValueError('derived PNG decode mismatch')
    return {'sha256': p.digest(data), 'size_wh': list(image.size), 'bytes': len(data)}


def template(records, human):
    """Additive migration: combined legacy decisions stay raw, never infer RGB or mask pass."""
    rows = []
    for r in sorted(records, key=legacy.key):
        row = {k: '' for k in FIELDS}
        row.update(schema_version='2', sequence_name=r['sequence_name'], frame_number=str(r['frame_number']),
                   image=r['image'], mask=r['mask'], rgb_sha256=r['files']['image']['sha256'],
                   width=str(r['size_hw'][1]), height=str(r['size_hw'][0]), roi_mode='RGB_manual',
                   role='Pending', legacy_review_json=json.dumps(human[legacy.key(r)], ensure_ascii=False, sort_keys=True))
        for field in STATUSES: row[f'{field}_status'] = 'pending'
        rows.append(row)
    return rows


def validate_review(rows, records, expected=None):
    checked = legacy.keyed(rows, records)
    by_record = {legacy.key(r): r for r in records}
    frozen = {legacy.key(r): r for r in expected} if expected is not None else None
    for k, row in checked.items():
        r = by_record[k]
        if set(row) != set(FIELDS) or row['schema_version'] != '2' or row['rgb_sha256'] != r['files']['image']['sha256']:
            raise ValueError('versioned review schema/source hash mismatch')
        if (row['width'], row['height']) != (str(r['size_hw'][1]), str(r['size_hw'][0])):
            raise ValueError('review source dimensions mismatch')
        if frozen is not None and row['legacy_review_json'] != frozen[k]['legacy_review_json']:
            raise ValueError('legacy human decision must be preserved verbatim')
        if row['role'] not in ('Pending', 'Gallery', 'Query', 'Exclude') or row['roi_mode'] != 'RGB_manual':
            raise ValueError('invalid role or mask-dependent ROI mode')
        if row['physical_group'] and not re.fullmatch(r'[A-Za-z0-9_-]+', row['physical_group']):
            raise ValueError('invalid physical group')
        coords = [row[f] for f in ('x0', 'y0', 'x1', 'y1')]
        if any(coords): bbox(row, (int(row['width']), int(row['height'])))
        for field in STATUSES:
            allowed = ('pending', 'reviewed') if field == 'identity' else (('pending', 'accept', 'reject') if field in ('rgb', 'mask') else ('pending', 'pass', 'fail'))
            status = row[f'{field}_status']
            if status not in allowed: raise ValueError(f'invalid independent status: {field}')
            if status != 'pending' and (row[f'{field}_source'] != 'human' or not all(row[f].strip() for f in
                       (f'{field}_evidence', 'reviewer', 'reviewed_at'))):
                raise ValueError(f'{field} decision requires human source, reviewer/date/evidence')
        if row['identity_status'] == 'reviewed' and not row['physical_group']:
            raise ValueError('reviewed identity needs actual physical group')
        if row['roi_status'] == 'pass':
            if bbox(row, (int(row['width']), int(row['height'])))['whole_source_roi']:
                raise ValueError('whole source fallback is not an approved RGB ROI')
    return checked


def rgb_ready(row):
    return (row['rgb_status'] == 'accept' and row['identity_status'] == 'reviewed' and bool(row['physical_group'])
            and all(row[f'{f}_status'] == 'pass' for f in ('travel', 'roi', 'view', 'duplicate'))
            and row['role'] in ('Gallery', 'Query'))


def candidate_plan(records, rows, evidence, assets):
    """RGB-only scores/time/hash. B is a projection of A roles, never a second selection."""
    proposals = []; summary = {}
    def gallery_eligible(r):
        return str(evidence[legacy.key(r)]['gallery_eligible']).lower() == 'true'
    for seq in sorted({r['sequence_name'] for r in records}):
        rr = [r for r in records if r['sequence_name'] == seq]
        span = max(assets[frame_id(r)]['source_time_span'] for r in rr)
        usable = [r for r in rr if evidence[legacy.key(r)]['rgb_proposal'] == 'candidate'
                  and not evidence[legacy.key(r)]['near_duplicate']]
        usable.sort(key=lambda r: (not gallery_eligible(r),
                                   -assets[frame_id(r)]['rgb_metrics']['ranking_score'], r['frame_number']))
        selected = []
        for r in usable:
            asset = assets[frame_id(r)]
            if all(abs(r['timestamp']-q['timestamp'])+1e-9 >= span*.05 and
                   r['files']['image']['sha256'] != q['files']['image']['sha256'] and
                   bin(int(asset['rgb_metrics']['dhash'], 16)^int(assets[frame_id(q)]['rgb_metrics']['dhash'], 16)).count('1') > 6
                   for q in selected): selected.append(r)
        gallery = []
        for r in selected:
            face = evidence[legacy.key(r)]['observed_view'].split('-')[0]
            if gallery_eligible(r) and face not in {evidence[legacy.key(g)]['observed_view'].split('-')[0] for g in gallery}:
                gallery.append(r)
            if len(gallery) == 3: break
        for r in selected:
            if len(gallery) < 3 and r not in gallery and gallery_eligible(r): gallery.append(r)
        query = sorted([r for r in selected if r not in gallery], key=lambda r: r['timestamp'])[:12]
        faces = sorted({evidence[legacy.key(r)]['observed_view'].split('-')[0] for r in gallery+query})
        multi = len(faces) >= 3 and not set(faces).issubset({'top', 'front'})
        paired = [r for r in gallery+query if evidence[legacy.key(r)]['mask_proposal'] == 'candidate'
                  and assets[frame_id(r)]['mask_integrity'] == 'passed']
        summary[seq] = {'rgb_ai_candidates_before_proxy_filter': len(usable), 'rgb_proposal_count': len(gallery+query),
                        'gallery': [r['frame_number'] for r in gallery], 'query': [r['frame_number'] for r in query],
                        'paired_mask_proposal_count': len(paired), 'semantic_views': faces,
                        'multi_view_proposal': multi, 'count_view_possible': len(gallery)==3 and len(query)>=8 and multi,
                        'additional_frames_lower_bound': max(0, 11-len(gallery+query)),
                        'mask_required_for_A': False, 'human_approved': 0, 'identity_status': 'pending', 'final_ready': False}
        for r in rr:
            ev = evidence[legacy.key(r)]
            proposals.append({'image_id': frame_id(r), 'sequence_name': seq, 'frame_number': r['frame_number'],
                'image': r['image'], 'rgb_proposal': ev['rgb_proposal'], 'mask_proposal': ev['mask_proposal'],
                'role_proposal': 'Gallery' if r in gallery else ('Query' if r in query else 'Pending'),
                'paired_subset_proposal': r in paired, 'view_proposal': ev['observed_view'],
                'rgb_evidence': ev['quality_evidence'], 'mask_evidence': ev['mask_evidence'],
                'source': ev['native_review_source'] or 'prior_sheet_unresolved',
                'human_status': rows[legacy.key(r)]['rgb_status'], 'identity_status': rows[legacy.key(r)]['identity_status'],
                'roi_human_status': rows[legacy.key(r)]['roi_status'], 'final_ready': False})
    return proposals, summary


def matched_comparison(a, mask_ids):
    if len(set(mask_ids)) != len(mask_ids) or set(mask_ids)-{r['image_id'] for r in a}:
        raise ValueError('comparison subset must contain unique IDs from RGB A')
    subset = [r for r in a if r['image_id'] in set(mask_ids)]
    rgb = [{**r, 'input_kind': 'RGB', 'input_file': r['rgb_crop']} for r in subset]
    mask = [{**r, 'input_kind': 'Mask', 'input_file': r['mask_crop']} for r in subset]
    validate_comparison(rgb, mask)
    return {'rgb_subset': rgb, 'mask_subset': mask, 'full_RGB_A_is_separate': True}


def validate_comparison(rgb, mask):
    def indexed(rows):
        out = {r['image_id']: r for r in rows}
        if len(out) != len(rows): raise ValueError('duplicate comparison image ID')
        return out
    aa, bb = indexed(rgb), indexed(mask)
    if not aa or aa.keys() != bb.keys(): raise ValueError('RGB/Mask comparison needs the exact same nonempty image set')
    for k in aa:
        for field in ('image', 'rgb_sha256', 'physical_group', 'role', 'split', 'unknown', 'roi', 'crop_directory', 'model', 'preprocessing'):
            if aa[k][field] != bb[k][field]: raise ValueError(f'paired comparison mismatch: {field}')
        if aa[k]['input_kind'] != 'RGB' or bb[k]['input_kind'] != 'Mask': raise ValueError('comparison input kind mismatch')


def final_manifests(records, reviews, assets, sequence_rows, pairs, config):
    """Human roles only. Pending relations block output, including cross-sequence leakage."""
    validate_review(list(reviews.values()), records)
    by_record = {legacy.key(r): r for r in records}; selected = [r for r in reviews.values() if rgb_ready(r)]
    if not selected: raise ValueError('human RGB/ROI/view/duplicate/identity review pending; no final dataset')
    sequence_group = {}
    for row in selected:
        seq, group = row['sequence_name'], row['physical_group']
        if seq in sequence_group and sequence_group[seq] != group: raise ValueError('same sequence assigned to different physical groups')
        sequence_group[seq] = group
    ready_seq = []
    for seq, group in sequence_group.items():
        source = next((r for r in sequence_rows if r['sequence_name'] == seq), None)
        if source is None or not rgb_sequence_ready(source) or source['physical_group'] != group:
            raise ValueError('sequence travel/quality/view/physical identity review pending')
        ready_seq.append(source)
    pair_map = {}
    for row in pairs:
        key = tuple(sorted((row['sequence_a'], row['sequence_b'])))
        if key in pair_map: raise ValueError('duplicate identity relation')
        pair_map[key] = row
    seqs = sorted(sequence_group)
    for i, a in enumerate(seqs):
        for b in seqs[i+1:]:
            row = pair_map.get((a,b))
            if row is None or row['identity_status'] != 'reviewed' or not all(row[f].strip() for f in ('evidence','reviewer','reviewed_at')):
                raise ValueError('cross-sequence physical identity relations pending')
            wanted = 'same' if sequence_group[a] == sequence_group[b] else 'different'
            if row['human_relation'] != wanted: raise ValueError('physical group contradicts human identity relation')
    # Include non-ready rows so suspicion via withheld identities still blocks split.
    splits = p.build_splits(sequence_rows, config, ready=lambda r: r['sequence_name'] in sequence_group and rgb_sequence_ready(r))
    manifest = []
    for row in selected:
        r = by_record[legacy.key(row)]; asset = assets[frame_id(r)]; group = row['physical_group']; split = splits[group]
        if asset['roi']['whole_source_roi'] or asset['roi_source'] != 'human_RGB_manual':
            raise ValueError('final ROI requires human source, no whole-source fallback')
        # Unknown physical groups have query only; human Gallery is withheld, never relabelled.
        if split['unknown'] and row['role'] == 'Gallery': continue
        manifest.append({'image_id': frame_id(r), 'sequence_name': r['sequence_name'], 'timestamp': r['timestamp'],
            'frame_type': r['frame_type'], 'image': r['image'], 'rgb_sha256': r['files']['image']['sha256'],
            'physical_group': group, 'role': row['role'], 'split': split['split'], 'unknown': split['unknown'],
            'identity_status': row['identity_status'], 'roi': asset['roi'], 'rgb_dhash': asset['rgb_metrics']['dhash'],
            'source_time_span': asset['source_time_span'],
            'crop_directory': asset['crop_directory'],
            'rgb_crop': asset['rgb_crop'], 'rgb_crop_sha256': asset['rgb_derived']['sha256'],
            'mask_crop': asset.get('mask_crop'), 'mask_crop_sha256': asset.get('mask_derived',{}).get('sha256'),
            'mask_human_accepted': row['mask_status']=='accept' and asset['mask_integrity']=='passed',
            'model': CONTRACT['model'], 'preprocessing': CONTRACT['preprocessing'],
            'human_review': row, 'source_checks': r['files']['image']})
    validate_manifest(manifest, splits)
    ids = [r['image_id'] for r in manifest if r['mask_human_accepted']]
    comparison = matched_comparison(manifest, ids) if ids else {'rgb_subset': [], 'mask_subset': [], 'full_RGB_A_is_separate': True}
    comparison['complete_protocol_groups'] = complete_groups(comparison['rgb_subset'])
    comparison['partial_subset_is_diagnostic_only'] = True
    complete = set(comparison['complete_protocol_groups'])
    valid_subset = [r for r in manifest if r['image_id'] in set(ids) and r['physical_group'] in complete]
    comparison['complete_group_comparison'] = matched_comparison(valid_subset,[r['image_id'] for r in valid_subset]) if valid_subset else None
    # A smaller subset must still support registered/unregistered validation and test.
    comparison['performance_evaluation_ready'] = bool(valid_subset) and all(
        any(r['split']==split and r['unknown']==unknown for r in valid_subset)
        for split in ('validation','test') for unknown in (False,True))
    return {'schema_version': 2, 'contract': CONTRACT, 'RGB_A_full': manifest, 'comparison_B': comparison,
            'splits': splits, 'human_approved': True, 'inference_executed': False}


def rgb_sequence_ready(row):
    return (row['status']=='accept' and row.get('identity_status')=='reviewed'
            and all(row[k]=='pass' for k in ('travel_suitcase','quality','view_diversity'))
            and all(row[k].strip() for k in ('physical_group','identity_evidence','reviewer','reviewed_at')))


def complete_groups(rows):
    groups = defaultdict(list)
    for r in rows: groups[r['physical_group']].append(r)
    return sorted(g for g, rr in groups.items() if
                  (rr[0]['unknown'] and 8<=len(rr)<=12) or
                  (not rr[0]['unknown'] and sum(r['role']=='Gallery' for r in rr)==3 and 8<=sum(r['role']=='Query' for r in rr)<=12))


def validate_manifest(rows, splits):
    hashes = set(); ids = set(); groups = defaultdict(list)
    for r in rows:
        if r['identity_status'] != 'reviewed' or r['frame_type']=='test_unseen': raise ValueError('pending identity or hidden input')
        if r['image_id'] in ids or r['rgb_sha256'] in hashes: raise ValueError('Gallery/Query exact duplicate')
        ids.add(r['image_id']); hashes.add(r['rgb_sha256']); group = r['physical_group']
        expected = splits.get(group)
        if expected is None or (r['split'],r['unknown']) != (expected['split'],expected['unknown']) or r['sequence_name'] not in expected['sequences']:
            raise ValueError('physical group split leakage')
        if r['role'] not in ('Gallery','Query') or (r['unknown'] and r['role']!='Query'): raise ValueError('unknown group cannot have Gallery')
        if r['roi']['mask_bbox_used'] or r['roi']['whole_source_roi']: raise ValueError('unreviewable RGB ROI')
        groups[group].append(r)
    if set(groups) != set(splits) or set(complete_groups(rows)) != set(groups): raise ValueError('Gallery 3 / Query 8-12 incomplete')
    for rr in groups.values():
        faces = {r['human_review']['view_label'].split('-')[0] for r in rr}
        if len(faces)<3 or faces.issubset({'top','front'}): raise ValueError('human semantic view diversity incomplete')
        by_seq = defaultdict(list)
        for r in rr: by_seq[r['sequence_name']].append(r)
        for ss in by_seq.values():
            span = max(r['source_time_span'] for r in ss)
            for i, a in enumerate(ss):
                for b in ss[i+1:]:
                    if abs(a['timestamp']-b['timestamp'])+1e-9<span*.05: raise ValueError('adjacent frame leakage')
                    if bin(int(a['rgb_dhash'],16)^int(b['rgb_dhash'],16)).count('1')<=6: raise ValueError('near duplicate RGB crops require replacement')


def write_review(path, expected, records):
    if path.exists():
        return validate_review(legacy.csv_rows(path), records, expected)
    inspection.write_csv(path, FIELDS, expected, preserve=True)
    return validate_review(legacy.csv_rows(path), records, expected)


def contact_sheets(output, records, assets):
    font = ImageFont.load_default(size=16); inventory=[]
    for seq in sorted({r['sequence_name'] for r in records}):
        rr = sorted([r for r in records if r['sequence_name']==seq], key=legacy.key)
        for start in range(0,len(rr),5):
            page = Image.new('RGB',(1200,45+len(rr[start:start+5])*310),'white'); d=ImageDraw.Draw(page)
            d.text((8,8),f'{seq} RGB ROI / paired Mask diagnostics; human pending',fill='black',font=font)
            for i,r in enumerate(rr[start:start+5]):
                a=assets[frame_id(r)]; y=45+i*310
                d.text((8,y),f"id={r['frame_number']} file={Path(r['image']).name} ROI={a['roi']['source_xyxy']} ({a['roi_source']})",fill='black',font=font)
                for x, file in ((5,a['source_preview']),(405,a['rgb_crop']),(805,a.get('mask_crop'))):
                    if file:
                        with Image.open(output/file) as im: page.paste(ImageOps.contain(im,(390,265)),(x,y+25))
                    else: d.text((x,y+30),'mask unavailable: RGB unaffected',fill='red',font=font)
            name=f'contact-sheets/{seq}-{start//5+1}.jpg'; dest=output/name;dest.parent.mkdir(parents=True,exist_ok=True);page.save(dest,quality=92)
            inventory.append({'file':name,'sha256':p.digest(dest.read_bytes()),'image_ids':[frame_id(r) for r in rr[start:start+5]]})
    return inventory


def source_overviews(root, records):
    """Whole RGB contact sheets for independent manual ROI proposals; masks never opened."""
    output=root/'rgb-protocol/source-overviews';output.mkdir(parents=True,exist_ok=True)
    for seq in sorted({r['sequence_name'] for r in records}):
        rr=sorted([r for r in records if r['sequence_name']==seq],key=lambda r:r['timestamp'])
        card=Image.new('RGB',(1400,math.ceil(len(rr)/5)*400),'white');draw=ImageDraw.Draw(card)
        for i,r in enumerate(rr):
            x=(i%5)*280;y=(i//5)*400
            with Image.open(p.safe_path(root,r['image'])) as image:
                thumb=ImageOps.contain(image,(270,360));card.paste(thumb,(x+(280-thumb.width)//2,y+25))
                draw.text((x+3,y+3),f"id {r['frame_number']} {image.width}x{image.height}",fill='black')
        card.save(output/(seq+'.jpg'),quality=94)


def review_html(output, rows, assets):
    payload=[]
    for row in rows:
        a=assets[frame_id(row)]
        payload.append({'row':row,'preview':a['source_preview'],'suggested_roi':a['roi']['source_xyxy'],
                        'mask_crop':a.get('mask_crop'),'rgb_crop':a['rgb_crop'],'roi_source':a['roi_source']})
    data=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')
    fields=json.dumps(FIELDS)
    page='''<!doctype html><meta charset="utf-8"><title>MyCarrier RGB ROI 검수</title>
<style>body{font:16px system-ui;margin:24px;max-width:1200px}canvas{max-width:100%;touch-action:none;border:1px solid #777}label{display:inline-block;margin:6px}input{width:110px}textarea{width:85%;height:46px}select,button{font-size:16px;padding:6px}.pending{color:#9b5300}</style>
<h1>RGB Crop / Mask 비교 — 사람 검수 입력</h1><p class="pending">AI ROI·품질 제안은 미승인입니다. 원본 RGB에서 본체·손잡이·바퀴·태그를 포함해 사각형을 그리세요. 여백 5%는 자동 적용됩니다. 확대 링크로 경계·흐림·가림·배경 비율을 확인하세요. 마스크 실패는 RGB 승인과 독립입니다.</p>
<p>1차 최소 검수: 188_20349 후보 11장 및 어두운 개체 관계 3쌍. 품질/ROI 승인 후 실물 동일성은 별도 검수입니다. 미확인 필드는 pending 유지. 여기서 실물 ID를 자동 지정하지 않습니다.</p>
<select id="pick"></select><button id="prev">이전</button><button id="next">다음</button><button id="export">검수 CSV 저장</button><button id="restore">저장한 CSV 대신 진행 JSON 불러오기</button><input type="file" id="load" accept=".json" hidden><button id="progress">진행 JSON 저장</button><p id="info"></p>
<canvas id="canvas"></canvas><p><a id="native" target="_blank">원본 RGB 확대</a> · <a id="rgb" target="_blank">RGB Crop 제안</a> · <a id="mask" target="_blank">Mask 진단</a></p>
<div id="coords"></div><label>실제 면 <input id="view_label" placeholder="front / side / back / top"></label><label>역할 <select id="role"><option>Pending</option><option>Gallery</option><option>Query</option><option>Exclude</option></select></label><label>검수자 <input id="reviewer"></label><label>날짜 <input id="reviewed_at" type="date"></label><div id="decisions"></div>
<p>공통 RGB 근거에 여행용 형태, 본체 가시성, 흐림/노출/가림, 손잡이·바퀴·태그 보존 및 배경 비율을 기록하세요. ROI/실제 면/view/연속 중복 각각 확인해야 합니다. 최종 role·실물 관계는 별도 CSV 검수이며 Export 후 Python 검증이 필요합니다. 원본 CSV를 덮어쓰지 않습니다.</p>
<script>const items=__DATA__,fields=__FIELDS__;let i=0,start=null;const original=JSON.stringify(items.map(x=>x.row)),pick=document.querySelector('#pick'),canvas=document.querySelector('#canvas'),ctx=canvas.getContext('2d');
items.forEach((x,k)=>pick.add(new Option(x.row.sequence_name+' / '+x.row.frame_number,k)));
const coords=['x0','y0','x1','y1'];coords.forEach(k=>document.querySelector('#coords').insertAdjacentHTML('beforeend',`<label>${k}<input id="${k}" type="number" min="0"></label>`));
['travel','rgb','mask','roi','view','duplicate'].forEach(k=>{let vals=['rgb','mask'].includes(k)?['pending','accept','reject']:['pending','pass','fail'];document.querySelector('#decisions').insertAdjacentHTML('beforeend',`<p><label>${k} <select id="${k}_status">${vals.map(v=>'<option>'+v+'</option>').join('')}</select></label><textarea id="${k}_evidence" placeholder="확인한 근거"></textarea></p>`)});
function store(){let r=items[i].row;coords.concat(['reviewer','reviewed_at','view_label','role']).forEach(k=>r[k]=document.getElementById(k).value);['travel','rgb','mask','roi','view','duplicate'].forEach(k=>{r[k+'_status']=document.getElementById(k+'_status').value;r[k+'_evidence']=document.getElementById(k+'_evidence').value;r[k+'_source']=r[k+'_status']==='pending'?'':'human'})}
function show(){let x=items[i],r=x.row;pick.value=i;document.querySelector('#info').textContent=`${i+1}/${items.length} · ${r.width}×${r.height} · ROI source: ${x.roi_source} · identity: ${r.identity_status}`;coords.concat(['reviewer','reviewed_at','view_label','role']).forEach(k=>document.getElementById(k).value=r[k]);['travel','rgb','mask','roi','view','duplicate'].forEach(k=>{document.getElementById(k+'_status').value=r[k+'_status'];document.getElementById(k+'_evidence').value=r[k+'_evidence']});document.querySelector('#native').href='../../'+r.image;document.querySelector('#rgb').href=x.rgb_crop;document.querySelector('#mask').href=x.mask_crop||'#';document.querySelector('#mask').hidden=!x.mask_crop;let im=new Image;im.onload=()=>{canvas.width=im.width;canvas.height=im.height;ctx.drawImage(im,0,0);let b=coords.every(k=>r[k]!=='')?coords.map(k=>+r[k]):x.suggested_roi;ctx.strokeStyle='red';ctx.lineWidth=2;ctx.strokeRect(b[0]/r.width*canvas.width,b[1]/r.height*canvas.height,(b[2]-b[0])/r.width*canvas.width,(b[3]-b[1])/r.height*canvas.height)};im.src=x.preview}
function point(e){let b=canvas.getBoundingClientRect(),r=items[i].row;return [Math.max(0,Math.min(+r.width,Math.round((e.clientX-b.left)/b.width*r.width))),Math.max(0,Math.min(+r.height,Math.round((e.clientY-b.top)/b.height*r.height)))]}
canvas.onpointerdown=e=>{start=point(e);canvas.setPointerCapture(e.pointerId)};canvas.onpointerup=e=>{if(!start)return;let end=point(e),b=[Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];if(b[2]>b[0]&&b[3]>b[1])coords.forEach((k,j)=>document.getElementById(k).value=b[j]);start=null;store();show()};
pick.onchange=()=>{store();i=+pick.value;show()};document.querySelector('#prev').onclick=()=>{store();i=Math.max(0,i-1);show()};document.querySelector('#next').onclick=()=>{store();i=Math.min(items.length-1,i+1);show()};coords.forEach(k=>document.getElementById(k).onchange=()=>{store();show()});
function download(name,text,type){let a=document.createElement('a'),u=URL.createObjectURL(new Blob([text],{type}));a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
document.querySelector('#export').onclick=()=>{store();let q=v=>'"'+String(v??'').replaceAll('"','""')+'"';download('frame-review.v2.reviewed.csv',fields.map(q).join(',')+'\\n'+items.map(x=>fields.map(k=>q(x.row[k])).join(',')).join('\\n')+'\\n','text/csv;charset=utf-8')};document.querySelector('#progress').onclick=()=>{store();download('rgb-review-progress.json',JSON.stringify({original,rows:items.map(x=>x.row)}),'application/json')};document.querySelector('#restore').onclick=()=>document.querySelector('#load').click();document.querySelector('#load').onchange=async e=>{try{let v=JSON.parse(await e.target.files[0].text());if(v.original!==original||v.rows.length!==items.length)throw Error('다른 데이터 버전');v.rows.forEach((r,j)=>{if(r.image!==items[j].row.image||r.rgb_sha256!==items[j].row.rgb_sha256)throw Error('원본 대응 불일치')});v.rows.forEach((r,j)=>items[j].row=r);show()}catch(err){alert('복원 실패: '+err.message)}};show();</script>'''
    (output/'index.html').write_text(page.replace('__DATA__',data).replace('__FIELDS__',fields),encoding='utf-8')


def prepare(args):
    root=args.data_root.resolve();report=args.report_dir.resolve()
    records=p.read_json(root/'inspection/proposed-frames.json')
    frames=p.metadata(root)
    legacy.validate_metadata_correspondence(records,frames)
    times=defaultdict(list)
    for f in frames:
        if (f.get('meta') or {}).get('frame_type')!='test_unseen':times[f['sequence_name']].append(f['frame_timestamp'])
    spans={seq:max(ts)-min(ts) for seq,ts in times.items()}
    idx=p.indexes(root);source=args.source_report.resolve()
    evidence=legacy.keyed(legacy.csv_rows(source/'integrated-frame-proposals.csv'),records)
    human=legacy.keyed(legacy.csv_rows(p.HERE/'reports/approved-inspection/frame-review.csv'),records)
    expected=template(records,human);report.mkdir(parents=True,exist_ok=True)
    # Frozen source contract; versioned reviewed CSV edits do not change original evidence.
    frozen={'contract':CONTRACT,'records_sha256':p.digest((root/'inspection/proposed-frames.json').read_bytes()),
            'prior_evidence_sha256':p.digest((source/'integrated-frame-proposals.csv').read_bytes()),
            'legacy_human_sha256':p.digest((p.HERE/'reports/approved-inspection/frame-review.csv').read_bytes())}
    frozen_path=report/'frozen-inputs.json'
    if frozen_path.exists() and p.read_json(frozen_path)!=frozen:raise ValueError('source/contract changed; use a new versioned report/data root')
    review=args.review_csv.resolve() if args.review_csv else report/'frame-review.v2.csv'
    if args.review_csv:
        rows=validate_review(legacy.csv_rows(review),records,expected)
    else:rows=write_review(review,expected,records)
    revision=p.digest(json.dumps(frozen,sort_keys=True).encode()+review.read_bytes()+
                      (args.roi_proposals.read_bytes() if args.roi_proposals else b''))[:20]
    output=root/'rgb-protocol'/revision;output.mkdir(parents=True,exist_ok=True)
    rois={}
    if args.roi_proposals:
        proposals=legacy.csv_rows(args.roi_proposals)
        rois=legacy.keyed(proposals,records)
        for k,row in rois.items():
            if row['rgb_sha256']!=rows[k]['rgb_sha256'] or row['source']!='AI_RGB_visual_proposal':raise ValueError('ROI proposals must be attributed independent RGB proposals')
    assets={}
    for r in sorted(records,key=legacy.key):
        image,check=verified_rgb(root,r,idx);row=rows[legacy.key(r)]
        if all(row[k] for k in ('x0','y0','x1','y1')):
            roi=row;roi_source='human_RGB_manual' if row['roi_status']=='pass' else 'unapproved_manual_RGB'
        elif legacy.key(r) in rois:roi=rois[legacy.key(r)];roi_source='AI_RGB_visual_proposal'
        else:roi={'x0':0,'y0':0,'x1':image.width,'y1':image.height};roi_source='whole_source_preview_only'
        crop,params=rgb_crop(image,roi);base=f"crops/{r['sequence_name']}/{r['frame_number']}"
        a={'image_id':frame_id(r),'image':r['image'],'mask':r['mask'],'rgb_check':check,'roi':params,
           'crop_directory':str(output.relative_to(root)),
           'source_time_span':spans[r['sequence_name']],
           'roi_source':roi_source,'rgb_crop':base+'-RGB.png','source_preview':base+'-source.png',
           'rgb_derived':save_png(output/(base+'-RGB.png'),crop),'rgb_metrics':rgb_metrics(crop),
           'source_preview_check':save_png(output/(base+'-source.png'),ImageOps.contain(image,(800,800))),
           'mask_integrity':'not_checked','human_rgb_status':row['rgb_status'],'human_mask_status':row['mask_status'],
           'identity_status':row['identity_status'],'final_ready':False}
        try:
            masked,mask_check=mask_crop(root,r,image,params,idx);a.update(mask_integrity='passed',mask_check=mask_check,
                 mask_crop=base+'-Mask.png',mask_derived=save_png(output/(base+'-Mask.png'),masked))
        except (ValueError,OSError,KeyError) as exc:a.update(mask_integrity='failed',mask_error=str(exc))
        assets[frame_id(r)]=a
    proposals,summary=candidate_plan(records,rows,evidence,assets)
    source_overviews(root,records)
    inventory=contact_sheets(output,records,assets);review_html(output,list(rows.values()),assets)
    inspection.write_csv(report/'frame-proposals.v2.csv',list(proposals[0]),proposals)
    p.save_json(report/'configuration-readiness.v2.json',summary)
    p.save_json(report/'crop-audit.v2.json',list(assets.values()))
    p.save_json(output/'contact-sheet-inventory.json',inventory)
    p.save_json(report/'frozen-inputs.json',frozen)
    p.save_json(report/'protocol.v2.json',CONTRACT)
    active=[r for r in proposals if r['role_proposal'] in ('Gallery','Query')]
    ids={r['image_id'] for r in active if r['paired_subset_proposal']}
    drafts=[]
    for r in active:
        a=assets[r['image_id']]
        drafts.append({**r,'role':r['role_proposal'],'physical_group':None,'split':None,'unknown':None,
            'rgb_sha256':a['rgb_check']['sha256'],'roi':a['roi'],'model':CONTRACT['model'],
            'crop_directory':a['crop_directory'],
            'preprocessing':CONTRACT['preprocessing'],'rgb_crop':a['rgb_crop'],'mask_crop':a.get('mask_crop'),
            'draft_only':True,'human_approved':False})
    comparison=matched_comparison(drafts,sorted(ids)) if ids else {'rgb_subset':[],'mask_subset':[],'full_RGB_A_is_separate':True}
    p.save_json(report/'draft-experiments.v2.json',{'RGB_A_full_proposal':drafts,'matched_comparison_proposal':comparison,
                'inference_executed':False,'human_approved':False,'splits_generated':False})
    counts={'source_sequences':len(summary),'source_rgb_verified':len(records),
        'mask_integrity_passed':sum(a['mask_integrity']=='passed' for a in assets.values()),
        'rgb_crop_proposals_generated':len(assets),'rgb_ai_candidates_carried_forward':sum(r['rgb_proposal']=='candidate' and not evidence[legacy.key(r)]['near_duplicate'] for r in proposals),
        'RGB_A_selected_proposals':len(active),'matched_RGB_Mask_proposals':len(ids),
        'count_view_possible_sequences':sum(s['count_view_possible'] for s in summary.values()),
        'multi_view_proposal_sequences':sum(s['multi_view_proposal'] for s in summary.values()),
        'additional_count_needed_sequences':sum(s['additional_frames_lower_bound']>0 for s in summary.values()),
        'human_accepted_rgb':sum(r['rgb_status']=='accept' for r in rows.values()),
        'human_accepted_mask':sum(r['mask_status']=='accept' for r in rows.values()),
        'final_ready_frames':sum(rgb_ready(r) for r in rows.values()),'final_approved_groups':0,
        'additional_downloads':0,'inference_executed':False,'final_manifest_generated':False,
        'crop_directory':str(output.relative_to(root)), 'review_page':str((output/'index.html').relative_to(p.REPO)),
        'review_source_sha256':p.digest(review.read_bytes())}
    p.save_json(report/'readiness.v2.json',counts)
    if args.final_output:
        sequence_rows=p.load_review(args.sequence_review,{r['sequence_name'] for r in records})
        pairs=legacy.csv_rows(args.pair_review)
        final=final_manifests(records,rows,assets,sequence_rows,pairs,p.read_json(root/'run-config.json'))
        target=args.final_output.resolve()
        if target.exists():raise ValueError('final output already exists; preserve dataset versions')
        # Validate everything before publishing a final artifact, unlike provisional diagnostics.
        p.save_json(target,final)
        counts.update(final_manifest_generated=True,final_approved_groups=len(final['splits']))
        p.save_json(report/'readiness.v2.json',counts)
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=p.REPO/'datasets/co3dv2-approved-inspection')
    parser.add_argument('--source-report',type=Path,default=p.HERE/'reports/final-preparation')
    parser.add_argument('--report-dir',type=Path,default=p.HERE/'reports/rgb-transition')
    parser.add_argument('--roi-proposals',type=Path)
    parser.add_argument('--review-csv',type=Path)
    parser.add_argument('--final-output',type=Path)
    parser.add_argument('--sequence-review',type=Path)
    parser.add_argument('--pair-review',type=Path)
    args=parser.parse_args()
    if args.final_output and (not args.sequence_review or not args.pair_review):parser.error('final export requires sequence-review and pair-review')
    lock=args.data_root.resolve()/'cli.lock';owned=False
    try:
        if (args.data_root/'download.lock').exists():raise ValueError('active download; stop before crop preparation')
        with lock.open('x') as f:f.write(str(os.getpid()))
        owned=True
        print(json.dumps(prepare(args),ensure_ascii=False,sort_keys=True));return 0
    except (ValueError,OSError,KeyError) as exc:print(f'ERROR: {exc}',file=sys.stderr);return 1
    finally:
        if owned:lock.unlink(missing_ok=True)


if __name__=='__main__':raise SystemExit(main())
