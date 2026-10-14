"""Prepare provisional frame/identity review; never promote an evaluation dataset."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import itertools
import html
import json
import math
import os
import re
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import cli as p

FRAME_FIELDS = ["sequence_name", "frame_number", "filename", "timestamp", "image", "mask",
                "proposed_role", "camera_direction", "view_label", "quality_problems", "mask_problems",
                "selection_reason", "additional_review_required", "priority", "decision", "reviewer", "reviewed_at", "reason"]
PAIR_FIELDS = ["sequence_a", "sequence_b", "frame_a", "frame_b", "image_a", "image_b",
               "min_dhash_distance", "exact_rgb_duplicate", "suggested_relation", "evidence",
               "identity_status", "human_relation", "reviewer", "reviewed_at"]
HELD_FIELDS = ["batch", "sequence_name", "frame_number", "timestamp", "image", "mask", "proxy_score",
               "object_complete", "blur_exposure", "occlusion", "mask_complete", "mask_contamination",
               "view_label", "decision", "reason", "reviewer", "reviewed_at"]


def read_held_proposal(path):
    """Recover only unquoted reason commas with verified schema and fixed trailing provenance."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        values = list(csv.reader(f))
    if values[0] != HELD_FIELDS:
        raise ValueError("held proposal columns mismatch")
    rows, repaired = [], []
    for line, fields in enumerate(values[1:], 2):
        if len(fields) > len(HELD_FIELDS):
            if fields[-2] != "ChatGPT_AI_visual_proposal" or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", fields[-1]) or fields[13] not in ("reject", "pending"):
                raise ValueError("ambiguous malformed held proposal; refuse repair")
            fields = fields[:14] + [",".join(fields[14:-2])] + fields[-2:]
            repaired.append(line)
        if len(fields) != len(HELD_FIELDS):
            raise ValueError("held proposal field count mismatch")
        row = dict(zip(HELD_FIELDS, fields))
        if row["decision"] not in ("reject", "pending") or any(row[k] not in ("", "pass", "fail", "pending") for k in HELD_FIELDS[7:12]):
            raise ValueError("unexpected held AI approval/quality value")
        rows.append(row)
    if len({(r['batch'],r['sequence_name'],r['frame_number']) for r in rows}) != len(rows):
        raise ValueError("duplicate held proposal frame IDs")
    return rows, repaired


def summarize_held(path, sources, output):
    rows, repaired = read_held_proposal(path)
    roots = {source.name:source.resolve() for source in sources}
    canonical = {}
    for batch, source in roots.items():
        for r in p.read_json(source / "quality-search/pool-selection.json"):
            canonical[(batch,r['sequence_name'],str(r['frame_number']))] = r
    for r in rows:
        record = canonical[(r['batch'],r['sequence_name'],r['frame_number'])]
        if any(r[k] != record[k] for k in ('image','mask')) or float(r['timestamp']) != record['timestamp']:
            raise ValueError("held CSV/frame metadata mapping mismatch")
        p.pair_quality(roots[r['batch']],record)
    write_csv(output / 'held-normalized.ai-proposal.csv',HELD_FIELDS,rows)
    for decision in ('reject','pending'):
        write_csv(output / f'held-{decision}.ai-proposal.csv',HELD_FIELDS,[r for r in rows if r['decision']==decision])
    summary = {}
    for s in sorted({r['sequence_name'] for r in rows}):
        rr = [r for r in rows if r['sequence_name']==s];pending = sum(r['decision']=='pending' for r in rr)
        summary[s] = {'ai_reject':len(rr)-pending,'ai_pending':pending,'final_approved_frames':0,
                      'minimum_required_pairs':11,'possible_if_recommendations_confirmed':pending>=11,
                      'additional_downloads':0,'operational_status':'pending',
                      'source_sheet':f"datasets/{rr[0]['batch']}/quality-search/pool/contact-sheets/{s}.jpg"}
    p.save_json(output / 'held-review-summary.json',{'sequences':summary,'pairs_verified':len(rows),
                'ai_source_sha256':p.digest(path.read_bytes()),'repaired_reason_comma_lines':repaired,
                'ai_recommendations_imported':False,'operational_csv_changed':False})


def write_csv(path, fields, rows, preserve=False):
    """Human inputs are immutable on replay; validate keys before reusing them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if preserve and path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields:
                raise ValueError("existing human review CSV columns changed")
            old = list(reader)
        keys = fields[:2]
        expected = {tuple(str(r[k]) for k in keys):r for r in rows}
        if len(old) != len(rows) or {tuple(r[k] for k in keys) for r in old} != set(expected):
            raise ValueError("existing human review CSV IDs changed")
        immutable = ('image','mask','filename','timestamp') if fields == FRAME_FIELDS else ('image_a','image_b','frame_a','frame_b')
        for row in old:
            frozen = expected[tuple(row[k] for k in keys)]
            if any(row[k] != str(frozen[k]) for k in immutable):
                raise ValueError("existing human CSV image/metadata correspondence changed")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def collect_sources(sources, root, config):
    root = root.resolve()
    names, origins, provenance = set(), {}, []
    for source in sorted(sources):
        source = source.resolve()
        if source == root or root.is_relative_to(source) or source.is_relative_to(root):
            raise ValueError("inspection root must be separate from source batches")
        if any((source / n).exists() for n in ("cli.lock", "download.lock")):
            raise ValueError("source batch is active/locked")
        prior = p.read_json(source / "run-config.json")
        if any(prior[k] != config[k] for k in ("release", "metadata_sha256", "minimum_time_fraction")):
            raise ValueError("source release or selection rules mismatch")
        selected = p.read_json(source / "candidate-summary.json")["selected_sequences"]
        rows = p.load_review(source / "review.csv", selected)
        if names & set(selected):
            raise ValueError("duplicate sequence IDs across source batches")
        names.update(selected)
        for r in rows:
            if r["status"] == "accept":
                origins[r["sequence_name"]] = source
        provenance.append({"batch": source.name, "review_sha256": p.digest((source / "review.csv").read_bytes()),
                           "accepted": sorted(r["sequence_name"] for r in rows if r["status"] == "accept")})
    if not 1 <= len(origins) <= 20:
        raise ValueError("inspection requires 1-20 candidate accepted sequences")
    return origins, provenance


def reuse_pair(source, root, record):
    if not all(p.safe_path(source, record[k]).exists() for k in ("image", "mask")):
        return False
    p.pair_quality(source, record)
    for kind in ("image", "mask"):
        _, check = p.validate_file(source, record[kind])
        target = p.safe_path(root, record[kind]); target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if p.digest(target.read_bytes()) != check["sha256"]:
                raise ValueError("existing inspection original differs; do not overwrite")
        else:
            shutil.copy2(p.safe_path(source, record[kind]), target)
        p.save_json(str(target) + ".verified.json", check)
        p.validate_file(root, record[kind])
    return True


def angle(a, b):
    da, db = p.camera_direction(a), p.camera_direction(b)
    if da is None or db is None:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(da, db), -1, 1))))


def propose_roles(records):
    """Gallery suggestions use relative quality then diverse geometry; quality stays pending."""
    ranked = sorted(records, key=lambda r: (-r["quality_search"]["score"], r["frame_number"]))
    gallery = [ranked[0]]
    while len(gallery) < min(3, len(ranked)):
        available = [r for r in ranked if r not in gallery]
        # Direction diagnostics are not semantic front/side/back labels.
        chosen = max(available, key=lambda r: (min(angle(r, g) or 0 for g in gallery),
                                               r["quality_search"]["score"], -r["frame_number"]))
        gallery.append(chosen)
    seen, result = set(), []
    for r in sorted(records, key=lambda r: (r["timestamp"], r["frame_number"])):
        h = r["files"]["image"]["sha256"]
        role = "Exclude" if h in seen else ("Gallery" if r in gallery else "Query")
        seen.add(h)
        result.append({**r, "role": "inspection_proposal", "proposed_role": role,
                       "identity_status": "pending", "identity_confirmed": False,
                       "review_status": "pending", "split": None})
    return result


def frame_rows(records):
    rows = []
    for r in records:
        q = r["quality_search"]
        quality = list(r["quality_metrics"]["warnings"])
        if q["clipped_fraction"] > .05:
            quality.append("exposure_clipping_proxy")
        mask = ["mask_touches_image_border_proxy"] if q["mask_border_sides"] else []
        direction = p.camera_direction(r)
        rows.append({"sequence_name": r["sequence_name"], "frame_number": r["frame_number"],
                     "filename": Path(r["image"]).name, "timestamp": r["timestamp"], "image": r["image"], "mask": r["mask"],
                     "proposed_role": r["proposed_role"], "camera_direction": json.dumps(direction.round(6).tolist()) if direction is not None else "",
                     "view_label": "pending", "quality_problems": ";".join(quality), "mask_problems": ";".join(mask),
                     "selection_reason": "geometry/time-separated pool; relative quality and geometry propose roles; semantic quality unconfirmed",
                     "additional_review_required": "yes", "priority": 1 if quality or mask else 2,
                     "decision": "pending", "reviewer": "", "reviewed_at": "", "reason": ""})
    return sorted(rows, key=lambda r: (r["priority"], r["sequence_name"], r["timestamp"]))


def pair_proposals(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["sequence_name"]].append(r)
    result = []
    for a, b in itertools.combinations(sorted(grouped), 2):
        pairs = [(bin(int(x["quality_metrics"]["dhash"], 16) ^ int(y["quality_metrics"]["dhash"], 16)).count("1"),
                  x["image"], y["image"], x, y) for x in grouped[a] for y in grouped[b]]
        distance, _, _, x, y = min(pairs, key=lambda v: v[:3])
        exact = any(x["files"]["image"]["sha256"] == y["files"]["image"]["sha256"]
                    for x in grouped[a] for y in grouped[b])
        result.append({"sequence_a": a, "sequence_b": b, "frame_a": x["frame_number"], "frame_b": y["frame_number"],
                       "image_a": x["image"], "image_b": y["image"], "min_dhash_distance": distance,
                       "exact_rgb_duplicate": exact, "suggested_relation": "uncertain", "evidence": "dHash prioritizes visual comparison only",
                       "identity_status": "pending", "human_relation": "pending", "reviewer": "", "reviewed_at": ""})
    return sorted(result, key=lambda r: (not r["exact_rgb_duplicate"], r["min_dhash_distance"], r["sequence_a"], r["sequence_b"]))


def visual_review(root, records, pairs, notes_path, output):
    notes = p.read_json(notes_path)
    observed = notes['sequences']
    if set(observed) != {r['sequence_name'] for r in records}:
        raise ValueError('visual notes must cover exactly the inspected sequences')
    rows, summary = [], {}
    for s, detail in observed.items():
        ids = {r['frame_number'] for r in records if r['sequence_name']==s}
        referenced = set(detail['exclude']) | {int(k) for key in ('quality','mask','views') for k in detail.get(key,{})}
        if referenced - ids:
            raise ValueError('visual notes refer to unknown frame IDs')
        summary[s] = {'ai_exclude_frames':len(detail['exclude']), 'ai_remaining_pending':len(ids)-len(detail['exclude']),
                      'minimum_11_pairs_possible_by_count_only':len(ids)-len(detail['exclude'])>=11,
                      'profile':detail['profile'],'issues':detail['summary'],'identity_status':'pending',
                      'final_approved_groups':0}
    for r in records:
        d = observed[r['sequence_name']];key=str(r['frame_number'])
        row = {k:'' for k in FRAME_FIELDS}
        row.update(sequence_name=r['sequence_name'],frame_number=r['frame_number'],filename=Path(r['image']).name,
                   timestamp=r['timestamp'],image=r['image'],mask=r['mask'],proposed_role='Exclude' if r['frame_number'] in d['exclude'] else r['proposed_role'],
                   view_label=d.get('views',{}).get(key,d['default_view']),quality_problems=d.get('quality',{}).get(key,d.get('default_quality','')),
                   mask_problems=d.get('mask',{}).get(key,d.get('default_mask','')),decision='pending',additional_review_required='yes',
                   selection_reason='AI visual proposal only; original automatic role is in proposed-frames.json',
                   priority=1 if r['frame_number'] in d['exclude'] or key in d.get('mask',{}) or 'default_mask' in d else 2,
                   reason=d['summary'],reviewer=notes['reviewer'],reviewed_at=notes['reviewed_at'])
        rows.append(row)
    rows.sort(key=lambda r:(r['priority'],r['sequence_name'],r['timestamp']))
    write_csv(output/'frame-review.ai-proposal.csv',FRAME_FIELDS,rows)
    write_csv(output/'quality-issues.ai-proposal.csv',FRAME_FIELDS,[r for r in rows if r['quality_problems']])
    write_csv(output/'mask-issues.ai-proposal.csv',FRAME_FIELDS,[r for r in rows if r['mask_problems']])
    p.save_json(output/'visual-readiness.json',{'sequences':summary,'notes_sha256':p.digest(notes_path.read_bytes()),
                'source_scope':notes['scope'],'human_approved_frames':0,'identity_confirmed_groups':0,
                'ai_exclude_total':sum(d['ai_exclude_frames'] for d in summary.values()),
                'ai_pending_total':sum(d['ai_remaining_pending'] for d in summary.values())})
    visual_pairs = []
    overrides = {tuple(sorted((r['a'],r['b']))):r for r in notes.get('pair_notes',[])}
    if set(overrides)-{(r['sequence_a'],r['sequence_b']) for r in pairs} or any(r['relation'] not in ('same_evidence','different_evidence','uncertain') for r in overrides.values()):
        raise ValueError('invalid visual pair notes; final identity cannot be assigned')
    for row in pairs:
        a,b=row['sequence_a'],row['sequence_b']
        note=overrides.get((a,b),{})
        visual_pairs.append({**row,'evidence':note.get('evidence',f"AI appearance comparison: A={observed[a]['profile']}; B={observed[b]['profile']}. Physical relation remains uncertain."),
                             'suggested_relation':note.get('relation','uncertain'),'reviewer':notes['reviewer'],'reviewed_at':notes['reviewed_at']})
    write_csv(output/'identity-review.ai-proposal.csv',PAIR_FIELDS,visual_pairs)
    # Colour groups are browsing aids only. They never enter split/group/HN metadata.
    for label,names in notes['comparison_groups'].items():
        if not re.fullmatch('[a-z-]+',label) or set(names)-set(observed):
            raise ValueError('invalid visual comparison group')
        for i in range(0,len(names),3):
            rr = [r for s in names[i:i+3] for number in notes['comparison_frames'][s]
                  for r in records if r['sequence_name']==s and r['frame_number']==number]
            comparison_sheet(root,rr,names[i:i+3],output/'comparisons'/f'{label}-{i//3+1}.jpg',all_records=True)
    return rows,summary


def inspection_sheets(root, records, output, ai_rows=None):
    """Fixed pagination keeps frame IDs readable and hashes reproducible."""
    font = ImageFont.load_default(size=16)
    grouped = defaultdict(list)
    for r in records:
        grouped[r["sequence_name"]].append(r)
    output.mkdir(parents=True, exist_ok=True)
    tiles = []
    inventory = []
    annotated = {(r['sequence_name'],r['frame_number']):r for r in ai_rows or []}
    for s, rr in sorted(grouped.items()):
        rr = sorted(rr, key=lambda r: (r["proposed_role"] != "Gallery", r["timestamp"], r["frame_number"]))
        for page, offset in enumerate(range(0, len(rr), 5), 1):
            entries = rr[offset:offset + 5]
            im = Image.new("RGB", (1200, 48 + len(entries) * 320), "white"); d = ImageDraw.Draw(im)
            d.text((10, 8), f"{s} page {page} | RGB / mask overlay / foreground | HUMAN REVIEW PENDING", fill="black", font=font)
            for i, r in enumerate(entries):
                rgb, overlay, fg, _, _ = p.pair_quality(root, r)
                y = 48 + 320 * i
                for col, image in enumerate((rgb, overlay, fg)):
                    im.paste(ImageOps.contain(image, (392, 268)), (400 * col + 4, y))
                d.text((8, y + 273), f"id={r['frame_number']} file={Path(r['image']).name} t={r['timestamp']:.3f}s proposed={r['proposed_role']}", fill="black", font=font)
                ai = annotated.get((s,r['frame_number']))
                label = f"AI={ai['proposed_role']} approx_view={ai['view_label']} " if ai else ''
                d.text((8, y + 296), f"{label}human=pending proxy={r['quality_search']['score']:.2f} border={r['quality_search']['mask_border_sides']}", fill="black", font=font)
            name = f"{s}-p{page}.jpg"; im.save(output / name, quality=92)
            inventory.append({"sheet": name, "sha256": p.digest((output / name).read_bytes()),
                              "frames": [{"sequence_name": r["sequence_name"], "frame_number": r["frame_number"], "image": r["image"]} for r in entries]})
        top = next(r for r in rr if r["proposed_role"] == "Gallery")
        rgb, _, _, _, _ = p.pair_quality(root, top)
        tile = Image.new("RGB", (400, 330), "white");tile.paste(ImageOps.contain(rgb, (392, 280)), (4, 4))
        ImageDraw.Draw(tile).text((4, 290), f"{s}\nframe={top['frame_number']} identity=pending", fill="black", font=font)
        tiles.append(tile)
    overview = Image.new("RGB", (1600, 330 * math.ceil(len(tiles) / 4)), "white")
    for i, tile in enumerate(tiles):overview.paste(tile, ((i % 4) * 400, (i // 4) * 330))
    overview.save(output / "overview.jpg", quality=92)
    p.save_json(output / "inventory.json", inventory)
    return inventory


def comparison_sheet(root, records, sequences, path, all_records=False):
    """Two views per sequence with overlay and foreground; no identity labels assigned."""
    font = ImageFont.load_default(size=16)
    sheet = Image.new("RGB", (1200, 48 + len(sequences) * 2 * 300), "white");d = ImageDraw.Draw(sheet)
    d.text((8, 8), "Physical identity comparison | appearance evidence only | ALL IDENTITY PENDING", fill="black", font=font)
    for row, s in enumerate(sequences):
        rr = [r for r in records if r["sequence_name"] == s and (all_records or r["proposed_role"] == "Gallery")]
        for j, r in enumerate(rr[:2]):
            rgb, overlay, fg, _, _ = p.pair_quality(root, r); y = 48 + (row * 2 + j) * 300
            for col, im in enumerate((rgb, overlay, fg)):
                sheet.paste(ImageOps.contain(im, (392, 270)), (col * 400 + 4, y))
            d.text((8, y + 274), f"{s} id={r['frame_number']} t={r['timestamp']:.3f}s identity=pending", fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True);sheet.save(path, quality=92)


def run(args):
    root = args.data_root.resolve();config = p.read_json(args.config);p.validate_config(config)
    if p.read_json(root / "run-config.json") != config:
        raise ValueError("inspection root configuration mismatch")
    origins, sources = collect_sources(args.source_root, root, config)
    idx = p.indexes(root); grouped = p.candidates(p.metadata(root), idx, config)
    pool = []
    for s in sorted(origins):
        pool.extend(p.frame_record(f, idx, "inspection_pool", identity_status="pending", identity_confirmed=False, split=None)
                    for f in p.representative(grouped[s], 3 + config["query_frames"], config["minimum_time_fraction"]))
    frozen = {"sources": sources, "config": config, "sequences": sorted(origins), "selection": pool}
    output = root / "inspection"
    if (output / "frozen-inputs.json").exists() and p.read_json(output / "frozen-inputs.json") != frozen:
        raise ValueError("inspection inputs changed; preserve output and use a new data root")
    p.save_json(output / "frozen-inputs.json", frozen)
    copied = sum(reuse_pair(origins[r["sequence_name"]], root, r) for r in pool)
    network = p.download_records(root, config, pool, args.stop_after)
    enriched = []
    for r in pool:
        rgb, _, _, q, checks = p.pair_quality(root, r);mask, _ = p.validate_file(root, r["mask"])
        enriched.append({**r, "quality_metrics": q, "files": checks, "quality_search": p.quality_proxy(rgb, mask, q["warnings"])})
    records = []
    for s in sorted(origins):records.extend(propose_roles([r for r in enriched if r["sequence_name"] == s]))
    p.save_json(output / "proposed-frames.json", records)
    rows = frame_rows(records);write_csv(output / "frame-review.csv", FRAME_FIELDS, rows, preserve=True)
    pairs = pair_proposals(records);write_csv(output / "identity-review.csv", PAIR_FIELDS, pairs, preserve=True)
    p.save_json(output / "pair-proposals.json", pairs)
    ai_rows,visual_summary = (visual_review(root,records,pairs,args.visual_notes,output) if getattr(args,'visual_notes',None) else (None,None))
    sheets = inspection_sheets(root, records, output / "contact-sheets",ai_rows)
    # Page through groups of four without claiming a colour or duplicate class.
    names = sorted(origins)
    for i in range(0, len(names), 4):comparison_sheet(root, records, names[i:i + 4], output / "comparisons" / f"candidates-{i // 4 + 1}.jpg")
    near = []
    for a, b in itertools.combinations(records, 2):
        if a["sequence_name"] != b["sequence_name"]:continue
        distance = bin(int(a["quality_metrics"]["dhash"],16) ^ int(b["quality_metrics"]["dhash"],16)).count("1")
        if distance <= 6:near.append({"sequence_name": a["sequence_name"], "frame_a": a["frame_number"], "frame_b": b["frame_number"], "dhash_distance": distance,
                                      "roles": [a["proposed_role"], b["proposed_role"]], "human_review": "pending"})
    p.save_json(output / "near-frame-proposals.json", near)
    verification = p.verify_records(root, records)
    timings = {}
    for s in names:
        rr = [r for r in records if r["sequence_name"] == s]
        times = sorted(r["timestamp"] for r in rr);span = grouped[s][-1]["frame_timestamp"] - grouped[s][0]["frame_timestamp"]
        if any(b-a+1e-9 < span*config["minimum_time_fraction"] for a,b in zip(times,times[1:])):
            raise ValueError("inspection time spacing failed")
        gg = [r for r in rr if r["proposed_role"] == "Gallery"];qq = [r for r in rr if r["proposed_role"] == "Query"]
        angles = [angle(a,b) for a in gg for b in qq if angle(a,b) is not None]
        timings[s] = {"gallery_proposals": len(gg), "query_proposals": len(qq), "minimum_time_fraction": min(b-a for a,b in zip(times,times[1:]))/span,
                      "gallery_query_min_angle_deg": min(angles) if angles else None,
                      "gallery_query_max_angle_deg": max(angles) if angles else None, "semantic_views": "pending", "quality": "pending", "mask": "pending"}
    p.save_json(output / "readiness.json", {"candidate_sequences": len(names), "final_approved_groups": 0, "target_groups": 10,
                "missing_fully_reviewed_groups": 10, "identity_status": "pending", "final_gallery_query_split_generated": False,
                "per_sequence": timings, "near_frame_proposals": len(near), "pair_review_pending": len(pairs)})
    p.save_json(output / "verification.json", {**verification, "source_pairs_reused": copied, "network": network,
                "human_review": "pending", "final_evaluation": "not_generated", "sheet_pages": len(sheets)})
    if getattr(args,'held_proposal',None):
        summarize_held(args.held_proposal,args.source_root,output)
    if visual_summary:
        links=[]
        for s,summary in sorted(visual_summary.items(),key=lambda x:(x[1]['ai_remaining_pending'],x[0])):
            pages=' '.join(f'<a href="contact-sheets/{s}-p{i}.jpg">page {i}</a>' for i in (1,2,3))
            links.append(f'<tr><td>{s}</td><td>{summary["ai_exclude_frames"]}</td><td>{summary["ai_remaining_pending"]}</td><td>{html.escape(summary["issues"])}</td><td>{pages}</td></tr>')
        compare=' '.join(f'<a href="comparisons/{f.name}">{f.stem}</a>' for f in sorted((output/'comparisons').glob('*.jpg')) if not f.name.startswith('candidates-'))
        csv_root=args.report_dir.resolve() if args.report_dir else output
        frame_href=html.escape(Path(os.path.relpath(csv_root/'frame-review.csv',output)).as_posix(),quote=True)
        identity_href=html.escape(Path(os.path.relpath(csv_root/'identity-review.csv',output)).as_posix(),quote=True)
        (output/'index.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>MyCarrier candidate review</title><style>body{font:16px sans-serif;max-width:1300px;margin:32px auto;padding:0 20px}td,th{padding:12px;border:1px solid #ddd}table{border-collapse:collapse}a{margin-right:12px}</style><h1>승인 후보 14개 재검수</h1><p>AI 잠정 제안. 모든 실물 동일성·최종 프레임 판정은 pending. 제외 권고가 많아 구성 가능성이 낮은 후보부터 정렬했습니다.</p><p><a href="contact-sheets/overview.jpg">14개 Overview</a><a href="'+frame_href+'">사람 프레임 검수 CSV</a><a href="frame-review.ai-proposal.csv">AI 제안 CSV</a><a href="'+identity_href+'">사람 실물 관계 검수 CSV</a></p><p>'+compare+'</p><table><tr><th>시퀀스</th><th>AI 제외 권고</th><th>AI 재검수</th><th>문제</th><th>RGB/overlay/foreground</th></tr>'+''.join(links)+'</table></html>',encoding='utf-8')
    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        for name in ("frozen-inputs.json", "proposed-frames.json", "pair-proposals.json", "near-frame-proposals.json", "readiness.json", "verification.json"):
            shutil.copy2(output / name, args.report_dir / name)
        for name,fields,values in (("frame-review.csv",FRAME_FIELDS,rows),("identity-review.csv",PAIR_FIELDS,pairs)):
            if (args.report_dir / name).exists():
                write_csv(args.report_dir / name,fields,values,preserve=True)
            else:
                shutil.copy2(output / name,args.report_dir / name)
        shutil.copy2(output / "contact-sheets/inventory.json", args.report_dir / "sheet-inventory.json")
        if getattr(args,'held_proposal',None):
            for name in ('held-normalized.ai-proposal.csv','held-reject.ai-proposal.csv','held-pending.ai-proposal.csv','held-review-summary.json'):
                shutil.copy2(output / name,args.report_dir / name)
        if visual_summary:
            for name in ('frame-review.ai-proposal.csv','quality-issues.ai-proposal.csv','mask-issues.ai-proposal.csv','identity-review.ai-proposal.csv','visual-readiness.json'):
                shutil.copy2(output / name,args.report_dir / name)
    print(json.dumps({"pairs": len(records), "source_pairs_reused": copied, "network": network, "final_approved_groups": 0}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=p.REPO / "datasets/co3dv2-approved-inspection")
    parser.add_argument("--config", type=Path, default=p.HERE / "config-inspection.json")
    parser.add_argument("--source-root", type=Path, action="append", required=True)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--held-proposal", type=Path, help="read held AI evidence without importing decisions")
    parser.add_argument("--visual-notes", type=Path, help="render explicit AI observations separately from human review")
    args = parser.parse_args();lock = args.data_root / "cli.lock";acquired = False
    try:
        with lock.open("x") as stream:json.dump({"pid": os.getpid()}, stream)
        acquired = True;run(args)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr);return 1
    finally:
        if acquired:lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":sys.exit(main())
