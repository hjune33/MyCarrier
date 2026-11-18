"""Post-hoc contact sheets of saved fixed Phase10 decisions; no model calls.

The sealed evaluator and policies are untouched. Cases are selected by declared
category quotas and lexical identity/path order, never by similarity extrema.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dinov2-carrier-baseline'))
from v2_data import load_v2_dataset, sha256_file

LOCK = '519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'
NAMESPACE = ROOT / 'experiments/phase10-v2-test-2026-11-18'
MODES = ('reduced_single', 'reduced_mean2')
PLAN = [('unknown_false_accept_mean2_5', 2), ('unknown_rescued_10', 1),
        ('known_rescued_5', 2), ('known_rescued_10', 1),
        ('known_lost_5', 1), ('known_lost_10', 1), ('persistent_known_misidentification_5', 1)]


def _bool(value):
    if type(value) is bool:
        return value
    if not isinstance(value, str) or value not in ('True', 'False'):
        raise ValueError('Expected exact saved boolean')
    return value == 'True'


def _success(row, target):
    return _bool(row['top1_correct']) and _bool(row['accepted_target' + target])


def select_cases(predictions):
    """Select up to nine unique Query cases, with complete candidate counts."""
    by_mode = {mode: {} for mode in MODES}
    for row in predictions:
        mode = row['gallery_protocol']
        if mode not in MODES:
            continue
        index = int(row['query_row_index'])
        if index in by_mode[mode]:
            raise ValueError('Duplicate saved prediction')
        by_mode[mode][index] = row
    a, b = (by_mode[m] for m in MODES)
    if not a or set(a) != set(b):
        raise ValueError('Need the exact paired prediction cohort')
    for index in a:
        if any(a[index][key] != b[index][key] for key in
               ('relative_path', 'source_label', 'role', 'cohort_id', 'is_known')):
            raise ValueError('Saved prediction cohorts or Query identities differ')
    candidates = {name: [] for name, _ in PLAN}
    for index in sorted(a, key=lambda i: (a[i]['source_label'], a[i]['relative_path'], i)):
        left, right = a[index], b[index]
        known = _bool(right['is_known'])
        if not known:
            if _bool(right['accepted_target5']):
                candidates['unknown_false_accept_mean2_5'].append(index)
            if _bool(left['accepted_target10']) and not _bool(right['accepted_target10']):
                candidates['unknown_rescued_10'].append(index)
        else:
            for target in ('5', '10'):
                if _success(right, target) and not _success(left, target):
                    candidates['known_rescued_' + target].append(index)
                if _success(left, target) and not _success(right, target):
                    candidates['known_lost_' + target].append(index)
            if (not _bool(left['top1_correct']) and not _bool(right['top1_correct'])
                    and _bool(left['accepted_target5']) and _bool(right['accepted_target5'])):
                candidates['persistent_known_misidentification_5'].append(index)
    selected, used, strata = [], set(), []
    for category, quota in PLAN:
        chosen, identities = [], set()
        for index in candidates[category]:
            label = a[index]['source_label']
            if index not in used and label not in identities:
                chosen.append(index); used.add(index); identities.add(label)
                selected.append({'category': category, 'query_row_index': index,
                                 'single': dict(a[index]), 'mean2': dict(b[index])})
                if len(chosen) == quota:
                    break
        strata.append({'category': category, 'candidate_queries': len(candidates[category]),
                       'quota': quota, 'selected_queries': chosen,
                       'selection': 'lexical source_label then relative_path; distinct identity per category; globally unique Query'})
    return selected, strata


def _read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def run(protocol_path, protocol_sha256, result_dir, source_root, output):
    protocol_path, result_dir = Path(protocol_path), Path(result_dir)
    output = Path(output).resolve()
    if output.exists() or output.parent != NAMESPACE:
        raise ValueError('Use a fresh immediate Phase10 contact-sheet directory')
    if protocol_path.is_symlink() or sha256_file(protocol_path) != protocol_sha256:
        raise ValueError('Frozen protocol SHA differs')
    protocol = json.loads(protocol_path.read_text())
    integrity_path = result_dir / 'result-integrity.json'
    integrity = json.loads(integrity_path.read_text())
    if (integrity['protocol_sha256'] != protocol_sha256 or integrity['dataset_lock_sha256'] != LOCK
            or integrity.get('thresholds_retuned') is not False):
        raise ValueError('Saved results are not bound to fixed Test conditions')
    paths = [result_dir / 'predictions.csv', result_dir / 'errors.csv']
    for path in paths:
        if sha256_file(path) != integrity['outputs_sha256'][path.name]:
            raise ValueError('Saved prediction/error CSV changed')
    data = load_v2_dataset(ROOT / 'audits/2026-11-18/v2-finalization', Path(source_root),
                           expected_lock_sha256=LOCK, repository_root=ROOT, verify_images=False)
    rows = data.rows_for('test')
    if rows != protocol['test_rows']:
        raise ValueError('Canonical Test metadata differs from frozen protocol')
    predictions = _read_csv(paths[0])
    selected, strata = select_cases(predictions)
    if not selected:
        raise ValueError('No selected error/transition case')
    galleries = {}
    for mode in MODES:
        grouped = {}
        overlay = protocol['gallery_protocols'][mode]
        for index in overlay['gallery_indices']:
            grouped.setdefault(rows[index]['source_label'], []).append(index)
        galleries[mode] = grouped
        seen = []
        for row in predictions:
            if row['gallery_protocol'] != mode:
                continue
            index = int(row['query_row_index']); seen.append(index)
            if any(row[key] != rows[index][key] for key in ('relative_path', 'source_label', 'role')):
                raise ValueError('Saved Query row differs from canonical metadata')
            if row['cohort_id'] != overlay['cohort_id']:
                raise ValueError('Saved Query cohort differs from frozen overlay')
            for target in (5, 10):
                op = next(p for p in protocol['thresholds'][mode] if p['fpir_target'] == target / 100)
                if _bool(row[f'accepted_target{target}']) != (float(row['top1_score']) >= op['score_threshold']):
                    raise ValueError('Saved decision differs from frozen threshold')
        if seen != overlay['query_indices']:
            raise ValueError('Saved ordered Query membership differs from frozen overlay')
    output.mkdir(parents=True, exist_ok=False)
    cache = {}
    image_records = {}

    def image_at(index):
        if index not in cache:
            with data.read(rows[index]) as img:
                cache[index] = img.copy()
            image_records[index] = {'row_index': index, **{k: rows[index][k] for k in
                ('relative_path', 'source_label', 'raw_sha256', 'pixel_sha256', 'view_group')}}
        return cache[index]

    font_path = Path('/System/Library/Fonts/Supplemental/Arial.ttf')
    font = ImageFont.truetype(str(font_path), 14) if font_path.is_file() else ImageFont.load_default(size=14)
    sheets = []
    try:
        for page_start in range(0, len(selected), 3):
            page = selected[page_start:page_start + 3]
            canvas = Image.new('RGB', (1200, 3 * 294 + 42), '#eeeeee')
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 10), 'Phase10 fixed results: selected visual examples only; no inference or policy changes', fill='black', font=font)
            for position, case in enumerate(page):
                query = case['query_row_index']; left, right = case['single'], case['mean2']
                single = galleries['reduced_single'][left['predicted_id']]
                multi = galleries['reduced_mean2'][right['predicted_id']]
                true = galleries['reduced_single'].get(rows[query]['source_label'], [])
                if len(single) != 1 or len(multi) != 2:
                    raise ValueError('Frozen Gallery cardinality differs')
                indices = [query, single[0], *multi, true[0] if true else None]
                case['display_row_indices'] = indices
                top = position * 294 + 42
                draw.text((12, top), f'{page_start+position+1:02d} {case["category"]} | Query {rows[query]["source_label"]}', fill='black', font=font)
                states = lambda r: '/'.join('A' if _bool(r[f'accepted_target{t}']) else 'R' for t in (5, 10))
                draw.text((12, top + 20), f'1img: {left["predicted_id"]} score={float(left["top1_score"]):.4f} {states(left)}; 2img: {right["predicted_id"]} score={float(right["top1_score"]):.4f} {states(right)} (A/R at targets5/10)', fill='black', font=font)
                labels = ['Query', f'Single top1 {left["predicted_id"]}', f'Mean2 top1 {right["predicted_id"]} view1',
                          f'Mean2 top1 {right["predicted_id"]} view2', 'True Gallery' if true else 'Unknown: no true Gallery']
                for column, (index, label) in enumerate(zip(indices, labels)):
                    x, y = column * 240, top + 46
                    draw.text((x + 8, y), label, fill='black', font=font)
                    if index is not None:
                        thumb = ImageOps.contain(image_at(index), (226, 216))
                        canvas.paste(thumb, (x + (240 - thumb.width) // 2, y + 22 + (216 - thumb.height) // 2))
                        thumb.close()
            path = output / f'contact-sheet-{page_start // 3 + 1:02d}.png'
            canvas.save(path); canvas.close()
            sheets.append({'file': path.name, 'sha256': sha256_file(path), 'selected_case_count': len(page)})
    finally:
        for img in cache.values():
            img.close()
    manifest = {'schema': 'phase10-posthoc-selected-visual-cases-v1',
        'scope': 'Nine deterministic selected saved-decision examples, not exhaustive image quality or causal inspection',
        'protocol_file_sha256': protocol_sha256, 'dataset_lock_sha256': LOCK,
        'inputs_sha256': {str(p): sha256_file(p) for p in [protocol_path, integrity_path, *paths]},
        'posthoc_script_sha256': sha256_file(Path(__file__)), 'stratified_selection': strata,
        'selected_cases': selected, 'contact_sheets': sheets,
        'unique_test_images_decoded_for_display': len(image_records),
        'display_media': [image_records[i] for i in sorted(image_records)],
        'original_images_modified': False, 'model_inference_calls': 0, 'training_calls': 0,
        'threshold_or_gallery_policy_changes': 0, 'labels_changed': False,
        'physical_or_source_independence_established_by_visual_review': False}
    path = output / 'selected-case-list.json'
    with path.open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False); f.write('\n')
    return {'case_manifest': str(path), 'sheets': [str(output / row['file']) for row in sheets],
            'selected_case_count': len(selected), 'model_calls': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.protocol, args.protocol_sha256, args.results, args.source_root, args.output), indent=2))


if __name__ == '__main__':
    main()
