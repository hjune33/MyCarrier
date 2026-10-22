"""Select 15 provisional carrier groups before image generation or scoring."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SEED = 20261022
inventory = json.loads((HERE / 'drive-inventory.json').read_text())
remote = {x['id']: x for x in inventory['files']}
rows = list(csv.DictReader((ROOT / 'selfshot-reid/reports/manifest.csv').open()))
groups = defaultdict(list)
for row in rows:
    drive_id = row['image_id'].split(':')[0]
    group = row['physical_id'] or row['candidate_physical_id']
    box = json.loads(row['bbox_xyxy'])
    if drive_id not in remote or group == 'MC_020' or min(box[2]-box[0], box[3]-box[1]) < 224:
        continue
    if row['rgb_quality'] in ('reject', 'unusable'):
        continue
    groups[group].append(row)
rng = random.Random(SEED)
selected_groups = sorted(rng.sample(sorted(groups), 15))
records = []
for i, group in enumerate(selected_groups, 1):
    row = rng.choice(sorted(groups[group], key=lambda x: x['image_id']))
    drive_id = row['image_id'].split(':')[0]
    raw = Path(row['source_path'])
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == row['sha256']
    record = {**row, 'selection_id': f'S{i:02d}', 'group_id': group, 'drive_id': drive_id,
              'drive_metadata': remote[drive_id], 'physical_identity_confirmed': bool(row['physical_id'])}
    records.append(record)
payload = {'seed': SEED, 'eligible_group_count': len(groups), 'eligible_object_image_rows': sum(map(len, groups.values())),
           'selection_policy': 'Uniform sample of 15 candidate/confirmed identity groups, then one uniform eligible image per group. MC_020 mini-case and crops under 224px excluded. Known MC_014/015 merged by existing identity mapping. No DINO scores used.',
           'physical_identity_caveat': 'Pending folder IDs remain provisional; fifteen distinct physical objects are not established.',
           'records': records}
dest = HERE / 'selection.json'
if dest.exists():
    assert json.loads(dest.read_text()) == payload, 'Selection already frozen; refuse to replace.'
else:
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'seed': SEED, 'eligible_groups': len(groups), 'selected': [(r['selection_id'],r['group_id'],r['source_filename'],r['image_id']) for r in records]},ensure_ascii=False,indent=2))
