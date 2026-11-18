"""Known evaluation-media denylist from hash-pinned metadata, no image reads."""
from __future__ import annotations
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'dinov2-carrier-baseline'))
from v2_data import load_v2_dataset, sha256_file

LOCK='519976768737ef8fd27e0e9c256cbc492140738b1e54e6beaea4f139f72db2e3'


class ProtectedImagePolicy:
    def __init__(self, raw_hashes, pixel_hashes, *, summary=None):
        self.forbidden_raw_sha256=frozenset(raw_hashes)
        self.forbidden_pixel_sha256=frozenset(pixel_hashes)
        if any(not isinstance(x,str) or re.fullmatch('[0-9a-f]{64}',x) is None
               for x in self.forbidden_raw_sha256|self.forbidden_pixel_sha256):
            raise ValueError('Invalid protection digest')
        self.summary=summary or {}

    @classmethod
    def load(cls, repository_root=ROOT):
        root=Path(repository_root).resolve()
        data=load_v2_dataset(root/'audits/2026-11-18/v2-finalization',
            root/'datasets/phase7-v2-source',expected_lock_sha256=LOCK,
            repository_root=root,verify_images=False)
        protocol=data.protocol
        labels=set(protocol['reserved_source_labels'])|{r['source_label'] for r in data.rows_for('test')}
        groups=set(protocol['reserved_leakage_groups'])|{protocol['leakage_groups'][s]
            for s in labels if s in protocol['leakage_groups']}
        labels|={s for s,g in protocol['leakage_groups'].items() if g in groups}
        raw=set(protocol['reserved_raw_sha256']);pixels=set(protocol['reserved_pixel_sha256'])
        inventory=root/'audits/2026-11-18/media-v1/inventory.csv'
        lock_bytes=(root/'audits/2026-11-18/v2-finalization/dataset-lock.json').read_bytes()
        if hashlib.sha256(lock_bytes).hexdigest()!=LOCK:
            raise ValueError('Protection lock changed after metadata verification')
        lock=json.loads(lock_bytes)
        content=inventory.read_bytes()
        expected=lock['external_files']['audits/2026-11-18/media-v1/inventory.csv']
        if hashlib.sha256(content).hexdigest()!=expected:
            raise ValueError('Protection inventory differs from pinned metadata')
        with io.StringIO(content.decode('utf-8-sig'),newline='') as stream:
            for row in csv.DictReader(stream):
                if row['source_label'] in labels:
                    for target,key in [(raw,'sha256'),(pixels,'pixel_sha256')]:
                        value=row.get(key,'')
                        if re.fullmatch('[0-9a-f]{64}',value):target.add(value)
        for row in data.rows_for('test'):
            raw.add(row['raw_sha256']);pixels.add(row['pixel_sha256'])
        if not raw or not pixels:
            raise ValueError('Missing known evaluation protection metadata')
        return cls(raw,pixels,summary={'dataset_lock_sha256':LOCK,
            'protected_raw_hashes':len(raw),'protected_pixel_hashes':len(pixels),
            'source_metadata_sha256':expected,'metadata_only_no_image_reads':True,
            'phase5_and_v2_test_protected':True,'physical_reservations':5,'unmapped_physical_slots':3,
            'limitation':'Known byte/pixel identity only; transformed photos or unmapped physical identities are not automatically proven excluded'})
