"""Materialize already-authorized Drive raw-file references without storing tokens."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import urllib.request

NAMES = {'IMG_4182.mov', 'IMG_4183.mov', 'IMG_4366.mov', 'IMG_4367.mov'}


def run(manifest, output, receipt):
    rows = json.loads(manifest.read_text())
    if len(rows) != 4 or {r['name'] for r in rows} != NAMES:
        raise ValueError('Only the four user-requested videos are permitted')
    if receipt.exists():
        raise FileExistsError('Keep previous restoration receipts')
    output.mkdir(parents=True, exist_ok=True)
    def materialize(row):
        target = output / row['name']
        if target.exists():
            raise FileExistsError('Do not replace an existing source: ' + row['name'])
        temporary = target.with_suffix(target.suffix + '.partial')
        h, md5, size = hashlib.sha256(), hashlib.md5(), 0
        with urllib.request.urlopen(row['transfer_url'], timeout=60) as response, temporary.open('xb') as stream:
            while block := response.read(1024 * 1024):
                stream.write(block); h.update(block); md5.update(block); size += len(block)
            stream.flush(); os.fsync(stream.fileno())
        if size != row['bytes']:
            raise ValueError('Incomplete raw video: ' + row['name'])
        os.link(temporary, target); temporary.unlink()
        return {k: row[k] for k in ('name', 'id', 'url', 'parent_ids')} | {
            'bytes': size, 'local_sha256': h.hexdigest(), 'local_md5': md5.hexdigest(),
            'local_path': str(target), 'provider_checksum_returned': False,
            'source_reencoded': False}
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            restored = list(pool.map(materialize, rows))
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with receipt.open('x') as f:
            json.dump({'schema': 'phase12-Drive-video-restoration-v1', 'files': restored,
                       'authenticated_transfer_urls_retained': False,
                       'original_Drive_files_changed': False, 'Test_inputs_used': False}, f, indent=2)
            f.write('\n')
        print(json.dumps({'restored': len(restored), 'bytes': sum(r['bytes'] for r in restored)}))
    finally:
        manifest.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    a = p.parse_args()
    run(a.manifest, a.output, a.receipt)
