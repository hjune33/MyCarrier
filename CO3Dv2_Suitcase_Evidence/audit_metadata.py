"""Offline reproduction: python3 audit_metadata.py [evidence_directory]. No model/network."""
import collections
import gzip
import hashlib
import json
import pathlib
import sys
import zipfile

root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent
results = {}
for filename in ('suitcase_000.zip', 'suitcase_000_singlesequence.zip'):
    with zipfile.ZipFile(root / filename) as z:
        frames = json.loads(gzip.decompress(z.read('suitcase/frame_annotations.jgz')))
        sequences = json.loads(gzip.decompress(z.read('suitcase/sequence_annotations.jgz')))
        counts = collections.Counter(f['sequence_name'] for f in frames)
        visible = [f for f in frames if f.get('meta', {}).get('frame_type') != 'test_unseen']
        result = {
            'frames': len(frames),
            'unique_image_paths': len({f['image']['path'] for f in frames}),
            'sequences': len(sequences),
            'unique_sequences': len({s['sequence_name'] for s in sequences}),
            'mean': len(frames) / len(counts),
            'min': min(counts.values()), 'max': max(counts.values()),
            'non_hidden_records': len(visible),
            'metadata_zip_sha256': hashlib.sha256((root / filename).read_bytes()).hexdigest(),
        }
        assert len(sequences) == len(counts)
        if filename == 'suitcase_000.zip':
            archives = [json.loads(p.read_text()) for p in sorted(root.glob('suitcase_*.zip.directory.json'))
                        if 'singlesequence' not in p.name]
            image_entries = [e for a in archives for e in a['entries']
                             if '/images/' in e['name'] and e['name'].endswith('.jpg')]
            expected = {f['image']['path'] for f in frames}
            observed = {e['name'] for e in image_entries}
            assert expected == observed and len(image_entries) == len(expected)
            result['zip_image_entries'] = len(image_entries)
            heads = json.loads((root / 'head-probes.json').read_text())
            result['compressed_bytes'] = sum(int(x['headers']['content-length']) for x in heads
                                             if 'singlesequence' not in x['url'])
            result['uncompressed_file_bytes'] = sum(e.file_size for e in z.infolist()) + sum(
                e['uncompressed'] for a in archives for e in a['entries'])
            result['unmatched_paths'] = len(expected ^ observed)
        results[filename] = result
print(json.dumps(results, indent=2))
