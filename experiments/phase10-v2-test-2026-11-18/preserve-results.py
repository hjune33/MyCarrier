"""Create a fresh local saved-result archive; never includes images or weights."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
RUN=ROOT/'carrier-runs/phase10-v2-test-2026-11-18/test-once-v1'
ARCHIVE=ROOT/'checkpoints/mycarrier-phase10-v2-test-20261118-results-v1.zip'
if ARCHIVE.exists():raise FileExistsError('Preserve prior archive; never overwrite')
skip={'preservation-before.json','pretest-tests.xml','pretest-tests-v2.xml','local-result-preservation.json'}
files={}
for p in EXP.rglob('*'):
    if (p.is_file() and 'sealed-v1' not in p.parts and 'logs' not in p.parts
            and p.name not in skip and p.suffix.lower() in {'.json','.jsonl','.csv','.xml','.py','.svg'}):
        files[str(p.relative_to(ROOT))]=p
for p in RUN.rglob('*'):
    if p.is_file():files[str(p.relative_to(ROOT))]=p
protocol=json.loads((EXP/'sealed-v2/evaluation-protocol.json').read_text())
for rel in protocol['code_sha256']:
    files[rel]=ROOT/rel
for p in (ROOT/'scripts/tests').glob('test_phase10*.py'):
    files[str(p.relative_to(ROOT))]=p
for rel in ['scripts/review_phase10_cases.py','scripts/tests/test_review_phase10_cases.py',
            'datasets/.locked-v2-test-519976768737ef8fd27e0e9c2.json',
            'audits/2026-11-18/v2-finalization/dataset-lock.json']:
    files[rel]=ROOT/rel
for name,path in files.items():
    if path.is_symlink() or '..' in Path(name).parts or Path(name).is_absolute():
        raise ValueError('Unsafe archive input')
    if path.suffix.lower() in {'.pt','.pth','.safetensors','.jpg','.jpeg','.png','.webp','.heic','.avif'}:
        raise ValueError('No source images, thumbnails, or model weights in saved-result archive')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest={name:{'sha256':sha(path),'bytes':path.stat().st_size} for name,path in sorted(files.items())}
readme='''# Phase10 saved result recovery\n\nThis Test is consumed. Never rerun Test inference. The archive contains saved vectors, frozen protocol, guards, code and numeric results, without raw images or model weights. This is a local archive, not an external backup.\n\nAfter extraction, use the matching NumPy/Pillow environment and run from this directory:\n\n```sh\npython - <<'PY'\nimport json, pathlib, sys, numpy as np\nr=pathlib.Path.cwd()\nsys.path[:0]=[str(r/'scripts'),str(r/'dinov2-carrier-baseline')]\nfrom phase10_results import verify_results\ne=r/'experiments/phase10-v2-test-2026-11-18'\np=json.loads((e/'sealed-v2/evaluation-protocol.json').read_text())\nclaimed=json.loads((e/'results-v1/all-results.json').read_text())\nwith np.load(r/'carrier-runs/phase10-v2-test-2026-11-18/test-once-v1/test-embeddings.npz',allow_pickle=False) as f:\n vectors=f['embeddings'].copy()\nprint(verify_results(p['test_rows'],vectors,p,claimed))\nPY\n```\n\nThis verifies fixed saved results without model or image I/O. Original absolute-path guard records must remain intact; their existence is never reset by relocation. Full original models/data are separate, preserved artifacts.\n'''
with zipfile.ZipFile(ARCHIVE,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for name,path in sorted(files.items()):z.write(path,name)
    z.writestr('phase10-result-manifest.json',json.dumps(manifest,indent=2)+'\n')
    z.writestr('README-PHASE10-RESULTS.md',readme)
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))
    for name,entry in manifest.items():
        raw=z.read(name)
        assert len(raw)==entry['bytes'] and hashlib.sha256(raw).hexdigest()==entry['sha256']
record={'schema':'phase10-local-result-preservation-v1','archive_path':str(ARCHIVE),
        'archive_sha256':sha(ARCHIVE),'archive_bytes':ARCHIVE.stat().st_size,
        'manifested_files':len(manifest),'zip_entries':len(manifest)+2,
        'CRC_and_all_manifested_member_SHA_verified':True,'includes_saved_Test_vectors':True,
        'raw_images_or_model_weights_included':False,'external_backup_verified':False,
        'scope':'Local independent copy of one-pass vectors/frozen conditions/receipts/code/results, not complete original data/model backup',
        'standalone_saved_result_verification_recipe':'README-PHASE10-RESULTS.md',
        'source_manifest_sha256':hashlib.sha256(json.dumps(manifest,indent=2).encode()+b'\n').hexdigest()}
with (EXP/'local-result-preservation.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record,indent=2))
