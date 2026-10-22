import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / 'datasets/ai-regeneration-20261022'
for name in ('originals', 'references', 'generated', 'prepared', 'review'):
    (DATA / name).mkdir(parents=True, exist_ok=True)
selection = json.loads((HERE/'selection.json').read_text())
current = {x['id']: x for x in json.loads((HERE/'source-metadata-current.json').read_text())['files']}
old = {x['id']: x for x in json.loads((ROOT/'selfshot-reid/reports/source-metadata.json').read_text())['files']}
checks = []
for r in selection['records']:
    sid = r['selection_id']; m = current[r['drive_id']]; previous = old[r['drive_id']]
    raw = Path(r['source_path']); crop = Path(r['crop_path'])
    assert m['title'] == r['source_filename']
    assert int(m['size']) == raw.stat().st_size
    assert m['modified_time'] == previous['modified_time']
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == r['sha256']
    assert hashlib.sha256(crop.read_bytes()).hexdigest() == r['crop_sha256']
    raw_dest = DATA/'originals'/(sid+'.jpg'); reference = DATA/'references'/(sid+'.png')
    for src,dst in ((raw,raw_dest),(crop,reference)):
        if dst.exists(): assert dst.read_bytes() == src.read_bytes()
        else: shutil.copyfile(src,dst)
    checks.append({'id':sid,'drive_id':r['drive_id'],'reference':str(reference.relative_to(ROOT)),
                   'source_sha256':r['sha256'],'reference_sha256':r['crop_sha256'],
                   'remote_id_name_size_mtime_match':True,'remote_content_checksum_verified':False,
                   'bytes_reused_from_previous_drive_download':True})
for start in (0,5,10):
    board=Image.new('RGB',(1600,460),'white'); draw=ImageDraw.Draw(board)
    for n,r in enumerate(selection['records'][start:start+5]):
        with Image.open(DATA/'references'/(r['selection_id']+'.png')) as source:
            im=ImageOps.contain(source.convert('RGB'),(310,390))
        board.paste(im,(n*320+(320-im.width)//2,45+(395-im.height)//2))
        draw.text((n*320+10,10),r['selection_id']+' '+r['group_id'],fill='black')
    board.save(DATA/'review'/f'sources-{start+1:02d}-{start+5:02d}.jpg',quality=95)
(HERE/'source-verification.json').write_text(json.dumps({'records':checks,'selection_frozen_before_generation':True,'model_inference_run':False},indent=2)+'\n')
print(json.dumps({'reference_count':len(checks),'source_sha_checks':len(checks),'current_metadata_checks':len(checks),'new_downloads':0,'data_directory':str(DATA)}))
