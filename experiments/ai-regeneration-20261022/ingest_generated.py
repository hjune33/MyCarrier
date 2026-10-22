import hashlib
import json
import shutil
import sys
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
DATA=ROOT/'datasets/ai-regeneration-20261022'
receipt_file=HERE/'generation-receipts.json'
old=json.loads(receipt_file.read_text()) if receipt_file.exists() else []
by_id={x['id']:x for x in old}
for record in json.load(sys.stdin):
    src=Path(record['output_path'])
    assert src.is_file() and src.suffix.lower()=='.png'
    with Image.open(src) as im: im.load(); size=list(im.size)
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    dest=DATA/'generated'/(record['id']+'.png')
    if dest.exists(): assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
    else: shutil.copyfile(src,dest)
    item={k:v for k,v in record.items() if k!='prompt'}
    item.update({'path':str(dest.relative_to(ROOT)),'sha256':digest,'size_wh':size,
                 'prompt_sha256':hashlib.sha256(record['prompt'].encode()).hexdigest(),
                 'selected_using_dino_score':False})
    if record['id'] in by_id: assert by_id[record['id']]==item
    by_id[record['id']]=item
receipt_file.write_text(json.dumps(sorted(by_id.values(),key=lambda x:x['id']),ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'completed':len(by_id),'expected':45,'no_score_selection':True}))
