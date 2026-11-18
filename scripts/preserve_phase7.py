"""Preserve selected local models and small Git metadata, without raw media."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'dinov2-carrier-baseline'))
from local_finetuning import LOCK, write_json
from v2_data import load_v2_dataset, sha256_file


def preserve(runs, metadata, archive):
    runs, metadata, archive = Path(runs).resolve(), Path(metadata).resolve(), Path(archive).resolve()
    dataset=load_v2_dataset(ROOT/'audits/2026-11-18/v2-finalization',ROOT/'datasets/phase7-v2-source',expected_lock_sha256=LOCK,repository_root=ROOT,verify_images=True)
    write_json(metadata/'post-training-data-verification.json',{'dataset_lock_sha256':LOCK,'verified_images':len(dataset.rows),'raw_and_pixel_sha_unchanged':True,'all_pinned_evidence_unchanged':True,'test_inference':False})
    selected=[]
    for mode,folder,evaluation in [('frozen','cache-v1','frozen-validation'),('head_only','head-v1','selected-validation'),('lora','lora-v1','selected-validation'),('last2','last2-v1','selected-validation')]:
        run=runs/folder
        if not (run/'completed.json').is_file(): continue
        result=json.loads((run/'completed.json').read_text())
        target=metadata/'models'/mode
        target.mkdir(parents=True,exist_ok=False)
        for name in ['config.json','completed.json','history.json','trainable.json']:
            if (run/name).is_file(): shutil.copyfile(run/name,target/name)
        shutil.copytree(run/evaluation,target/'validation')
        for path in sorted(run.rglob('*')):
            if path.is_file() and path.suffix not in {'.pt','.npz'}:
                selected.append(path)
        if 'best_checkpoint' in result:
            checkpoint=run/result['best_checkpoint']
            if sha256_file(checkpoint)!=result['best_checkpoint_sha256']: raise ValueError('Selected checkpoint changed')
            selected += [checkpoint,run/'restored-validation.npz']
        elif mode=='frozen':
            selected += [run/'embeddings.npz']
    selected += sorted((ROOT/'datasets/phase7-model-base').iterdir())
    inventory={str(path.relative_to(ROOT)):{'bytes':path.stat().st_size,'sha256':sha256_file(path)} for path in selected}
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as bundle:
        for path in selected: bundle.write(path,str(path.relative_to(ROOT)))
        bundle.writestr('MODEL_ARTIFACT_MANIFEST.json',json.dumps(inventory,indent=2)+'\n')
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None: raise ValueError('Archive CRC failed')
        for name,entry in inventory.items():
            digest=hashlib.sha256()
            with bundle.open(name) as stream:
                for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
            if digest.hexdigest()!=entry['sha256']: raise ValueError('Archive readback SHA failed')
    write_json(metadata/'model-artifact-manifest.json',inventory)
    write_json(metadata/'model-preservation.json',{'archive':str(archive.resolve()),'bytes':archive.stat().st_size,'sha256':sha256_file(archive),'member_count':len(inventory),'crc_and_all_member_sha_readback_verified':True,'storage':'same Mac internal SSD','independent_external_model_backup_verified':False,'raw_images_included':False,'github_weights_uploaded':False})
    print(json.dumps({'archive':str(archive),'members':len(inventory),'readback_verified':True}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
    args=p.parse_args();preserve(args.runs,args.metadata,args.archive)
