"""Loopback-only real MPS smoke using five generated synthetic JPEGs.

This is registration/storage plumbing verification, not physical five-view or
Re-ID accuracy evidence. No research/Test image, training or tunnel is used.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time

import httpx
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ('front', 'side', 'back', 'top', 'bottom')


def photo(index):
    with Image.new('RGB', (640, 640), (145, 150, 155)) as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((64, 48, 576, 592), fill=(160+index*8, 75+index*3, 60))
        for x in range(80+index, 560, 14+index):
            draw.line((x, 70, x, 570), fill=(50, 35, 30), width=4)
        draw.rectangle((95+index*13, 100, 185+index*13, 190), fill=(215, 180, 125))
        buffer = io.BytesIO(); image.save(buffer, format='JPEG', quality=90)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8042)
    args = parser.parse_args()
    if args.output.exists() or (args.data_dir/'carriers.db').exists():
        parser.error('Use fresh output and synthetic-only data paths; nothing will be overwritten')
    args.data_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    base = f'http://127.0.0.1:{args.port}'
    raw = [photo(i) for i in range(5)]
    region = [.1, .075, .9, .925]
    report = {'scope': 'generated synthetic JPEGs through actual fixed Last2/MPS, loopback only',
              'research_Test_images_used': False, 'actual_phone_or_physical_angle_validation': False,
              'training_threshold_tuning': False, 'independent_accuracy_evaluation': False}
    expected = None
    for phase in ('initial', 'restart'):
        log_path = args.data_dir/f'{phase}.log'
        fd = os.open(log_path, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'ab', buffering=0) as log:
            process = subprocess.Popen([str(ROOT/'.venv-live/bin/python'),str(ROOT/'scripts/run_live_demo.py'),
                '--port',str(args.port),'--data-dir',str(args.data_dir)],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=base, timeout=30, trust_env=False) as client:
                for _ in range(60):
                    if process.poll() is not None:
                        raise RuntimeError('Synthetic-only MPS server stopped; inspect its private runtime log')
                    try:
                        if client.get('/demo/session', timeout=1).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(.5)
                else:
                    raise RuntimeError('Local MPS server did not become ready')
                login = client.post('/demo/login',json={'password':(args.data_dir/'demo-password.txt').read_text().strip()})
                login.raise_for_status()
                client.headers.update({'Cookie':'mycarrier_demo='+login.cookies.get('mycarrier_demo'),
                                       'X-CSRF-Token':login.json()['csrf_token']})
                health = client.get('/health',params={'verify_model':'true'}).raise_for_status().json()
                assert health['model']['device']=='mps' and health['model_integrity']['model_state_unchanged']
                assert health['model']['checkpoint_sha256']=='97ad652a78d76bfa850163e5699145185ec8eb7461969940ff423b42988ae973'
                assert health['threshold_policy']['threshold']==.7254211227258719
                report[phase] = {'device':'mps','fixed_model_sha256':health['model']['checkpoint_sha256']}
                if phase=='initial':
                    assert health['carriers']==0
                    quality = client.post('/registration/guided/check',data={'region':json.dumps(region)},
                        files={'file':('synthetic.jpg',raw[0],'image/jpeg')}).raise_for_status().json()
                    assert quality['acceptable'] and quality['region_source']=='user_region'
                    started = time.perf_counter()
                    response = client.post('/register/guided',data={'regions':json.dumps([region]*5),
                        'views_confirmed':'true','display_name':'SYNTHETIC local smoke only'},
                        files=[('files',(f'{i}.jpg',value,'image/jpeg')) for i,value in enumerate(raw)])
                    response.raise_for_status(); record=response.json()
                    report[phase]['registration_ms']=(time.perf_counter()-started)*1000
                    assert record['image_count']==5 and record['live_compatible'] and 'embedding' not in record
                    expected={'carrier_id':record['carrier_id'],'prototype_sha256':record['prototype_sha256']}
                    started=time.perf_counter()
                    search=client.post('/search',data={'roi':json.dumps({'source_sha256':hashlib.sha256(raw[2]).hexdigest(),
                        'box':[64,48,576,592]})},files={'file':('synthetic-query.jpg',raw[2],'image/jpeg')}).raise_for_status().json()
                    assert search['top1_id']==expected['carrier_id']
                    report[phase].update(search_ms=(time.perf_counter()-started)*1000,
                        synthetic_query_cosine=search['similarity'],accepted=search['accepted'],image_embeddings=5,
                        quality_policy_sha256=quality['quality_policy_sha256'])
                record=client.get(f'/carriers/{expected["carrier_id"]}').raise_for_status().json()
                assert record['prototype_sha256']==expected['prototype_sha256'] and record['image_count']==5
                for view,value in zip(VIEWS,raw):
                    saved=client.get(f'/carriers/{expected["carrier_id"]}/photos/{view}').raise_for_status()
                    assert saved.content==value
                final=client.get('/health',params={'verify_model':'true'}).raise_for_status().json()
                assert final['model_integrity']['model_state_unchanged']
                report[phase].update(saved_photo_SHAs_verified=5,model_state_unchanged=True,
                    process_RSS_MiB=int(subprocess.check_output(['ps','-p',str(process.pid),'-o','rss='],text=True).strip())/1024)
        finally:
            process.terminate()
            try: process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
    report['restored_prototype_SHA_verified']=True
    report['status']='passed'
    with args.output.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(report))


if __name__=='__main__':main()
