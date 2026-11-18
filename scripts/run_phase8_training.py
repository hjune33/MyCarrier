"""Repeat the unchanged Phase 7 pipeline under new seeds, locally only."""
from __future__ import annotations
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'carrier-runs/phase8-local-2026-11-18'
CACHE=ROOT/'carrier-runs/phase7-local-2026-11-18/cache-v1'
META=ROOT/'experiments/phase8-local-2026-11-18'


def run_child(command,output,log,event_path,max_seconds=2700):
    if output.exists():
        raise FileExistsError(f'Use a fresh run directory: {output}')
    record={'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'command':command,'cwd':str(ROOT),'output':str(output),'log':str(log)}
    with event_path.open('a') as stream:stream.write(json.dumps(record)+'\n')
    started=time.monotonic()
    with log.open('x') as stream:
        child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        while child.poll() is None:
            if time.monotonic()-started>max_seconds:
                child.terminate()
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                raise RuntimeError('Pre-registered local wall-clock limit exceeded; epoch checkpoints retained')
            time.sleep(1)
        if child.returncode:
            raise RuntimeError(f'Child failed; inspect {log}')
    with event_path.open('a') as stream:
        stream.write(json.dumps({'finished_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                'command':command,'seconds_including_input_verification':time.monotonic()-started})+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['heads','adapters'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[43,44])
    p.add_argument('--families',nargs='+',choices=['last2','lora'],default=['last2','lora'])
    args=p.parse_args(argv)
    if set(args.seeds)-{43,44}:p.error('Phase 8 permits the pre-registered repeat seeds43/44 only')
    verification=json.loads((META/'input-verification.json').read_text())
    if verification['train_validation_raw_and_pixel_verified']!={'train':1254,'validation':282}:
        raise ValueError('Missing current input gate')
    logs=META/'logs';logs.mkdir(parents=True,exist_ok=True)
    RUNS.mkdir(parents=True,exist_ok=True)
    events=META/'execution-events.jsonl'
    for family in (['head'] if args.stage=='heads' else args.families):
        for seed in args.seeds:
            mode='head_only' if family=='head' else family
            output=RUNS/f'{family}-seed{seed}-v1'
            base=[sys.executable,str(ROOT/'dinov2-carrier-baseline/local_finetuning.py'),
                  '--source-root',str(ROOT/'datasets/phase7-v2-source'),
                  '--model-dir',str(ROOT/'datasets/phase7-model-base'),
                  '--mode',mode,'--seed',str(seed),'--output',str(output)]
            if family=='head':
                base += ['--cache',str(CACHE),'--device','cpu','--epochs','100','--lr','0.001']
            else:
                parent=RUNS/f'head-seed{seed}-v1'
                done=json.loads((parent/'completed.json').read_text())
                base += ['--initial-head',str(parent/done['best_checkpoint']),
                         '--device','mps','--epochs','5','--lr','0.00001' if family=='last2' else '0.0001']
            print(json.dumps({'event':'start','family':family,'seed':seed}),flush=True)
            run_child(base,output,logs/f'{family}-seed{seed}-training.log',events)
            done=json.loads((output/'completed.json').read_text())
            if done['unique_train_images_seen']!=1254 or not done['frozen_unchanged']:
                raise RuntimeError('Incomplete training or frozen mutation')
            restore=[sys.executable,str(ROOT/'scripts/verify_phase7_checkpoint.py'),
                '--run-dir',str(output),'--source-root',str(ROOT/'datasets/phase7-v2-source'),
                '--model-dir',str(ROOT/'datasets/phase7-model-base'),'--device','cpu' if family=='head' else 'mps',
                '--vectors-output',str(output/'restored-validation.npz'),
                '--output',str(META/f'{family}-seed{seed}-fresh-restoration.json')]
            if family=='head':restore += ['--cache',str(CACHE)]
            run_child(restore,META/f'{family}-seed{seed}-fresh-restoration.json',logs/f'{family}-seed{seed}-restoration.log',events)
            print(json.dumps({'event':'completed','family':family,'seed':seed,'metrics':done['metrics']}),flush=True)

if __name__=='__main__':main()
