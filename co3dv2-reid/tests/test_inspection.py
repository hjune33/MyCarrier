"""Synthetic inspection evidence must never become a real-data approval."""
import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
import inspect_candidates as m
p = m.p
CONFIG = p.read_json(p.HERE / 'config-inspection.json')


def frames(s):
    return [{'sequence_name': s, 'frame_number': i, 'frame_timestamp': i / 10,
             'image': {'path': f'suitcase/{s}/images/frame{i + 9:06d}.jpg', 'size': [200, 300]},
             'mask': {'path': f'suitcase/{s}/masks/frame{i + 9:06d}.png'},
             'meta': {'frame_type': 'train_known'},
             'viewpoint': {'R': np.eye(3).tolist(), 'T': [np.cos(i/100*6.28), np.sin(i/100*6.28), 0]}}
            for i in range(101)]


def write_pair(root, r):
    for kind in ('image', 'mask'):
        image = Image.new('RGB', (300, 200), (r['frame_number'] + 1, 100 if r['sequence_name']=='a' else 120, 70)) if kind=='image' else Image.new('L', (300, 200), 0)
        if kind=='mask':image.paste(255, (50, 30, 250, 180))
        data = io.BytesIO();image.save(data, format='PNG');data = data.getvalue()
        file = p.safe_path(root, r[kind]);file.parent.mkdir(parents=True, exist_ok=True);file.write_bytes(data)
        p.save_json(str(file)+'.verified.json', {'size': len(data), 'crc32': zlib.crc32(data), 'sha256': p.digest(data), 'archive': 'fixture.zip'})


class InspectionTests(unittest.TestCase):
    def test_inspection_replay_mapping_preservation_and_pending_gate(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t);root = base/'inspection';root.mkdir();sources = [base/'old',base/'new']
            p.save_json(root/'run-config.json',CONFIG)
            ff = frames('a')+frames('b');idx = {f[k]['path']: {'archive':'fixture.zip'} for f in ff for k in ('image','mask')}
            grouped = {s:[f for f in ff if f['sequence_name']==s] for s in ('a','b')}
            hashes = {}
            for source,s in zip(sources,('a','b')):
                source.mkdir();p.save_json(source/'run-config.json',CONFIG)
                p.save_json(source/'candidate-summary.json',{'selected_sequences':[s]})
                row = {**dict.fromkeys(p.REVIEW_FIELDS,''),'sequence_name':s,'status':'accept','travel_suitcase':'pass',
                       'identity_status':'pending','reason':'synthetic','reviewer':'fixture','reviewed_at':'2026-10-14'}
                m.write_csv(source/'review.csv',p.REVIEW_FIELDS,[row])
                for f in p.representative(grouped[s],6,.05):write_pair(source,p.frame_record(f,idx))
                hashes.update({file:p.digest(file.read_bytes()) for file in source.rglob('*') if file.is_file()})
            def fake_download(root, config, records, stop_after=None):
                reused = 0
                for r in records:
                    if (root/r['image']).exists():reused+=1
                    else:write_pair(root,r)
                return {'reused':reused*2,'downloaded':(len(records)-reused)*2,'transferred':0}
            args = argparse.Namespace(data_root=root,config=p.HERE/'config-inspection.json',source_root=sources,stop_after=None,report_dir=base/'report')
            notes = {'reviewer':'synthetic AI fixture','reviewed_at':'2026-10-14','scope':'synthetic test only',
                     'sequences':{s:{'profile':s,'summary':'fixture','default_view':'oblique','views':{},'exclude':[0],
                                   'quality':{'0':'fixture crop issue'},'mask':{}} for s in ('a','b')},
                     'comparison_groups':{'fixture':['a','b']},'comparison_frames':{s:[0,50] for s in ('a','b')},
                     'pair_notes':[{'a':'a','b':'b','relation':'different_evidence','evidence':'synthetic structural difference'}]}
            notes_file=base/'visual.json';p.save_json(notes_file,notes);args.visual_notes=notes_file
            with patch.object(p,'indexes',return_value=idx),patch.object(p,'metadata',return_value=ff),patch.object(p,'candidates',return_value=grouped),patch.object(p,'download_records',side_effect=fake_download):
                m.run(args)
                output = root/'inspection'
                first = (output/'proposed-frames.json').read_bytes()
                sheets = {file.name:p.digest(file.read_bytes()) for file in (output/'contact-sheets').glob('*.jpg')}
                csv_file = output/'frame-review.csv'
                with csv_file.open(newline='') as f:rr = list(csv.DictReader(f))
                self.assertEqual(len(rr),26)
                self.assertTrue(all(r['decision']=='pending' and r['additional_review_required']=='yes' for r in rr))
                # Metadata frame IDs may legitimately differ from filename numbers.
                self.assertTrue(all(int(r['filename'][5:11])==int(r['frame_number'])+9 for r in rr))
                rr[0].update(decision='reject',reason='synthetic human input preserved')
                m.write_csv(csv_file,m.FRAME_FIELDS,rr);edited = csv_file.read_bytes()
                m.write_csv(args.report_dir/'frame-review.csv',m.FRAME_FIELDS,rr)
                report_edited=(args.report_dir/'frame-review.csv').read_bytes()
                m.run(args)
                self.assertEqual(first,(output/'proposed-frames.json').read_bytes())
                self.assertEqual(edited,csv_file.read_bytes())
                self.assertEqual(report_edited,(args.report_dir/'frame-review.csv').read_bytes())
                self.assertEqual(sheets,{file.name:p.digest(file.read_bytes()) for file in (output/'contact-sheets').glob('*.jpg')})
                with (output/'frame-review.ai-proposal.csv').open(newline='') as f:ai=list(csv.DictReader(f))
                self.assertTrue(all(r['decision']=='pending' for r in ai))
                self.assertEqual(sum(r['proposed_role']=='Exclude' for r in ai),2)
                with (output/'identity-review.ai-proposal.csv').open(newline='') as f:pair=list(csv.DictReader(f))[0]
                self.assertEqual(pair['suggested_relation'],'different_evidence')
                self.assertEqual(pair['identity_status'],'pending');self.assertEqual(pair['human_relation'],'pending')
                # A changed source review cannot silently reuse a frozen inspection.
                source_csv=sources[0]/'review.csv';source_csv.write_text(source_csv.read_text().replace('synthetic','changed fixture'))
                with self.assertRaisesRegex(ValueError,'inputs changed'):
                    m.run(args)
                source_csv.write_text(source_csv.read_text().replace('changed fixture','synthetic'))
            for file,h in hashes.items():self.assertEqual(h,p.digest(file.read_bytes()))
            records = p.read_json(output/'proposed-frames.json')
            self.assertTrue(all(r['identity_status']=='pending' and not r['identity_confirmed'] and r['split'] is None for r in records))
            self.assertEqual(p.read_json(output/'readiness.json')['final_approved_groups'],0)
            self.assertFalse(any((root/n).exists() for n in ('selected.json','manifest.jsonl','splits.json')))
            notes['pair_notes'][0]['relation']='identity_confirmed';p.save_json(notes_file,notes)
            with self.assertRaisesRegex(ValueError,'final identity cannot'):
                m.visual_review(root,records,m.pair_proposals(records),notes_file,output)

    def test_exact_duplicate_excluded_and_similarity_never_confirms_identity(self):
        rr = []
        for i in range(4):
            rr.append({'sequence_name':'s','frame_number':i,'timestamp':i,'image':f's/{i}.jpg',
                       'viewpoint':frames('s')[i*25]['viewpoint'],'quality_search':{'score':i},
                       'files':{'image':{'sha256':'same' if i<2 else str(i)}},'quality_metrics':{'dhash':'00'}})
        proposals = m.propose_roles(rr)
        self.assertEqual(proposals[1]['proposed_role'],'Exclude')
        others = [{**r,'sequence_name':'t','image':'t/'+str(r['frame_number'])+'.jpg'} for r in proposals]
        pair = m.pair_proposals(proposals+others)[0]
        self.assertTrue(pair['exact_rgb_duplicate'])
        self.assertEqual(pair['identity_status'],'pending')
        self.assertEqual(pair['suggested_relation'],'uncertain')

    def test_source_and_frozen_input_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            with self.assertRaisesRegex(ValueError,'separate'):
                m.collect_sources([root],root,CONFIG)
            file = root/'review.csv'
            m.write_csv(file,m.FRAME_FIELDS,[{**dict.fromkeys(m.FRAME_FIELDS,''),'sequence_name':'a','frame_number':1}])
            with self.assertRaisesRegex(ValueError,'IDs changed'):
                m.write_csv(file,m.FRAME_FIELDS,[{**dict.fromkeys(m.FRAME_FIELDS,''),'sequence_name':'a','frame_number':2}],preserve=True)
            changed={**dict.fromkeys(m.FRAME_FIELDS,''),'sequence_name':'a','frame_number':1,'image':'wrong.jpg'}
            with self.assertRaisesRegex(ValueError,'correspondence changed'):
                m.write_csv(file,m.FRAME_FIELDS,[changed],preserve=True)

    def test_held_proposal_reason_commas_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as t:
            file = Path(t)/'proposal.csv'
            row = ['batch','s','1','0.1','s/images/frame1.jpg','s/masks/frame1.png','1','pass','','','','','front','pending','dark, boundary unclear','ChatGPT_AI_visual_proposal','2026-10-14']
            file.write_text(','.join(m.HELD_FIELDS)+'\n'+','.join(row)+'\n')
            original = file.read_bytes();rr,lines=m.read_held_proposal(file)
            self.assertEqual(lines,[2]);self.assertEqual(rr[0]['reason'],'dark, boundary unclear')
            self.assertEqual(rr[0]['reviewer'],'ChatGPT_AI_visual_proposal')
            self.assertEqual(original,file.read_bytes())
            file.write_text(file.read_text().replace('ChatGPT_AI_visual_proposal','unknown provenance'))
            with self.assertRaisesRegex(ValueError,'ambiguous'):
                m.read_held_proposal(file)


if __name__=='__main__':unittest.main()
