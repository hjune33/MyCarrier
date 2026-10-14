"""Offline reconciliation preserves independent evidence and cannot promote AI proposals."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parents[1]))
import prepare_evaluation as e


def fixture(n=13):
    records=[]
    for i in range(n):
        records.append(dict(sequence_name='s',frame_number=i,image=f'suitcase/s/images/frame{i+10}.jpg',
            mask=f'suitcase/s/masks/frame{i+10}.png',timestamp=float(i),proposed_role='Query',
            quality_search={'score':i},files={'image':{'sha256':str(i)}},
            quality_metrics={'dhash':hashlib.sha256(str(i).encode()).hexdigest()[:16]}))
    human={e.key(r):dict(sequence_name='s',frame_number=r['frame_number'],image=r['image'],mask=r['mask'],
        decision='pending',reviewer='',reviewed_at='',reason='') for r in records}
    codex={k:{**u,'proposed_role':'Exclude','quality_problems':'sheet issue','mask_problems':'unknown','view_label':'pending','reason':'AI'} for k,u in human.items()}
    cg={k:{**u,'visual_recommendation':'deprioritize_for_diverse_enrollment_query'} for k,u in human.items()}
    metrics=[dict(sequence_name=r['sequence_name'],frame_number=r['frame_number'],semantic_mask_decision='pending') for r in records]
    obs=[dict(sequence_name='s',frame_number=i,rgb='candidate',mask='candidate',view=['front','side','back'][i%3]) for i in range(n)]
    return records,human,codex,cg,obs,metrics


class PreparationTests(unittest.TestCase):
    def test_sources_and_human_are_preserved_and_deprioritize_is_not_reject(self):
        rr,h,c,g,o,m=fixture();before=copy.deepcopy((h,c,g));o[0]['mask']='reject'
        rows=e.reconcile(rr,h,c,g,o,m,{'s':'ChatGPT context'})
        self.assertEqual((h,c,g),before)
        self.assertEqual(rows[0]['support_level'],'A_rgb_only_candidate')
        self.assertTrue(all(r['human_decision']=='pending' and r['selection_recommendation']=='deprioritize' for r in rows))
        self.assertTrue(all(r['physical_group']==r['hard_negative_with']=='' and r['identity_status']=='pending' for r in rows))
        self.assertEqual(json.loads(rows[0]['human_input']),h[('s',0)])
        self.assertTrue(rows[0]['source_conflict_pending'])

    def test_missing_duplicate_wrong_path_and_filename_offset(self):
        rr,h,*_=fixture();rows=list(h.values())
        self.assertEqual(len(e.keyed(rows,rr)),13)  # native filename intentionally differs from annotation ID
        for bad in (rows[:-1],rows+[rows[0]], [{**rows[0],'image':'wrong'}]+rows[1:]):
            with self.assertRaises(ValueError):e.keyed(bad,rr)
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'bad.csv';f.write_text('sequence_name,frame_number\ns,1,unexpected\n')
            with self.assertRaises(ValueError):e.csv_rows(f)
            f.write_text('sequence_name,sequence_name\ns,s\n')
            with self.assertRaisesRegex(ValueError,'duplicate CSV header'):e.csv_rows(f)

    def test_official_mapping_accepts_filename_offset_and_blocks_spoofed_paths(self):
        rr, *_=fixture(1)
        frames=[dict(sequence_name='s',frame_number=0,image={'path':rr[0]['image'],'size':[200,300]},mask={'path':rr[0]['mask']},meta={'frame_type':'train_known'})]
        e.validate_metadata_correspondence(rr,frames)
        for bad in ({**rr[0],'mask':'other.png'},{**rr[0],'frame_number':99},{**rr[0],'sequence_name':'../s'}):
            with self.assertRaises(ValueError):e.validate_metadata_correspondence([bad],frames)
        frames[0]['meta']['frame_type']='test_unseen'
        with self.assertRaisesRegex(ValueError,'hidden'):e.validate_metadata_correspondence(rr,frames)

    def test_ai_accept_and_unattributed_human_accept_blocked(self):
        rr,h,c,g,o,m=fixture();o[0]['rgb']='accept'
        with self.assertRaisesRegex(ValueError,'AI original'):e.reconcile(rr,h,c,g,o,m,{})
        o[0]['rgb']='candidate';h[('s',0)]['decision']='accept'
        with self.assertRaisesRegex(ValueError,'reviewer'):e.reconcile(rr,h,c,g,o,m,{})
        h[('s',0)].update(reviewer='actual fixture human',reviewed_at='2026-10-14',reason='synthetic quality decision')
        got=e.reconcile(rr,h,c,g,o,m,{})[0]
        self.assertEqual(got['human_decision'],'accept');self.assertEqual(got['identity_status'],'pending')

    def test_selection_deterministic_hash_time_near_duplicate_and_no_promotion(self):
        rr,h,c,g,o,m=fixture();o[0]['near_duplicate']='1: visual alternate';o[1]['mask']='reject'
        rows=e.reconcile(rr,h,c,g,o,m,{})
        config,proposals=e.suggested_configuration(rr,rows)
        self.assertEqual((config,proposals),e.suggested_configuration(list(reversed(rr)),list(reversed(rows))))
        self.assertFalse(any(v['final_ready'] for v in config['s'].values()))
        self.assertTrue(all(r['split'] is None and r['human_confirmation']=='pending' for r in proposals))
        self.assertNotIn(0,config['s']['rgb']['gallery']+config['s']['rgb']['query'])
        self.assertNotIn(1,config['s']['rgb_mask']['gallery']+config['s']['rgb_mask']['query'])
        selected=config['s']['rgb']['gallery']+config['s']['rgb']['query'];self.assertEqual(len(selected),len(set(selected)))
        rr[2]['files']['image']['sha256']=rr[3]['files']['image']['sha256']
        rr[4]['timestamp']=rr[5]['timestamp']+.001
        rows[4]['timestamp']=rr[4]['timestamp']
        rr[6]['quality_metrics']['dhash']=rr[7]['quality_metrics']['dhash']
        config,_=e.suggested_configuration(rr,rows);selected=config['s']['rgb']['gallery']+config['s']['rgb']['query']
        self.assertFalse({2,3}.issubset(selected));self.assertFalse({6,7}.issubset(selected));self.assertFalse({4,5}.issubset(selected))

    def test_identity_sources_preserved_and_relation_cannot_create_split(self):
        ref=[dict(sequence_a='a',sequence_b='b',frame_a='1',frame_b='2',image_a='a.jpg',image_b='b.jpg',human_relation='pending',identity_status='pending')]
        h=e.pair_keyed(ref,ref);c=e.pair_keyed([{**ref[0],'suggested_relation':'different_evidence'}],ref)
        g=e.pair_keyed([{**ref[0],'visual_relation_evidence':'distinct_design_features_observed'}],ref)
        row=e.reconcile_pairs(h,c,g)[0]
        self.assertEqual(row['identity_status'],'pending');self.assertEqual(row['split_assignment'],'blocked_pending_identity')
        self.assertEqual(json.loads(row['human_input']),ref[0]);self.assertEqual(row['physical_group'],'')
        with self.assertRaises(ValueError):e.pair_keyed([{**ref[0],'frame_a':'9'}],ref)
        with self.assertRaises(ValueError):e.pair_keyed(ref+ref,ref)

    def test_soft_mask_metrics_are_proxies_and_native_rois_in_bounds(self):
        mask=Image.fromarray(np.array([[0,64,128,255],[0,192,255,0]],dtype=np.uint8))
        m=e.mask_metrics(mask);self.assertEqual(m['semantic_mask_decision'],'pending')
        self.assertEqual(m['foreground_fraction_128'],.5)
        for _,b in e.rois(mask.size,m['bbox_128']):
            self.assertTrue(0<=b[0]<b[2]<=mask.width and 0<=b[1]<b[3]<=mask.height)
        with self.assertRaises(ValueError):e.mask_metrics(Image.new('L',(2,2),0))

    def test_cli_respects_active_lock_without_touching_inputs(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);lock=root/'cli.lock';lock.write_text('external job')
            with patch.object(sys,'argv',['prepare_evaluation.py','--data-root',str(root)]):
                self.assertEqual(e.main(),1)
            self.assertEqual(lock.read_text(),'external job')

    def test_metadata_plan_no_network_or_download_and_hidden_frames_filtered(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);e.p.save_json(root/'run-config.json',e.p.read_json(e.p.HERE/'config-inspection.json'))
            rr,h,c,g,o,m=fixture();rr=[{**r,'sequence_name':e.PRIORITY[0]} for r in rr]
            # Real alternative_frames enforces temporal gaps; there is space between 13 time-spaced frames.
            ff=[dict(sequence_name=e.PRIORITY[0],frame_number=i,frame_timestamp=i/10,
                image={'path':f'i{i}','size':[400,600]},mask={'path':f'm{i}'},meta={'frame_type':'train_known'},
                viewpoint={'R':np.eye(3).tolist(),'T':[i/100,1,0]}) for i in range(121)]
            ff.append({**ff[0],'frame_number':999,'image':{'path':'hidden','size':[400,600]},'meta':{'frame_type':'test_unseen'}})
            idx={f[k]['path']:{'compressed':5,'uncompressed':10} for f in ff for k in ('image','mask')}
            config={s:{'rgb_mask':{'minimum_additional_frames_by_count':4 if s==e.PRIORITY[0] else 0}} for s in e.PRIORITY}
            with patch.object(e.p,'metadata',return_value=ff),patch.object(e.p,'indexes',return_value=idx),patch.object(e.p,'worker',side_effect=AssertionError('network forbidden')):
                plan=e.planned_alternatives(root,rr,config)
            self.assertLessEqual(len(plan),4);self.assertTrue(plan)
            self.assertTrue(all(r['quality']=='unseen_pending' and not r['download_authorized'] and r['frame_number']!=999 for r in plan))


if __name__=='__main__':unittest.main()
