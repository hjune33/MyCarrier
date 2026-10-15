"""Offline synthetic fixtures; these are not real suitcase/model accuracy."""
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).parents[1]))
import prepare as p
import evaluate as e


def item(pid,n,**kwargs):
    return {'physical_id':pid,'image_id':pid+str(n),'sha256':pid+str(n),'source_type':'photo_original',
        'view_label':['정면','측면','후면','상단'][n%4],'object_count':1,'source_filename':str(n),
        'source_folder':'fixture','model_family':'unverified','color':'black',**kwargs}


class IdentityTests(unittest.TestCase):
    def test_user_confirmed_relations(self):
        self.assertEqual(p.identity_for('캐리어14_블랙_소프트_test4'),p.identity_for('캐리어15_블랙_소프트_test5'))
        self.assertEqual(p.identity_for('캐리어05_네이비_브라운지퍼','small'),'MC_005_NAVY_SMALL')
        self.assertNotEqual(p.identity_for('캐리어05_네이비_브라운지퍼','small'),p.identity_for('캐리어05_네이비_브라운지퍼','large'))
        self.assertNotEqual(p.identity_for('캐리어05_네이비_브라운지퍼','small'),p.identity_for('캐리어05_그레이_브라운지퍼','small'))
        self.assertIn('MC_005_GRAY_SMALL',p.CONFIRMED)

    def test_unconfirmed_is_not_truth_and_color_merge_blocked(self):
        row={'candidate_physical_id':'MC_001','physical_id':'A','status':'pending','evidence':'','reviewer':'','reviewed_at':''}
        with self.assertRaisesRegex(ValueError,'pending'):p.validate_identities([row])
        rows=[{**row,'candidate_physical_id':k,'status':'confirmed','evidence':'user','reviewer':'user','reviewed_at':'2026-10-15','physical_id':k} for k in p.CONFIRMED]
        rows[1]['physical_id']=rows[0]['physical_id']
        with self.assertRaises(ValueError):p.validate_identities(rows)

    def test_same14_15_never_negative(self):
        a=item('MC_014_015_BLACK_SOFT',1);b=item('MC_014_015_BLACK_SOFT',2)
        with self.assertRaisesRegex(ValueError,'DIFFERENT'):e.validate_negative(a,b)

    def test_pending_gate_before_model(self):
        rows=[{'candidate_physical_id':'MC_001','physical_id':'','status':'pending','evidence':'','reviewer':'','reviewed_at':''}]
        with self.assertRaisesRegex(ValueError,'stop before model'):p.check_ready([],rows)


class CropTests(unittest.TestCase):
    def test_unapproved_manual_ROI_invalidates_AI_readiness_and_preserves_old_outputs(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);root=base/'data';root.mkdir();(root/'originals').mkdir();report=base/'report';observations=[];files=[];checks=[]
            for n,view in enumerate(['정면','측면']):
                fid='source'+str(n);path=root/'originals'/(fid+'.jpg');Image.new('RGB',(80,120),'blue').save(path)
                files.append({'id':fid,'title':f'캐리어05_네이비_단독_{view}_01.jpg','source_folder':'캐리어05_네이비_브라운지퍼','size':path.stat().st_size})
                checks.append({'file_id':fid,'sha256':p.sha(path.read_bytes())})
                observations.append({'file_id':fid,'size_variant':'small','bbox_norm_xyxy':[.1,.1,.9,.9],
                    'safe_norm_xyxy':None,'rgb_proposal':'candidate','roi_confidence':'clear','model_family':'fixture','color':'navy',
                    'roi_evidence':'AI fixture','quality_evidence':'AI fixture'})
            p.save_json(root/'drive-inventory.json',{'files':files});p.save_json(root/'download-verification.json',checks)
            obs=base/'observations.json';p.save_json(obs,observations)
            result=p.prepare(root,report,obs);prior=Path(result['review_page']);prior_bytes=prior.read_bytes()
            self.assertEqual(result['confirmed_identity_AI_RGB_ready'],2)
            rr=p.rows_csv(report/'rgb-review.csv');rr[0]['x0']='12';p.csv_out(report/'rgb-review.csv',p.ROI_REVIEW_FIELDS,rr)
            result=p.prepare(root,report,obs);self.assertEqual(result['confirmed_identity_AI_RGB_ready'],1)
            self.assertEqual(prior.read_bytes(),prior_bytes)
            rr[0].update(roi_status='accept',rgb_status='accept',reviewer='fixture human',reviewed_at='2026-10-15',evidence='fixture approval, not real data')
            p.csv_out(report/'rgb-review.csv',p.ROI_REVIEW_FIELDS,rr)
            self.assertEqual(p.prepare(root,report,obs)['confirmed_identity_AI_RGB_ready'],2)

    def test_import_checks_sha_and_leaves_original_and_video_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);source=base/'source';source.mkdir();report=base/'report';report.mkdir();root=base/'data'
            image=source/'사진.jpg';Image.new('RGB',(50,80),'blue').save(image);before=image.read_bytes()
            (source/'unused.mov').write_bytes(b'not an image')
            metadata={'files':[{'id':'abc','title':'사진.jpg','size':len(before)}]}
            p.save_json(report/'source-metadata.json',metadata)
            p.csv_out(report/'source-inventory.csv',['drive_file_id','sha256'],[{'drive_file_id':'abc','sha256':p.sha(before)}])
            self.assertEqual(p.import_local(root,report,source)['reused'],0)
            self.assertEqual(p.import_local(root,report)['reused'],1)
            self.assertEqual(image.read_bytes(),before);self.assertFalse(list(root.rglob('*.mov')))
            (root/'originals/abc.jpg').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'preserve'):p.import_local(root,report)

    def test_import_missing_data_does_not_invent_images(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);report=base/'report';report.mkdir()
            p.save_json(report/'source-metadata.json',{'files':[{'id':'a','title':'missing.jpg','size':3}]})
            p.csv_out(report/'source-inventory.csv',['drive_file_id','sha256'],[{'drive_file_id':'a','sha256':'bad'}])
            with self.assertRaisesRegex(ValueError,'missing verified original'):p.import_local(base/'data',report)

    def test_multi_object_padding_cannot_include_neighbor(self):
        image=Image.new('RGB',(100,100),'black');image.paste((255,0,0),(50,0,100,100))
        crop,params=p.rgb_roi(image,[10,10,49,90],[0,0,49,100])
        self.assertEqual(params['padded_xyxy'][2],49)
        self.assertFalse(np.asarray(crop)[:,:,0].any())
        with self.assertRaisesRegex(ValueError,'contain'):p.rgb_roi(image,[10,10,55,90],[0,0,49,100])

    def test_exif_orientation_and_source_hash_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'originals').mkdir();im=Image.new('RGB',(30,60),'blue');exif=Image.Exif();exif[274]=6
            path=root/'originals/x.jpg';im.save(path,exif=exif);before=path.read_bytes()
            image,hash_,orientation,_=p.verify_original(root,{'id':'x','size':len(before)})
            self.assertEqual(image.size,(60,30));self.assertEqual(orientation,6)
            self.assertEqual(hash_,p.sha(before));self.assertEqual(before,path.read_bytes())
            self.assertEqual(p.normalized_roi([0,0,.5,1],image.size),[0,0,30,30])

    def test_letterbox_keeps_all_object_corners(self):
        im=Image.new('RGB',(50,200),'red');box=p.letterbox(im)
        self.assertEqual(box.size,(224,224));self.assertEqual(box.getpixel((112,0)),(255,0,0))
        self.assertEqual(box.getpixel((112,223)),(255,0,0));self.assertEqual(box.getpixel((0,0)),(128,128,128))

    def test_invalid_bbox_rejected(self):
        for box in [[0,0,1.1,1],[.5,0,.4,1],[0,0,float('nan'),1]]:
            with self.assertRaises(ValueError):p.normalized_roi(box,(100,100))


class EvaluationTests(unittest.TestCase):
    def setUp(self):self.rows=[item(k,n) for k in ('A','B') for n in range(4)]

    def test_deterministic_gallery_and_equal_paired_queries(self):
        g,q=e.protocol(self.rows,2);g_rev,q_rev=e.protocol(list(reversed(self.rows)),2)
        self.assertEqual(g,g_rev);self.assertEqual(q,q_rev)
        one={k:[v[0]] for k,v in g.items()};e.validate_disjoint(one,q)
        emb={r['image_id']:np.array([1.,0.]) if r['physical_id']=='A' else np.array([0.,1.]) for r in self.rows}
        a=e.rank_rows(one,q,emb,'mean');b=e.rank_rows(g,q,emb,'max')
        self.assertEqual([r['image_id'] for r in a],[r['image_id'] for r in b])
        self.assertEqual(e.metrics(a,2)['top1'],1.)

    def test_shared_original_multi_ROI_cannot_cross_sides(self):
        a=item('A',0,sha256='same original');b=item('B',1,sha256='same original')
        with self.assertRaisesRegex(ValueError,'source SHA'):e.validate_disjoint({'A':[a]},[b])
        # Both sides on Query or Gallery are allowed, but observations are correlated.
        e.validate_disjoint({'A':[a],'B':[b]},[item('A',2)])

    def test_mean_is_normalized_and_max_is_distinct(self):
        g={'A':[item('A',0),item('A',1)],'B':[item('B',0)]};q=item('A',2)
        emb={'A0':[1,0],'A1':[0,1],'B0':[-1,0],'A2':[1,0]}
        self.assertAlmostEqual(e.scores_for(q,g,emb,'mean')['A'],2**-.5)
        self.assertAlmostEqual(e.scores_for(q,g,emb,'max')['A'],1.)
        with self.assertRaises(ValueError):e.unit([0,0])

    def test_failure_margin_and_true_rank(self):
        g={'A':[item('A',0)],'B':[item('B',0)],'C':[item('C',0)]};q=[item('A',1)]
        emb={'A0':[0,1],'B0':[1,0],'C0':[-1,0],'A1':[1,0]}
        r=e.rank_rows(g,q,emb,'mean')[0]
        self.assertFalse(r['correct']);self.assertEqual(r['true_rank'],2)
        self.assertEqual(r['positive_minus_negative_margin'],-1.)
        self.assertEqual(e.metrics([r],3)['top3'],1.)

    def test_no_silent_insufficient_query_metrics(self):
        g,q=e.protocol([item('A',0),item('B',0)],2)
        self.assertEqual(g,{});self.assertEqual(q,[])
        self.assertNotIn('top1',e.metrics([],0))

    def test_all_RGB_pairs_include_distractor_only_ID_but_no_positive(self):
        rows=[item('A',0),item('A',1),item('B',0),item('C',0)]
        emb={'A0':[1,0],'A1':[0,1],'B0':[1,.1],'C0':[-1,0]}
        pairs,physical=e.pairwise_negatives(rows,emb)
        self.assertEqual(len(pairs),5);self.assertEqual(len(physical),3)
        self.assertTrue(any({r['physical_a'],r['physical_b']}=={'B','C'} for r in pairs))
        self.assertTrue(all(r['physical_a']!=r['physical_b'] for r in pairs))

    def test_csv_repeatable_and_human_edits_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'review.csv';fields=['image_id','sha','decision'];r=[{'image_id':'a','sha':'fixed','decision':'pending'}]
            p.preserve_review(path,fields,r,'image_id',['image_id','sha']);first=path.read_bytes()
            p.preserve_review(path,fields,r,'image_id',['image_id','sha']);self.assertEqual(path.read_bytes(),first)
            edited=[{**r[0],'decision':'human reject'}];p.csv_out(path,fields,edited)
            self.assertEqual(p.preserve_review(path,fields,r,'image_id',['image_id','sha']),edited)
            with self.assertRaises(ValueError):p.preserve_review(path,fields,[{**r[0],'sha':'changed'}],'image_id',['image_id','sha'])


if __name__=='__main__':unittest.main()
