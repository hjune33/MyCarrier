"""Focused inspection tests. No real review is manufactured by these fixtures."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).parents[1]))
import first_carrier as f


def metadata_frames():
    rr=[]
    for n in range(1,203):
        theta=2*np.pi*(n-1)/201;center=np.array([np.cos(theta),.3,np.sin(theta)])
        rr.append({'sequence_name':f.SEQ,'frame_number':n,'frame_timestamp':float(n-1),
            'image':{'path':f'suitcase/{f.SEQ}/images/frame{n+8}.jpg','size':[100,60]},
            'mask':{'path':f'suitcase/{f.SEQ}/masks/frame{n+8}.png'},'meta':{'frame_type':'train_known'},
            'viewpoint':{'R':np.eye(3).tolist(),'T':(-center).tolist()}})
    return rr


def configuration_fixture():
    meta=metadata_frames();by={r['frame_number']:r for r in meta};nn=sorted(f.GALLERY+f.QUERIES)
    rr=[];obs=[];assets={}
    for n in nn:
        r={'sequence_name':f.SEQ,'frame_number':n,'timestamp':float(n-1),'image':by[n]['image']['path'],
           'mask':by[n]['mask']['path'],'files':{'image':{'sha256':hashlib.sha256(str(n).encode()).hexdigest()}}}
        rr.append(r);obs.append({'frame_number':n,'rgb_proposal':'candidate','mask_proposal':'reject','quality_priority':1})
        assets[f.c.frame_id(r)]={'metrics':{'dhash':hashlib.sha256(str(n).encode()).hexdigest()[:16]},
                               'rgb_sha256':'crop'+str(n),'mask_integrity':'failed'}
    return rr,obs,assets,by


class FirstCarrierTests(unittest.TestCase):
    def test_custom_identity_review_replay_preserves_edits_and_freezes_sources(self):
        row=dict(sequence_a='a',sequence_b='b',source_RGB='[{"image":"original.jpg","sha":"fixed"}]',
                 human_relation='pending',identity_status='pending',reviewer='')
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'identity.csv';f.preserve_identity_review(path,[row])
            edited={**row,'human_relation':'uncertain','reviewer':'test human'}
            f.c.inspection.write_csv(path,list(row),[edited]);before=path.read_bytes()
            f.preserve_identity_review(path,[row]);self.assertEqual(path.read_bytes(),before)
            with self.assertRaisesRegex(ValueError,'source images'):f.preserve_identity_review(path,[{**row,'source_RGB':'changed'}])
            self.assertEqual(path.read_bytes(),before)

    def test_template_retains_manual_roi_and_prior_quality_independently(self):
        r={'sequence_name':f.SEQ,'frame_number':24,'image':'official.jpg','mask':'official.png','size_hw':[100,60],
           'files':{'image':{'sha256':'fixture'}}}
        old=f.c.template([r],{f.c.legacy.key(r):{'decision':'pending'}})[0]
        old.update(x0='3',y0='4',x1='55',y1='95',rgb_status='accept',rgb_source='human',rgb_evidence='visible',
                   reviewer='test human',reviewed_at='2026-10-15')
        before=copy.deepcopy(old)
        row=f.focused_review_template([r],{f.c.legacy.key(r):old},{24:{'proposed_roi_xyxy':[0,0,60,100]}})[0]
        self.assertEqual([row[k] for k in ('x0','y0','x1','y1')],['3','4','55','95'])
        self.assertEqual(row['rgb_status'],'accept');self.assertEqual(row['identity_status'],'pending')
        self.assertEqual(row['mask_status'],'pending');self.assertEqual(old,before)

    def test_changed_human_roi_input_blocks_overwriting_existing_version(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'source';prior=root/'previous';report=root/'report'
            paths={'metadata_sha256':source/'suitcase/frame_annotations.jgz','old_frame_review_sha256':prior/'frame-review.v2.csv',
                   'old_roi_proposals_sha256':prior/'roi-proposals.v2.csv','previous_focus_advice_sha256':prior/'focused-11.chatgpt-proposal.csv'}
            frozen={}
            for key,path in paths.items():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'original');frozen[key]=f.c.p.digest(path.read_bytes())
            f.c.p.save_json(report/'metadata-plan.json',frozen)
            args=SimpleNamespace(source_root=source,previous_report=prior,report_dir=report)
            self.assertEqual(f.validate_frozen_inputs(args),frozen)
            paths['old_frame_review_sha256'].write_bytes(b'user changed ROI')
            with self.assertRaisesRegex(ValueError,'preserve edits'):f.validate_frozen_inputs(args)
            self.assertEqual(paths['old_frame_review_sha256'].read_bytes(),b'user changed ROI')

    def test_metadata_selection_deterministic_hidden_excluded_and_official_paths(self):
        frames=metadata_frames();existing={n:{} for n in sorted(set(f.GALLERY+f.QUERIES+[13,54]))}
        index={r[k]['path']:{'archive':'fixture.zip'} for r in frames for k in ('image','mask')}
        out=f.choose_alternatives(frames,existing,index)
        self.assertEqual(len(out),6)
        self.assertEqual(out,f.choose_alternatives(list(reversed(frames)),existing,index))
        for r in out:
            n=r['frame_number'];self.assertNotIn(n,existing)
            self.assertEqual(r['image'],frames[n-1]['image']['path'])
            self.assertTrue(r['image'].endswith(f'frame{n+8}.jpg'))
            self.assertFalse(r['human_approved']);self.assertEqual(r['semantic_view'],'unseen_pending')
        hidden=copy.deepcopy(frames)
        for r in hidden:
            if r['frame_number'] in {v['frame_number'] for v in out}:r['meta']['frame_type']='test_unseen'
        self.assertFalse({r['frame_number'] for r in out}&{r['frame_number'] for r in f.choose_alternatives(hidden,existing,index)})

    def test_existing_media_are_required_before_download(self):
        with self.assertRaisesRegex(ValueError,'reused'):f.choose_alternatives(metadata_frames(),{}, {})

    def test_geometry_bins_boundaries_and_missing_pose(self):
        self.assertEqual([f.difficulty(x) for x in (0,20,20.001,60,60.01,180)],['Easy','Easy','Medium','Medium','Hard','Hard'])
        frames=metadata_frames();self.assertAlmostEqual(f.angle(frames[0],frames[0]),0,places=5)
        with self.assertRaises(ValueError):f.angle({},frames[0])
        report=f.geometry_report([{'frame_number':111,'image':'official.jpg','timestamp':110}],{r['frame_number']:r for r in frames})
        self.assertEqual(report[0]['semantic_view_approval'],'pending');self.assertFalse(report[0]['recognition_difficulty_validated'])

    def test_recorded_rgb_landmarks_preserved_after_real_three_roi_changes(self):
        report=f.c.p.HERE/'reports/first-carrier'
        observations=f.c.p.read_json(report/'native-observations.json')
        old=[r for r in f.c.legacy.csv_rows(f.c.p.HERE/'reports/rgb-transition/roi-proposals.v2.csv') if r['sequence_name']==f.SEQ]
        old={int(r['frame_number']):r for r in old}
        for n in (94,111,122):
            o=next(o for o in observations if o['frame_number']==n)
            before=f.c.bbox(old[n],(697,1241));after=f.c.bbox(dict(zip(('x0','y0','x1','y1'),o['proposed_roi_xyxy'])),(697,1241))
            with self.assertRaisesRegex(ValueError,'feature point'):f.assert_points_preserved(before,o['visible_RGB_points'])
            f.assert_points_preserved(after,o['visible_RGB_points'])
            self.assertFalse(after['mask_bbox_used'])
        with self.assertRaises(ValueError):f.assert_points_preserved(after,[])

    def test_roi_pixel_correspondence_original_and_mask_independence(self):
        source=Image.fromarray(np.arange(100*60*3,dtype=np.uint8).reshape(100,60,3));original=source.tobytes()
        roi=dict(x0=10,y0=20,x1=50,y1=90);crop,params=f.c.rgb_crop(source,roi)
        self.assertEqual(crop.tobytes(),source.crop(params['padded_xyxy']).tobytes())
        self.assertEqual(source.tobytes(),original)
        # The focused RGB function has no mask input; existing crop tests also
        # exercise missing, corrupt and empty masks against actual byte checkpoints.
        self.assertEqual(f.c.png_bytes(crop),f.c.png_bytes(f.c.rgb_crop(source,roi)[0]))

    def test_gallery_query_proposals_do_not_require_mask(self):
        rr,obs,assets,by=configuration_fixture()
        result,variants=f.propose_configuration(rr,obs,assets,by)
        self.assertEqual(result['status'],'proposal_only');self.assertEqual(len(result['query_proposal']),8)
        self.assertEqual(result['paired_mask_proposal_frames'],0);self.assertFalse(result['human_approved'])
        self.assertFalse(result['final_export_permitted']);self.assertEqual(result['identity_status'],'pending')
        self.assertEqual((result,variants),f.propose_configuration(list(reversed(rr)),list(reversed(obs)),assets,by))
        self.assertFalse(set(result['gallery_proposal'])&set(result['query_proposal']))

    def test_low_quality_or_insufficient_frames_cannot_force_eight_queries(self):
        rr,obs,assets,by=configuration_fixture();obs[0]['rgb_proposal']='pending'
        result,_=f.propose_configuration(rr,obs,assets,by)
        self.assertEqual(result['status'],'insufficient_quality_time_or_duplicates');self.assertEqual(result['query_proposal'],[])
        next(o for o in obs if o['frame_number']==24)['rgb_proposal']='pending'
        result,_=f.propose_configuration(rr,obs,assets,by);self.assertEqual(result['status'],'insufficient_gallery')

    def test_sha_time_and_perceptual_duplicates_block_configuration(self):
        data=configuration_fixture();rr,obs,assets,by=data
        for mode in ('sha','time','dhash'):
            a,b,c,d=copy.deepcopy(data)
            if mode=='sha':a[0]['files']['image']['sha256']=a[1]['files']['image']['sha256']
            if mode=='time':a[0]['timestamp']=a[1]['timestamp']
            if mode=='dhash':c[f.c.frame_id(a[0])]['metrics']['dhash']=c[f.c.frame_id(a[1])]['metrics']['dhash']
            result,_=f.propose_configuration(a,b,c,d)
            self.assertNotEqual(result['status'],'proposal_only')

    def test_near_camera_view_is_a_diagnostic_not_an_identity_or_quality_approval(self):
        rr,_,assets,by=configuration_fixture();rr=[r for r in rr if r['frame_number'] in (111,122)]
        result=f.duplicate_report(rr,assets,by)[0]
        self.assertFalse(result['same_RGB_sha256']);self.assertTrue(result['near_view_is_not_automatic_reject'])
        self.assertEqual(result['human_duplicate_decision'],'pending')

    def test_human_review_edit_is_preserved_and_wrong_path_rejected(self):
        r={'sequence_name':f.SEQ,'frame_number':24,'image':'suitcase/s/frame32.jpg','mask':'suitcase/s/frame32.png',
           'size_hw':[100,60],'files':{'image':{'sha256':'fixture'}}}
        rows=f.c.template([r],{f.c.legacy.key(r):{'prior':'untouched'}})
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'user.csv';f.c.write_review(path,rows,[r]);edited=copy.deepcopy(rows);edited[0]['rgb_evidence']='user note'
            f.c.inspection.write_csv(path,f.c.FIELDS,edited);before=path.read_bytes()
            f.c.write_review(path,rows,[r]);self.assertEqual(path.read_bytes(),before)
            edited[0]['image']='wrong.jpg';f.c.inspection.write_csv(path,f.c.FIELDS,edited)
            with self.assertRaises(ValueError):f.c.write_review(path,rows,[r])

    def test_pending_user_identity_still_blocks_final_export(self):
        r={'sequence_name':f.SEQ,'frame_number':24,'image':'suitcase/s/frame32.jpg','mask':'suitcase/s/frame32.png',
           'size_hw':[100,60],'files':{'image':{'sha256':'fixture'}}}
        rows=f.c.template([r],{f.c.legacy.key(r):{'prior':'pending'}})
        with self.assertRaisesRegex(ValueError,'review pending'):
            f.c.final_manifests([r],{f.c.legacy.key(r):rows[0]}, {},[],[],{})

    def test_existing_downloaded_copy_is_verified_and_never_modified(self):
        import zlib
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);frame=metadata_frames()[0];path=f.c.p.safe_path(root,frame['image']['path']);path.parent.mkdir(parents=True)
            Image.new('RGB',(60,100),'red').save(path);data=path.read_bytes()
            check={'size':len(data),'sha256':f.c.p.digest(data),'crc32':zlib.crc32(data),'archive':'fixture'}
            f.c.p.save_json(str(path)+'.verified.json',check)
            found=f.existing_sources([frame],[root]);self.assertEqual(found[1]['sha256'],check['sha256'])
            self.assertEqual(path.read_bytes(),data)
            path.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):f.existing_sources([frame],[root])


if __name__=='__main__':unittest.main()
