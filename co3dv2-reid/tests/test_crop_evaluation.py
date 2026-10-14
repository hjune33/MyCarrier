"""RGB-first protocol tests; synthetic human decisions never approve actual data."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
import crop_evaluation as c


def record(seq='s', n=0):
    return dict(sequence_name=seq, frame_number=n, image=f'suitcase/{seq}/images/f{n+10}.png',
        mask=f'suitcase/{seq}/masks/f{n+10}.png', timestamp=float(n), frame_type='train_known', size_hw=[48,32],
        files={'image':{'sha256':hashlib.sha256(f'{seq}:{n}'.encode()).hexdigest()},'mask':{'sha256':'mask'}})


def ready_fixture():
    records=[record(f's{i}',n) for i in range(10) for n in range(11)]
    human={c.legacy.key(r):{'decision':'pending','reason':'preserve'} for r in records}
    rows=c.template(records,human);assets={}
    for row in rows:
        row.update(x0='3',y0='2',x1='29',y1='46',physical_group='p'+row['sequence_name'][1:],
                   reviewer='fixture human',reviewed_at='2026-10-15',role='Gallery' if int(row['frame_number'])<3 else 'Query',
                   view_label=['front','side','back'][int(row['frame_number'])%3])
        for field in c.STATUSES:
            row[f'{field}_status']='reviewed' if field=='identity' else ('accept' if field=='rgb' else ('reject' if field=='mask' else 'pass'))
            row[f'{field}_source']='human';row[f'{field}_evidence']='synthetic evidence'
        params=c.bbox(row,(32,48))
        assets[c.frame_id(row)]=dict(roi=params,roi_source='human_RGB_manual',source_time_span=10,crop_directory='rgb-protocol/fixture',
            rgb_metrics={'dhash':hashlib.sha256(c.frame_id(row).encode()).hexdigest()[:16], 'ranking_score':float(row['frame_number'])},
            rgb_crop=c.frame_id(row)+'-RGB.png',rgb_derived={'sha256':'derived'},
            mask_crop=c.frame_id(row)+'-Mask.png',mask_derived={'sha256':'mask'},mask_integrity='passed')
    seqrows=[]
    for i in range(10):
        row={k:'' for k in c.p.REVIEW_FIELDS}
        row.update(sequence_name=f's{i}',status='accept',travel_suitcase='pass',quality='pass',view_diversity='pass',
                   mask_quality='fail',physical_group=f'p{i}',identity_status='reviewed',
                   identity_evidence='fixture verified',reviewer='fixture human',reviewed_at='2026-10-15',reason='fixture')
        seqrows.append(row)
    pairs=[dict(sequence_a=f's{i}',sequence_b=f's{j}',identity_status='reviewed',human_relation='different',
                evidence='fixture compared',reviewer='fixture human',reviewed_at='2026-10-15') for i in range(10) for j in range(i+1,10)]
    config={'seed':42,'split_ratios':[.4,.3,.3],'unknown_fraction':.2}
    return records,{c.legacy.key(r):r for r in rows},assets,seqrows,pairs,config


class CropTests(unittest.TestCase):
    def test_bad_missing_mask_does_not_change_rgb_crop(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r=record();source=root/r['image'];source.parent.mkdir(parents=True)
            Image.fromarray(np.arange(48*32*3,dtype=np.uint8).reshape(48,32,3)).save(source)
            data=source.read_bytes()
            import zlib
            check={'sha256':c.p.digest(data),'size':len(data),'crc32':zlib.crc32(data),'archive':'fixture.zip'}
            c.p.save_json(str(source)+'.verified.json',check);r['files']['image']=check
            roi={'x0':3,'y0':4,'x1':28,'y1':42}
            image,_=c.verified_rgb(root,r);rgb,params=c.rgb_crop(image,roi);before=c.png_bytes(rgb)
            with self.assertRaises(OSError):c.mask_crop(root,r,image,params)
            mask=root/r['mask'];mask.parent.mkdir(parents=True);mask.write_bytes(b'corrupt')
            with self.assertRaises(OSError):c.mask_crop(root,r,image,params)
            image,_=c.verified_rgb(root,r)
            self.assertEqual(before,c.png_bytes(c.rgb_crop(image,roi)[0]))
            self.assertEqual(source.read_bytes(),data)

    def test_shared_roi_and_deterministic_pixels(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r=record();mask=root/r['mask'];mask.parent.mkdir(parents=True)
            a=np.zeros((48,32),dtype=np.uint8);a[4:42,3:28]=255;Image.fromarray(a).save(mask)
            import zlib
            data=mask.read_bytes();r['files']['mask']={'sha256':c.p.digest(data),'size':len(data),'crc32':zlib.crc32(data),'archive':'fixture.zip'}
            c.p.save_json(str(mask)+'.verified.json',r['files']['mask'])
            image=Image.new('RGB',(32,48),(200,30,40));rgb,params=c.rgb_crop(image,{'x0':3,'y0':4,'x1':28,'y1':42})
            masked,_=c.mask_crop(root,r,image,params)
            self.assertEqual(rgb.size,masked.size)
            self.assertFalse(params['mask_bbox_used'])
            self.assertEqual(c.png_bytes(rgb),c.png_bytes(c.rgb_crop(image,{'x0':3,'y0':4,'x1':28,'y1':42})[0]))
            self.assertEqual(masked.getpixel((params['padding_pixels'],params['padding_pixels'])),rgb.getpixel((params['padding_pixels'],params['padding_pixels'])))
            self.assertEqual(masked.getpixel((0,0)),(128,128,128))

    def test_empty_mask_is_independent_semantic_failure(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r=record();path=root/r['mask'];path.parent.mkdir(parents=True)
            Image.new('L',(32,48),0).save(path)
            import zlib
            data=path.read_bytes();r['files']['mask']={'sha256':c.p.digest(data),'size':len(data),'crc32':zlib.crc32(data),'archive':'x'}
            c.p.save_json(str(path)+'.verified.json',r['files']['mask'])
            image=Image.new('RGB',(32,48),'red');rgb,params=c.rgb_crop(image,dict(x0=3,y0=4,x1=28,y1=42))
            with self.assertRaisesRegex(ValueError,'empty mask'):c.mask_crop(root,r,image,params)
            self.assertEqual(rgb.getpixel((0,0)),(255,0,0))

    def test_invalid_roi_no_implicit_full_source(self):
        for roi in ({},dict(x0=-1,y0=0,x1=10,y1=10),dict(x0=2,y0=2,x1=1,y1=3),dict(x0=0,y0=0,x1=33,y1=48),dict(x0='3.5',y0=0,x1=5,y1=5)):
            with self.assertRaises(ValueError):c.bbox(roi,(32,48))
        self.assertEqual(c.bbox(dict(x0=3,y0=4,x1=28,y1=42),(32,48))['padding_pixels'],2)

    def test_additive_migration_never_promotes_combined_legacy_decision(self):
        records=[record()];human={c.legacy.key(records[0]):{'decision':'reject','reason':'mask only','reviewer':'human'}}
        before=copy.deepcopy(human);rows=c.template(records,human)
        self.assertEqual(human,before);self.assertEqual(json.loads(rows[0]['legacy_review_json']),human[('s',0)])
        self.assertTrue(all(rows[0][f'{k}_status']=='pending' for k in c.STATUSES))
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'review.csv';c.write_review(path,rows,records)
            edited=copy.deepcopy(rows);edited[0]['rgb_evidence']='user note remains pending'
            c.inspection.write_csv(path,c.FIELDS,edited);before=path.read_bytes()
            c.write_review(path,rows,records);self.assertEqual(path.read_bytes(),before)

    def test_human_fields_and_source_cannot_be_inferred(self):
        records=[record()];rows=c.template(records,{('s',0):{'decision':'pending'}})
        for change in ({'rgb_status':'accept'},{'identity_status':'reviewed'}, {'rgb_sha256':'wrong'}, {'image':'wrong'}, {'roi_mode':'mask_bbox'}):
            bad=copy.deepcopy(rows);bad[0].update(change)
            with self.assertRaises(ValueError):c.validate_review(bad,records,rows)
        bad=copy.deepcopy(rows);bad[0]['legacy_review_json']='{}'
        with self.assertRaisesRegex(ValueError,'verbatim'):c.validate_review(bad,records,rows)

    def test_whole_source_cannot_be_approved(self):
        rr,rows,*_=ready_fixture();one=copy.deepcopy(list(rows.values())[0]);one.update(x0='0',y0='0',x1='32',y1='48')
        with self.assertRaisesRegex(ValueError,'whole source'):c.validate_review([one],[rr[0]])

    def test_rgb_final_ignores_rejected_masks_but_legacy_remains_strict(self):
        data=ready_fixture();rr,rows,assets,seqs,pairs,cfg=data
        result=c.final_manifests(*data)
        self.assertEqual(len(result['splits']),10);self.assertEqual(len(result['RGB_A_full']),104)
        self.assertEqual(result['comparison_B']['mask_subset'],[])
        self.assertTrue(all(c.rgb_sequence_ready(r) for r in seqs));self.assertTrue(all(not c.p.review_ready(r) for r in seqs))
        self.assertEqual(result['contract']['threshold']['fit_split'],'validation')
        for split in ('validation','test'):
            selected=[r for r in result['RGB_A_full'] if r['split']==split]
            self.assertTrue(any(r['unknown'] for r in selected));self.assertTrue(any(not r['unknown'] for r in selected))
            self.assertTrue(all(r['role']=='Query' for r in selected if r['unknown']))

    def test_pending_identity_and_cross_sequence_relation_block_final(self):
        data=list(ready_fixture());before=copy.deepcopy(data)
        for row in data[1].values():row['identity_status']='pending'
        with self.assertRaisesRegex(ValueError,'pending'):c.final_manifests(*data)
        data=copy.deepcopy(before);data[4][0]['identity_status']='pending'
        with self.assertRaisesRegex(ValueError,'relations pending'):c.final_manifests(*data)
        data=copy.deepcopy(before);data[4][0]['human_relation']='same'
        with self.assertRaisesRegex(ValueError,'contradicts'):c.final_manifests(*data)

    def test_uncertain_links_through_withheld_group_block_split(self):
        data=list(ready_fixture())
        data[3][0]['duplicate_group']='suspicion';data[3][1]['duplicate_group']='suspicion'
        with self.assertRaisesRegex(ValueError,'unresolved duplicate'):c.final_manifests(*data)

    def test_duplicate_and_split_leakage_and_time_checks(self):
        result=c.final_manifests(*ready_fixture());rows=result['RGB_A_full'];splits=result['splits']
        for field,value in (('split','wrong'),('rgb_sha256',rows[1]['rgb_sha256']),('rgb_dhash',rows[1]['rgb_dhash']),('timestamp',rows[1]['timestamp']),('identity_status','pending')):
            bad=copy.deepcopy(rows);bad[0][field]=value
            with self.assertRaises(ValueError):c.validate_manifest(bad,splits)
        bad=copy.deepcopy(rows);bad.pop()
        with self.assertRaisesRegex(ValueError,'incomplete'):c.validate_manifest(bad,splits)

    def test_matching_subset_has_identical_ids_roles_roi_split_preprocessing(self):
        data=list(ready_fixture())
        for row in list(data[1].values())[:11]:row['mask_status']='accept'
        result=c.final_manifests(*data);pair=result['comparison_B']
        self.assertTrue(pair['rgb_subset']);self.assertEqual(len(pair['rgb_subset']),len(pair['mask_subset']))
        c.validate_comparison(pair['rgb_subset'],pair['mask_subset'])
        self.assertFalse(pair['performance_evaluation_ready'])
        for field,value in (('roi',{}),('role','Changed'),('split','Changed'),('physical_group','other'),('preprocessing',{}),('model',{})):
            changed=copy.deepcopy(pair['mask_subset']);changed[0][field]=value
            with self.assertRaisesRegex(ValueError,'mismatch'):c.validate_comparison(pair['rgb_subset'],changed)
        with self.assertRaises(ValueError):c.validate_comparison(pair['rgb_subset'],pair['mask_subset'][:-1])
        with self.assertRaises(ValueError):c.matched_comparison(result['RGB_A_full'],['nonexistent'])
        with self.assertRaises(ValueError):c.matched_comparison(result['RGB_A_full'],[pair['rgb_subset'][0]['image_id']]*2)

    def test_actual_proposals_cannot_promote_human_readiness(self):
        rr,rows,assets,*_=ready_fixture()
        rr=rr[:11];rows={k:r for k,r in rows.items() if k[0]=='s0'}
        evidence={c.legacy.key(r):dict(rgb_proposal='candidate',mask_proposal='reject',gallery_eligible='True',
            near_duplicate='',observed_view=['front','side','back'][r['frame_number']%3],quality_evidence='AI RGB',mask_evidence='AI mask',native_review_source='AI') for r in rr}
        props,summary=c.candidate_plan(rr,rows,evidence,assets)
        self.assertTrue(any(r['role_proposal']=='Gallery' for r in props))
        self.assertEqual(sum(r['paired_subset_proposal'] for r in props),0)
        self.assertTrue(all(not r['final_ready'] for r in props));self.assertEqual(summary['s0']['human_approved'],0)
        evidence[('s0',0)]['gallery_eligible']='False'
        props,_=c.candidate_plan(rr,rows,evidence,assets)
        self.assertNotEqual(props[0]['role_proposal'],'Gallery')


if __name__=='__main__':unittest.main()
