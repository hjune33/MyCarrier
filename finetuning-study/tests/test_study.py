"""Offline fixtures. No real model/identity validation is claimed by these tests."""
import copy
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).parents[1]))
import study as s


def row(identity,source):return {'physical_id':identity,'sha256':source}


class ProtocolTests(unittest.TestCase):
    def test_calibration_needs_both_labels(self):
        for truth in ([True,True],[False,False]):
            with self.assertRaises(ValueError):s.fit_threshold(truth,[.2,.8])

    def test_threshold_only_calibration_and_deterministic_tie_rule(self):
        chosen,curve,plateau=s.fit_threshold([True,True,False],[.8,.9,.2])
        self.assertEqual(chosen['threshold'],.8);self.assertEqual(chosen['F1'],1)
        self.assertGreater(plateau['equally_optimal_candidate_count'],1)
        # Transfer data cannot update a threshold: only the metric function sees it.
        low=s.binary_metrics([True,False],[.1,.95],chosen['threshold'])
        high=s.binary_metrics([True,False],[.9,.1],chosen['threshold'])
        self.assertEqual(low['F1'],0);self.assertEqual(high['F1'],1)
        self.assertEqual(chosen['threshold'],.8)

    def test_FMR_FNMR_definitions(self):
        m=s.binary_metrics([True,True,False,False],[.9,.1,.8,.2],.5)
        self.assertEqual((m['TP'],m['FP'],m['FN'],m['TN']),(1,1,1,1))
        self.assertEqual(m['FMR'],.5);self.assertEqual(m['FNMR'],.5)

    def test_physical_and_source_embargo(self):
        s.assert_watch_split([row('A','a')],[row('A','b'),row('B','c')],[row('C','d')],[row('C','e'),row('D','f')])
        with self.assertRaisesRegex(ValueError,'physical'):
            s.assert_watch_split([row('A','a')],[row('B','c')],[row('A','d')],[row('D','f')])
        with self.assertRaisesRegex(ValueError,'source'):
            s.assert_watch_split([row('A','a')],[row('B','c')],[row('C','c')],[row('D','f')])
        with self.assertRaisesRegex(ValueError,'Gallery-Query'):
            s.assert_watch_split([row('A','a')],[row('A','a')],[row('C','d')],[row('D','f')])

    def test_legacy_4_5_are_same_not_negative(self):
        self.assertEqual(s.canonical_legacy('test4'),s.canonical_legacy('test5'))
        self.assertNotEqual(s.canonical_legacy('test3'),s.canonical_legacy('test4'))

    def test_real_negative_does_not_accept_shared_identity(self):
        with self.assertRaises(ValueError):s.e.validate_negative(row('A','a'),row('A','b'))


class InputTests(unittest.TestCase):
    def test_center_crop_retains_only_a_rectangle_fraction(self):
        im=Image.new('RGB',(80,160),'blue');im.putpixel((0,0),(255,0,0))
        out=s.center224(im)
        self.assertEqual(out.size,(224,224))
        self.assertAlmostEqual(s.target_retention({},'tight',im),.3828125)
        self.assertEqual(s.d.letterbox(im).size,(224,224))

    def test_C4_mean_is_invariant_to_cycle_permutation(self):
        rng=np.random.default_rng(42);v=s.e.unit(rng.normal(size=(4,768)))
        a=s.e.unit(v.mean(axis=0));b=s.e.unit(np.roll(v,1,axis=0).mean(axis=0))
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-14)

    def test_native_inputs_are_read_only_and_changed_source_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'source.png';Image.new('RGB',(80,160),'blue').save(p);before=p.read_bytes()
            r={'source_path':str(p),'sha256':s.digest(p),'crop_path':str(p),'crop_sha256':s.digest(p),'bbox_xyxy':[5,10,75,150]}
            self.assertEqual(s.original_crop(r,'tight').size,(70,140));self.assertEqual(before,p.read_bytes())
            r['bbox_xyxy']=[-1,0,20,40]
            with self.assertRaises(ValueError):s.original_crop(r,'tight')
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'source changed'):s.original_crop(r,'padded')

    def test_CSV_repeat_is_LF_and_byte_deterministic(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'r.csv';rows=[{'x':'a,b','score':.123,'truth':True}]
            s.table(p,rows);before=p.read_bytes();s.table(p,rows)
            self.assertEqual(before,p.read_bytes());self.assertNotIn(b'\r',before)
            self.assertEqual(s.d.rows_csv(p)[0]['x'],'a,b')


if __name__=='__main__':unittest.main()
