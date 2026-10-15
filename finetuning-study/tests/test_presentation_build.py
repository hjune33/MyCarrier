"""Independent numerical edge cases for presentation evidence calculations."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('presentation_build',Path(__file__).resolve().parents[1]/'presentation_build.py')
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

class PresentationMetricsTests(unittest.TestCase):
    def test_auc_perfect_and_reversed(self):
        self.assertEqual(p.auc([.8,.9],[.1,.2]),1)
        self.assertEqual(p.auc([.1,.2],[.8,.9]),0)

    def test_ties_have_half_credit(self):
        self.assertEqual(p.auc([.5],[.5]),.5)
        self.assertEqual(p.auc([.1,.9],[.1,.5]),.625)

    def test_roc_grouped_ties_integral(self):
        fpr,tpr=p.roc([.9,.5],[.5,.1])
        np.testing.assert_allclose(fpr,[0,0,.5,1])
        np.testing.assert_allclose(tpr,[0,.5,1,1])
        self.assertEqual(float(np.trapezoid(tpr,fpr)),.875)

    def test_invalid_classes_scores(self):
        for pos,neg in [([], [.1]),([.1],[]),([float('nan')],[.1])]:
            with self.assertRaises(ValueError):p.roc(pos,neg)

    def test_threshold_inclusive_and_no_positive(self):
        self.assertEqual(p.binary([True,False,True,False],[.79,.79,.1,.1]),{'TP':1,'FP':1,'FN':1,'TN':1,'F1':.5})
        self.assertEqual(p.binary([False],[.1])['F1'],0)

    def test_label_fix_changes_ground_truth_only(self):
        scores=[.9,.7,.8]
        old=p.binary([True,False,False],scores)
        new=p.binary([True,True,False],scores)
        self.assertEqual((old['TP'],old['FP'],old['FN'],old['TN']),(1,1,0,1))
        self.assertEqual((new['TP'],new['FP'],new['FN'],new['TN']),(1,1,1,0))
        self.assertEqual(scores,[.9,.7,.8])
        self.assertEqual(p.canonical('test4'),p.canonical('test5'))
        self.assertNotEqual(p.canonical('test3'),p.canonical('test5'))

if __name__=='__main__':unittest.main()
