import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('gemma_calibration',Path(__file__).resolve().parents[1]/'nanovllm/prediction/gemma_calibration.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class CalibrationTests(unittest.TestCase):
    def test_strict_format_and_explicit_fallback(self):
        for value in ('**1234**','ovce','1.0','','-1'):
            result=m.resolve_point(value,1781)
            self.assertTrue(result['fallback_used']); self.assertEqual(result['point'],1781)
        self.assertEqual(m.resolve_point(' 1234 ',1781)['point'],1234)

    def test_exact_finite_sample_rank(self):
        c=m.fit_correction([0]*447,list(range(447)),.1)
        self.assertEqual(c['rank'],404); self.assertEqual(c['correction'],403)

    def test_one_sided_and_no_mutation(self):
        c=m.fit_correction([100]*9,[1]*9,.1)
        self.assertEqual(c['correction'],0)
        self.assertEqual(m.apply_correction(200,c),200)
        self.assertEqual(c['n'],9)

    def test_reject_small_or_invalid_sets(self):
        for p,a in [([0],[1]),([True]*9,[1]*9),([0]*9,[1]*8)]:
            with self.assertRaises(ValueError): m.fit_correction(p,a)


if __name__=='__main__': unittest.main()
