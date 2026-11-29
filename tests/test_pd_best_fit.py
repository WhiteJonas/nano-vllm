import unittest
from nanovllm.pd.shared_decode import DecodeBroker

class BestFitTests(unittest.TestCase):
    def broker(self):
        b=DecodeBroker(1024,8);b.configure_placement('predicted-best-fit')
        for d,n in zip(range(4,8),(500,180,300,90)):b.take(d,n,8)
        return b
    def test_selects_smallest_feasible_not_largest(self):
        b=self.broker();t=b.submit(0,dict(index=0,case_ids=['a'],predicted_kv_pages=[128]),160)
        self.assertIsNone(b.take(4,500,8))
        item=b.take(5,180,8);self.assertEqual(item['ticket'],t)
        self.assertEqual(b.wait_assignment(t,.1),5)
        self.assertEqual(b.credits[5][0],20)
        e=b.snapshot()['assignments'][-1]
        self.assertEqual(e['candidate_effective_pages'],{4:500,5:180,6:300})
    def test_exact_fit_and_inflight_excluded(self):
        b=self.broker();t=b.submit(0,dict(index=0,case_ids=['a'],predicted_kv_pages=[90]),90)
        self.assertEqual(b.take(7,90,8)['ticket'],t)
        u=b.submit(1,dict(index=0,case_ids=['b'],predicted_kv_pages=[80]),80)
        self.assertEqual(b.take(5,180,8)['ticket'],u)
    def test_waits_when_best_fit_cannot_safely_reserve_cap(self):
        b=self.broker();b.submit(0,dict(index=0,case_ids=['a'],predicted_kv_pages=[128]),256)
        self.assertIsNone(b.take(5,180,8))
        self.assertIsNone(b.take(6,300,8)) # do not silently pick a larger D
        self.assertFalse(b.snapshot()['assignments'])
        self.assertIsNotNone(b.take(5,280,8))
    def test_no_feasible_decoder_waits(self):
        b=self.broker();b.submit(0,dict(index=0,case_ids=['a'],predicted_kv_pages=[600]),600)
        self.assertIsNone(b.take(4,500,8))
    def test_request_granularity_enforced(self):
        b=self.broker()
        with self.assertRaises(ValueError):b.submit(0,dict(index=0,case_ids=['a','b'],predicted_kv_pages=[10,10]),20)
