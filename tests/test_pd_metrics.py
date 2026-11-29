import unittest
from nanovllm.pd.metrics import request_metrics


class MetricsTests(unittest.TestCase):
    def batch(self):
        return dict(case_ids=['a','b'],arrival_times=[10.,11.],start=12.,
                    consumer_first_ready=13.,completion_times=[13.,15.],
                    prompt_lengths=[100,300],token_ids=[[1],[1,2,3]])

    def test_queue_handoff_and_individual_completion_are_included(self):
        rows,m=request_metrics([dict(batches=[self.batch()])],10.)
        self.assertEqual([r['ttft_ms'] for r in rows],[3000,2000])
        self.assertEqual([r['latency_ms'] for r in rows],[3000,4000])
        self.assertEqual(m['overall']['latency_ms']['p90'],3900)
        self.assertEqual(m['completed_rps'],.4)
        self.assertEqual(m['short']['requests'],1)
        self.assertEqual(m['long']['requests'],1)

    def test_bad_time_order_and_duplicates_rejected(self):
        b=self.batch();b['completion_times'][0]=12.
        with self.assertRaises(ValueError):request_metrics([dict(batches=[b])],10.)
        with self.assertRaises(ValueError):request_metrics([dict(batches=[self.batch(),self.batch()])],10.)
