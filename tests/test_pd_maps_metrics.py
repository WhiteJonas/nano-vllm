import unittest
from nanovllm.pd.maps_metrics import collect_maps_metrics
from nanovllm.pd.shared_decode import DecodeBroker

class MetricsTests(unittest.TestCase):
    def test_known_timestamps_and_queue_integral(self):
        reports=[dict(batches=[dict(case_ids=['a','b'],arrival_times=[0,1],token_ids=[[1,2,3],[4,5]],token_times=[[1,2,4],[2,5]],consumer_first_ready=2)])]
        route=dict(routing_decisions=[dict(ticket='a',decoder=4,queued_at=1),dict(ticket='b',decoder=5,queued_at=2)],assignments=[dict(ticket='a',decoder=4,admitted_at=3,requests=1),dict(ticket='b',decoder=5,admitted_at=4,requests=1)])
        rows,s=collect_maps_metrics(reports,route,0)
        self.assertEqual(s['mean_e2e_ms'],4000)
        self.assertEqual(s['ttft_ms']['mean'],1000)
        self.assertEqual(s['tpot_ms']['mean'],2250)
        self.assertEqual(s['max_itl_ms'],3000)
        self.assertEqual(s['decoder_mean_waiting_queue']['D0'],.4)
    def test_baseline_rr_has_real_queue(self):
        b=DecodeBroker(100,8);b.configure_placement('round-robin')
        for d in range(4,8):b.take(d,100,8)
        for p in range(4):b.submit(p,dict(index=0,case_ids=[str(p)]),10)
        b.take(4,100,8)
        self.assertEqual([x['decoder'] for x in b.snapshot()['routing_decisions']],[4,5,6,7])
        self.assertEqual(len(b.local_queue_snapshot()[5]),1)

    def test_fifo_blocked_head_is_not_bypassed(self):
        b=DecodeBroker(100,8);b.configure_placement('round-robin')
        for d in range(4,8):b.take(d,100,8)
        for i in range(5):b.submit(0,dict(index=i,case_ids=[str(i)]),90 if i==0 else 10)
        self.assertIsNone(b.take(4,20,8))
        self.assertEqual([e['decoder'] for e in b.snapshot()['routing_decisions']],[4,5,6,7,4])
