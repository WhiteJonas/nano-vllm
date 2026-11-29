import time
import unittest
from concurrent.futures import Future
from threading import Event
from nanovllm.pd.shared_decode import DecodeBroker
from nanovllm.prediction.async_head import AsyncHead, await_prediction

class FallbackTests(unittest.TestCase):
    def broker(self):
        b=DecodeBroker(1024,8);b.configure_placement('predicted-best-fit')
        for d,n in zip(range(4,8),(100,300,200,50)):b.take(d,n,8)
        return b
    def test_max_capacity_routed_before_safe_admission(self):
        b=self.broker();t=b.submit(0,dict(index=0,case_ids=['a'],predicted_kv_pages=[400]),500)
        self.assertIsNone(b.take(4,100,8))
        self.assertEqual(b.snapshot()['routing_decisions'][-1]['decoder'],5)
        self.assertEqual(b.snapshot()['routing_decisions'][-1]['reason'],'no_feasible_max_capacity')
        self.assertEqual(b.credits[5][0],300)
        self.assertIsNotNone(b.take(5,600,8))
        self.assertEqual(b.wait_assignment(t,.1),5)
    def test_rr_and_no_late_rerouting(self):
        b=self.broker()
        for i,d in enumerate(range(4,8)):
            t=b.submit(i,dict(index=0,case_ids=[str(i)],predicted_kv_pages=[None],prediction_status=['timeout']),20)
            b.take(d,b.credits[d][0],8)
            self.assertEqual(b.wait_assignment(t,.1),d)
            b.imported(t,d);b.wait_imported(t,.1)
        self.assertEqual(len(b.snapshot()['routing_decisions']),4)
    def test_bounded_wait_and_error(self):
        f=Future();start=time.perf_counter()
        self.assertEqual(await_prediction(f,start+.02),(None,'timeout'))
        self.assertLess(time.perf_counter()-start,.3)
        f=Future();f.set_exception(RuntimeError('failed'))
        self.assertEqual(await_prediction(f,time.perf_counter()+1),(None,'error'))
    def test_stuck_worker_does_not_block_caller(self):
        gate=Event();w=AsyncHead(lambda x:(gate.wait(),x)[1],capacity=1)
        f=w.submit(8)
        self.assertEqual(await_prediction(f,time.perf_counter()+.02),(None,'timeout'))
        gate.set()
    def test_fallback_not_used_as_calibration_observation(self):
        b=self.broker();b.configure_calibration();b.prediction_fallback('x')
        b.calibration_complete('x',12)
        self.assertEqual(b.calibration_snapshot()['samples'],0)
