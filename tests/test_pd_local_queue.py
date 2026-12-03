import unittest
from nanovllm.pd.shared_decode import DecodeBroker

class LocalQueueTests(unittest.TestCase):
    def setUp(self):
        self.now=0.0
        self.b=DecodeBroker(256,8)
        self.b.clock=lambda:self.now
        self.b.configure_placement('predicted-shortest-queue')
        self.b.configure_local_scheduling('sjf-aging',1.0)
        for d,n in zip(range(4,8),(100,0,0,0)):self.b.take(d,n,8)
        self.index=0
    def add(self,name,length,pages=10):
        t=self.b.submit(0,dict(index=self.index,case_ids=[name],predicted_kv_pages=[pages],length_calibration=[{'upper':length}]),pages)
        self.index+=1
        self.b.take(5,0,8) # only D0 has capacity; isolate local ordering from routing
        return t
    def finish(self,t):
        self.b.imported(t,4);self.b.wait_imported(t,.1)
    def test_sjf_uses_output_length_not_input_or_page_count(self):
        self.add('long',900);short=self.add('short',30)
        self.assertEqual(self.b.take(4,100,8)['ticket'],short)
        self.assertFalse(self.b.snapshot()['assignments'][-1]['local_dispatch']['priority'])
    def test_aged_long_precedes_new_short_at_exact_threshold(self):
        old=self.add('old',900);self.now=1.0;self.add('short',1)
        self.assertEqual(self.b.take(4,100,8)['ticket'],old)
        self.assertTrue(self.b.snapshot()['assignments'][-1]['local_dispatch']['priority'])
    def test_priority_fifo_not_length(self):
        first=self.add('first',900);self.now=.1;second=self.add('second',1)
        self.now=1.2
        self.assertEqual(self.b.take(4,100,8)['ticket'],first)
        self.finish(first)
        self.assertEqual(self.b.take(4,100,8)['ticket'],second)
    def test_tie_fifo_and_snapshot_per_decoder(self):
        first=self.add('first',10);self.add('second',10)
        q=self.b.local_queue_snapshot()
        self.assertEqual(len(q[4]),2);self.assertEqual(q[5],[])
        self.assertEqual(self.b.resource_snapshot()['decoders'][4]['local_waiting_requests'],2)
        self.assertEqual(self.b.take(4,100,8)['ticket'],first)
    def test_priority_blocked_head_does_not_allow_normal_bypass(self):
        self.add('old',900,90);self.now=1.1;self.add('short',10,10)
        self.assertIsNone(self.b.take(4,20,8))
    def test_out_of_order_handoff_can_be_sent(self):
        first=self.add('first',900);second=self.add('second',1)
        self.b.take(4,100,8)
        self.assertEqual(self.b.wait_any_assignment([first,second],.1),(second,4))
    def test_no_preemption_of_imported_request(self):
        first=self.add('first',900);self.b.take(4,100,8);self.finish(first)
        self.add('next',1);self.now=2
        self.assertEqual(len(self.b.local_queue_snapshot()[4]),1)
        self.assertEqual(self.b.resource_snapshot()['decoders'][4]['active_requests'],1)
