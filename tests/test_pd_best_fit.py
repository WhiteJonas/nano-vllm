"""Regression: capacity filtering followed by shortest *waiting* queue."""
import unittest
from nanovllm.pd.shared_decode import DecodeBroker

class PredictedQueueTests(unittest.TestCase):
    def broker(self, pages=(500,180,300,90)):
        b=DecodeBroker(1024,8)
        b.configure_placement('predicted-shortest-queue')
        for d,n in zip(range(4,8),pages): b.take(d,n,0)
        return b

    def submit(self,b,i,pred=40,cap=40):
        return b.submit(0,dict(index=i,case_ids=[str(i)],predicted_kv_pages=[pred]),cap)

    def test_shorter_queue_wins_over_tighter_fit(self):
        b=self.broker((100,500,600,700))
        a=self.submit(b,0)
        b.take(4,100,0) # D4 now has one queued request and 60 effective pages.
        t=self.submit(b,1)
        b.take(4,100,0)
        event=b.snapshot()['routing_decisions'][-1]
        self.assertEqual(event['decoder'],5)
        self.assertEqual(event['candidate_waiting_requests'],{4:1,5:0,6:0,7:0})
        self.assertEqual(event['reason'],'shortest_feasible_queue')

    def test_capacity_filter_excludes_empty_but_too_small_queue(self):
        b=self.broker((30,45,80,100));self.submit(b,0)
        b.take(4,30,0)
        self.assertEqual(b.snapshot()['routing_decisions'][-1]['decoder'],5)

    def test_new_requests_see_updated_queues(self):
        b=self.broker((500,500,500,500))
        for i in range(4):self.submit(b,i)
        b.take(4,500,0)
        self.assertEqual([e['decoder'] for e in b.routing_events],[4,5,6,7])

    def test_active_requests_not_counted_as_waiting(self):
        b=self.broker();t=self.submit(b,0,128,160)
        self.assertEqual(b.take(4,500,8)['ticket'],t)
        # D4 has an admitted request, but its waiting queue is empty.
        self.submit(b,1,128,160);b.take(5,180,0)
        self.assertEqual(b.routing_events[-1]['decoder'],4)
        self.assertEqual(b.routing_events[-1]['candidate_waiting_requests'][4],0)

    def test_prediction_does_not_bypass_full_cap_admission(self):
        b=self.broker((180,300,500,90));self.submit(b,0,128,256)
        self.assertIsNone(b.take(4,180,8))
        self.assertIsNone(b.take(5,300,8))
        self.assertIsNotNone(b.take(4,280,8))

    def test_no_feasible_routes_to_most_capacity_and_waits(self):
        b=self.broker();self.submit(b,0,600,600)
        self.assertIsNone(b.take(4,500,8))
        self.assertEqual(b.routing_events[-1]['decoder'],4)
        self.assertEqual(b.routing_events[-1]['reason'],'no_feasible_max_capacity')

    def test_legacy_argument_normalizes_to_new_policy(self):
        b=DecodeBroker(1024,8);b.configure_placement('predicted-best-fit')
        self.assertEqual(b.placement,'predicted-shortest-queue')

    def test_request_granularity_enforced(self):
        b=self.broker()
        with self.assertRaises(ValueError):
            b.submit(0,dict(index=0,case_ids=['a','b'],predicted_kv_pages=[10,10]),20)
