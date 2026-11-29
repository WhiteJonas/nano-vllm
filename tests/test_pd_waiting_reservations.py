import unittest
from nanovllm.pd.shared_decode import DecodeBroker

class WaitingReservationsTests(unittest.TestCase):
    def make(self,policy='predicted-best-fit'):
        b=DecodeBroker(100,8);b.configure_placement(policy)
        for d in range(4,8):b.take(d,100,0) # block physical admission while routing
        return b
    def submit(self,b,i,pred=60,cap=80):
        return b.submit(0,dict(index=i,case_ids=[str(i)],predicted_kv_pages=[pred],prediction_status=['timeout' if pred is None else 'ready']),cap)
    def test_batch_decisions_see_previous_queued_reservations(self):
        b=self.make()
        for i in range(4):self.submit(b,i)
        b.take(4,100,0)
        self.assertEqual([x['decoder'] for x in b.snapshot()['routing_decisions']],[4,5,6,7])
        for s in b.resource_snapshot()['decoders'].values():
            self.assertEqual((s['physical_free_blocks'],s['reserved_waiting_blocks'],s['effective_free_blocks']),(100,60,40))
        b.take(4,100,0) # repeat polling must preserve charges
        self.assertEqual(len(b.snapshot()['routing_decisions']),4)
        self.assertEqual(b.resource_snapshot()['decoders'][4]['effective_free_blocks'],40)
    def test_waiting_charge_converts_to_physical_once(self):
        b=self.make();t=self.submit(b,0);b.take(4,100,0)
        item=b.take(4,100,8);self.assertEqual(item['ticket'],t)
        s=b.resource_snapshot()['decoders'][4]
        self.assertEqual((s['reserved_waiting_blocks'],s['reserved_unimported_blocks'],s['effective_free_blocks']),(0,80,20))
        b.imported(t,4);b.wait_imported(t,.1)
        s=b.resource_snapshot()['decoders'][4]
        self.assertEqual((s['physical_free_blocks'],s['effective_free_blocks']),(20,20))
        b.take(4,100,8)
        self.assertEqual(b.resource_snapshot()['decoders'][4]['effective_free_blocks'],100)
    def test_existing_waiter_is_not_removed_by_new_physical_report(self):
        b=self.make();self.submit(b,0);b.take(4,100,0)
        b.take(4,90,0)
        self.assertEqual(b.resource_snapshot()['decoders'][4]['effective_free_blocks'],30)
    def test_fallback_overcommit_is_logical_only(self):
        b=self.make()
        for d in range(4,8):b.take(d,20,0)
        self.submit(b,0);b.take(4,20,0)
        s=b.resource_snapshot()['decoders'][4]
        self.assertEqual(s['effective_free_blocks'],0)
        self.assertEqual(s['reservation_deficit_blocks'],40)
        self.assertEqual(s['physical_free_blocks'],20)
        self.assertEqual(b.credits[4][0],20)
    def test_rr_timeout_uses_full_cap_as_conservative_reservation(self):
        b=self.make();self.submit(b,0,None);b.take(4,100,0)
        self.assertEqual(b.resource_snapshot()['decoders'][4]['reserved_waiting_blocks'],80)
