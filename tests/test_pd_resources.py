import unittest
from nanovllm.pd.shared_decode import DecodeBroker


class ResourceTests(unittest.TestCase):
    def test_reservation_import_and_release_do_not_double_count(self):
        b=DecodeBroker(1024,8)
        self.assertFalse(b.resource_snapshot()['decoders'][4]['initialized'])
        b.take(4,1024,8)
        t=b.submit(0,dict(index=0,case_ids=['x']),100)
        self.assertEqual(b.resource_snapshot()['global_pending_requests'],1)
        b.take(4,1024,8)
        s=b.resource_snapshot()['decoders'][4]
        self.assertEqual((s['physical_free_blocks'],s['reserved_unimported_blocks'],s['effective_free_blocks']),(1024,100,924))
        self.assertEqual((s['active_requests'],s['incoming_requests'],s['available_request_slots']),(0,1,7))
        b.imported(t,4)
        s=b.resource_snapshot()['decoders'][4]
        self.assertEqual((s['physical_free_blocks'],s['reserved_unimported_blocks'],s['effective_free_blocks']),(924,0,924))
        self.assertEqual(s['active_requests'],1)
        b.wait_imported(t,.1)
        b.take(4,1024,8)
        s=b.resource_snapshot()['decoders'][4]
        self.assertEqual(s['allocated_blocks'],0)
        self.assertEqual(s['active_requests'],0)

    def test_physical_allocation_includes_future_growth(self):
        b=DecodeBroker(1024,8)
        b.take(5,700,6)
        s=b.resource_snapshot()['decoders'][5]
        self.assertEqual(s['allocated_blocks'],324)
        self.assertEqual(s['effective_free_blocks'],700)
        self.assertEqual(s['local_waiting_requests'],0)
        self.assertEqual(s['active_requests'],2)
        self.assertGreaterEqual(s['age_seconds'],0)
        self.assertEqual(b.resource_snapshot()['decoders'][6]['effective_free_blocks'],1024)
