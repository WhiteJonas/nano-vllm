import unittest

from nanovllm.pd.waiting import ShortPrefillScheduler, iter_short_batches, arrival_offset
from nanovllm.pd.topology import partition_short_requests


def request(i, length=10, arrival_ms=0):
    return dict(id=i, prompt_token_ids=[1]*length, arrival_offset_ms=arrival_ms)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class PDWaitingTests(unittest.TestCase):
    def scheduler(self, **kwargs):
        self.clock = Clock()
        return ShortPrefillScheduler(clock=self.clock, **kwargs)

    def test_first_arrival_starts_timer_later_arrival_does_not_reset_it(self):
        s = self.scheduler()
        self.assertIsNone(s.wait_start)
        s.enqueue(request(0))
        self.clock.now = 0.004
        s.enqueue(request(1))
        self.assertEqual(s.wait_start, 0)
        self.assertEqual(s.get_new_batch_prefill(100), [])
        self.clock.now = 0.005
        self.assertEqual(len(s.get_new_batch_prefill(100)), 2)
        self.assertEqual(s.last_dispatch['trigger'], 'timeout')
        self.assertIsNone(s.wait_start)

    def test_eight_requests_trigger_before_five_ms(self):
        s = self.scheduler()
        for i in range(8):
            s.enqueue(request(i))
        self.clock.now = 0.001
        self.assertEqual(len(s.get_new_batch_prefill(100)), 8)
        self.assertEqual(s.last_dispatch['trigger'], 'depth')
        self.assertEqual(s.last_dispatch['window_elapsed_ms'], 1)

    def test_success_resets_window_for_remainder(self):
        s = self.scheduler(max_requests=3)
        for i in range(8):
            s.enqueue(request(i))
        self.clock.now = 0.002
        self.assertEqual(len(s.get_new_batch_prefill(100)), 3)
        self.assertEqual(s.wait_start, 0.002)
        self.clock.now = 0.006
        self.assertEqual(s.get_new_batch_prefill(100), [])
        self.clock.now = 0.008
        self.assertEqual(len(s.get_new_batch_prefill(100)), 3)
        self.assertEqual(s.wait_start, 0.008)

    def test_request_token_and_final_kv_budgets(self):
        for kwargs, pages, expected in [
            ({'max_requests': 2}, 100, 2),
            ({'max_tokens': 250}, 100, 2),
            ({}, 14, 2),
        ]:
            with self.subTest(kwargs=kwargs):
                s = self.scheduler(block_size=16, output_tokens=9, **kwargs)
                for i in range(8):
                    s.enqueue(request(i, length=100))
                self.assertEqual(len(s.get_new_batch_prefill(pages)), expected)
                self.assertEqual(s.last_dispatch['reserved_decode_pages'], 14)
                self.assertEqual(s.last_dispatch['prompt_tokens'], 200)

    def test_failed_admission_preserves_queue_and_timer(self):
        s = self.scheduler(block_size=16, output_tokens=9)
        for i in range(8):
            s.enqueue(request(i, length=100))
        self.clock.now = 0.003
        self.assertEqual(s.get_new_batch_prefill(6), [])
        self.assertEqual(s.wait_start, 0)
        self.assertEqual(len(s.waiting_queue), 8)
        self.assertIsNone(s.last_dispatch)
        self.assertEqual(len(s.get_new_batch_prefill(7)), 1)

    def test_arrival_replay_accumulates_and_flushes_partial_tail(self):
        s = self.scheduler()
        cases = [request(i, arrival_ms=i*0.5) for i in range(8)] + [request(8, arrival_ms=20)]
        batches = iter_short_batches(cases, s, lambda: 100, epoch=0, instance=0, sleep=self.clock.sleep)
        _, first = next(batches)
        self.assertEqual([c['id'] for c in first], list(range(8)))
        self.assertEqual(s.last_dispatch['trigger'], 'depth')
        self.assertLess(self.clock.now, 0.005)
        _, tail = next(batches)
        self.assertEqual([c['id'] for c in tail], [8])
        self.assertGreaterEqual(self.clock.now, 0.025)
        self.assertEqual(s.last_dispatch['trigger'], 'timeout')
        self.assertEqual(list(batches), [])

    def test_short_requests_are_distributed_before_batching(self):
        cases = [request(i, length=255 if i % 2 == 0 else 256) for i in range(32)]
        self.assertEqual([c['id'] for c in partition_short_requests(cases, 0)], list(range(0, 32, 4)))
        self.assertEqual([c['id'] for c in partition_short_requests(cases, 1)], list(range(2, 32, 4)))

    def test_long_request_and_invalid_arrival_are_rejected(self):
        s = self.scheduler()
        with self.assertRaises(ValueError):
            s.enqueue(request(0, length=256))
        for bad in [-1, float('nan'), float('inf'), '5']:
            with self.assertRaises(ValueError):
                arrival_offset(dict(arrival_offset_ms=bad))

    def test_slo_uses_original_arrival_not_reset_batch_window(self):
        s = self.scheduler(slo_ms=400, max_requests=1)
        self.clock.now = 0.399
        s.enqueue(request(0), waiting_since=0)
        s.enqueue(request(1), waiting_since=0)
        self.assertEqual(s.get_new_batch_prefill(100), [])
        self.clock.now = 0.400
        self.assertEqual([c['id'] for c in s.get_new_batch_prefill(100)], [0])
        self.assertEqual(s.last_dispatch['trigger'], 'slo')
        self.assertEqual(s.last_dispatch['oldest_wait_ms'], 400)
        self.assertEqual(s.wait_start, 0.400)
        # Resetting the batch window must not give the remainder a new SLO.
        self.assertEqual([c['id'] for c in s.get_new_batch_prefill(100)], [1])
        self.assertEqual(s.last_dispatch['trigger'], 'slo')
        self.assertEqual(s.last_dispatch['window_elapsed_ms'], 0)
        self.assertFalse(s.waiting_since)
        self.assertIsNone(s.slo_deadline())

    def test_slo_failed_admission_keeps_original_deadline(self):
        s = self.scheduler(slo_ms=400)
        s.enqueue(request(0))
        self.clock.now = 0.400
        self.assertEqual(s.get_new_batch_prefill(0), [])
        self.assertEqual(s.slo_deadline(), 0.400)
        self.clock.now = 0.401
        self.assertEqual(len(s.get_new_batch_prefill(100)), 1)
        self.assertEqual(s.last_dispatch['trigger'], 'slo')

    def test_late_arrival_observation_dispatches_without_another_window(self):
        s = self.scheduler(slo_ms=400)
        self.clock.now = 0.5  # Executor was busy while the request arrived.
        batches = iter_short_batches([request(0)], s, lambda: 100,
                                     epoch=0, instance=0, sleep=self.clock.sleep,
                                     slo_origin='arrival')
        self.assertEqual(len(next(batches)[1]), 1)
        self.assertEqual(s.last_dispatch['trigger'], 'slo')
        self.assertEqual(s.last_dispatch['oldest_wait_ms'], 500)
        self.assertEqual(s.last_dispatch['window_elapsed_ms'], 0)
        self.assertEqual(list(batches), [])

    def test_window_and_depth_still_dispatch_before_slo(self):
        s = self.scheduler(slo_ms=400)
        s.enqueue(request(0))
        self.clock.now = 0.005
        self.assertEqual(len(s.get_new_batch_prefill(100)), 1)
        self.assertEqual(s.last_dispatch['trigger'], 'timeout')
        for i in range(8):
            s.enqueue(request(i))
        self.assertEqual(len(s.get_new_batch_prefill(100)), 8)
        self.assertEqual(s.last_dispatch['trigger'], 'depth')

    def test_slo_deadline_wakes_before_window_and_rejects_invalid_values(self):
        s = self.scheduler(slo_ms=400)
        self.clock.now = 0.3995
        batches = iter_short_batches([request(0)], s, lambda: 100,
                                     epoch=0, instance=0, sleep=self.clock.sleep,
                                     slo_origin='arrival')
        next(batches)
        self.assertAlmostEqual(self.clock.now, 0.4)
        self.assertEqual(s.last_dispatch['trigger'], 'slo')
        for value in (-1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                self.scheduler(slo_ms=value)
        with self.assertRaises(ValueError):
            s.enqueue(request(1), waiting_since=self.clock.now + 1)


if __name__ == '__main__':
    unittest.main()
