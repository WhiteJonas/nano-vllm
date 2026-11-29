import queue
import unittest
from concurrent.futures import ThreadPoolExecutor

from nanovllm.pd.loops import run_prefill_loop, run_decode_loop


class PDLoopTests(unittest.TestCase):
    def test_independent_consumer_drains_without_input_dataset(self):
        incoming, replies = queue.Queue(), queue.Queue()
        processed = []

        def produce(index, batch):
            incoming.put(dict(kind='batch', index=index, requests=batch))

        def finish(message):
            incoming.put(message)
            self.assertEqual(replies.get(timeout=5), dict(kind='drained', batches=3))
            self.assertEqual(processed, ['a', 'b', 'c'])

        def consume(message):
            processed.extend(r['id'] for r in message['requests'])

        # D starts first, with no input iterable or predetermined batch count.
        with ThreadPoolExecutor(max_workers=2) as workers:
            d = workers.submit(run_decode_loop, lambda: incoming.get(timeout=5), consume, replies.put)
            p = workers.submit(run_prefill_loop, ([{'id': x}] for x in ['a', 'b', 'c']), produce, finish)
            self.assertEqual(p.result(timeout=5), 3)
            self.assertEqual(d.result(timeout=5), 3)

    def test_empty_stream_shuts_down(self):
        messages, replies = [], []
        self.assertEqual(run_prefill_loop(iter(()), self.fail, messages.append), 0)
        self.assertEqual(run_decode_loop(lambda: messages.pop(0), self.fail, replies.append), 0)
        self.assertEqual(replies, [dict(kind='drained', batches=0)])

    def test_rejects_bad_order_duplicate_and_wrong_end_count(self):
        batch = dict(kind='batch', index=0, requests=[{'id': 'a'}])
        for messages in [
            [dict(batch, index=1)],
            [batch, dict(batch, index=1)],
            [batch, dict(kind='end', batches=0)],
            [dict(kind='unknown')],
        ]:
            with self.subTest(messages=messages):
                replies = []
                iterator = iter(messages)
                with self.assertRaises(ValueError):
                    run_decode_loop(lambda: next(iterator), lambda _: None, replies.append)
                self.assertEqual(replies, [])

    def test_failed_decode_never_acknowledges_drain(self):
        messages = iter([dict(kind='batch', index=0, requests=[{'id': 'a'}]),
                         dict(kind='end', batches=1)])
        replies = []

        def fail(_):
            raise RuntimeError('decode failed')

        with self.assertRaisesRegex(RuntimeError, 'decode failed'):
            run_decode_loop(lambda: next(messages), fail, replies.append)
        self.assertFalse(replies)


if __name__ == '__main__':
    unittest.main()
