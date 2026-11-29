"""Chunked Qwen3 against full-prefill logits and paged KV, without a GPU."""
import unittest
from unittest.mock import patch

import torch
import nanovllm.layers.attention as attention
from nanovllm.compression.static_batch import gather_static_batch_kv
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.pd.cache import reserve, export_pages
from nanovllm.pd.topology import partition_long_requests
from nanovllm.utils.context import get_context, reset_context
from test_paged_compression import tiny_engine


class ChunkedPrefillTests(unittest.TestCase):
    def setUp(self):
        self.old_size = Sequence.block_size
        Sequence.block_size = 4
        self.gather = patch.object(attention, 'gather_kv_for_decode', gather_static_batch_kv)
        self.gather.start()

    def tearDown(self):
        reset_context()
        self.gather.stop()
        Sequence.block_size = self.old_size

    def prepared(self):
        engine = tiny_engine()
        engine.block_manager.free_block_ids.rotate(5)
        seq = Sequence(list(range(13)), SamplingParams(0, 9, True))
        reserve(engine.block_manager, seq, 6)  # Include unused future decode pages.
        engine.model_runner.kv_cache.fill_(float('nan'))
        return engine, seq

    def test_chunks_match_full_prefill_and_decode(self):
        with torch.inference_mode():
            full, refseq = self.prepared()
            expected, _ = full.model_runner.run_model([refseq], True)
            reset_context()
            expected_kv = export_pages(full.model_runner.kv_cache, [refseq])
            for size in (1, 3, 4, 7, 32):
                with self.subTest(size=size):
                    engine, seq = self.prepared()
                    runner = engine.model_runner
                    positions = []
                    hook = runner.model.register_forward_pre_hook(
                        lambda model, args: positions.append(args[1].tolist()))
                    with patch.object(runner.model, 'compute_logits', wraps=runner.model.compute_logits) as head:
                        for end in range(size, 13 + size, size):
                            end = min(end, 13)
                            logits = runner.run_prefill_chunk(seq, end)
                            self.assertEqual(seq.num_cached_tokens, end)
                            self.assertIsNone(get_context().slot_mapping)
                            if end < 13:
                                self.assertIsNone(logits)
                                self.assertEqual(head.call_count, 0)
                        self.assertEqual(head.call_count, 1)
                    hook.remove()
                    self.assertEqual(sum(positions, []), list(range(13)))
                    self.assertTrue(all(len(p) == size for p in positions[:-1]))
                    self.assertEqual(seq.token_ids, list(range(13)))
                    torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(export_pages(runner.kv_cache, [seq]), expected_kv,
                                               atol=1e-6, rtol=1e-5)
                    # Compare several actual generated tokens across page boundaries.
                    baseline, baseline_seq = self.prepared()
                    ref, _ = baseline.model_runner.run_model([baseline_seq], True)
                    reset_context()
                    for _ in range(8):
                        self.assertEqual(logits.argmax(-1).item(), ref.argmax(-1).item())
                        seq.append_token(logits.argmax(-1).item())
                        baseline_seq.append_token(ref.argmax(-1).item())
                        logits, _ = runner.run_model([seq], False)
                        reset_context()
                        ref, _ = baseline.model_runner.run_model([baseline_seq], False)
                        reset_context()
                        torch.testing.assert_close(logits, ref, atol=1e-6, rtol=1e-5)

    def test_failure_does_not_advance_cursor(self):
        engine, seq = self.prepared()
        with patch.object(engine.model_runner.model, 'forward', side_effect=RuntimeError('failed')):
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                engine.model_runner.run_prefill_chunk(seq, 4)
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertIsNone(get_context().slot_mapping)

    def test_invalid_range_and_missing_pages(self):
        engine, seq = self.prepared()
        for end in (0, 14):
            with self.assertRaises(ValueError):
                engine.model_runner.run_prefill_chunk(seq, end)
        seq.block_table = []
        with self.assertRaisesRegex(ValueError, 'reserved'):
            engine.model_runner.run_prefill_chunk(seq, 4)

    def test_long_routing_is_single_request(self):
        cases = [dict(id=i, prompt_token_ids=[1]*n) for i, n in enumerate((255,256,257,300,1,512))]
        p2 = list(partition_long_requests(cases, 2))
        p3 = list(partition_long_requests(cases, 3))
        self.assertEqual([b[0]['id'] for _, b in p2], [1,3])
        self.assertEqual([b[0]['id'] for _, b in p3], [2,5])
        self.assertTrue(all(len(b)==1 for _, b in p2+p3))


if __name__ == '__main__':
    unittest.main()
