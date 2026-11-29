import unittest
import torch
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.pd.cache import export_pages, import_pages, reserve
from test_paged_compression import tiny_engine


class PDCacheTests(unittest.TestCase):
    def test_gather_ignores_reserved_future_pages(self):
        from nanovllm.compression.static_batch import gather_static_batch_kv
        from nanovllm.layers.attention import gather_kv_for_decode
        from nanovllm.utils.context import reset_context
        key = torch.arange(12 * 4 * 2, dtype=torch.float32).reshape(12, 4, 2, 1)
        value = key + 100
        tables, lengths = [[2, 7, 9, 10], [5, 3, 8, 11, 6]], [5, 9]
        reset_context()
        try:
            actual = gather_static_batch_kv(key, value, tables, lengths)
            expected = gather_kv_for_decode(key, value, tables, lengths)
            for i, length in enumerate(lengths):
                torch.testing.assert_close(actual[0][i, :length], expected[0][i, :length])
                torch.testing.assert_close(actual[1][i, :length], expected[1][i, :length])
            torch.testing.assert_close(actual[2], expected[2])
        finally:
            reset_context()

    def test_relocated_pages_preserve_decode_logits(self):
        old = Sequence.block_size
        Sequence.block_size = 4
        try:
            p, d = tiny_engine(), tiny_engine()
            filler = Sequence([1])
            reserve(d.block_manager, filler, 3)
            seqp = Sequence([1, 4, 7, 3, 2, 5, 6], SamplingParams(0, 9, True))
            seqd = Sequence(seqp.token_ids, seqp.sampling_params)
            reserve(p.block_manager, seqp, 4)
            reserve(d.block_manager, seqd, 4)
            self.assertNotEqual(seqp.block_table, seqd.block_table)
            logits, _ = p.model_runner.run_model([seqp], True)
            packet = export_pages(p.model_runner.kv_cache, [seqp])
            self.assertTrue(torch.equal(packet[:, :, -1, 3:], torch.zeros_like(packet[:, :, -1, 3:])))
            import_pages(d.model_runner.kv_cache, [seqd], packet)
            first = logits[0].argmax().item()
            seqp.append_token(first)
            seqd.append_token(first)
            for _ in range(8):
                lp, _ = p.model_runner.run_model([seqp], False)
                ld, _ = d.model_runner.run_model([seqd], False)
                torch.testing.assert_close(lp, ld, rtol=0, atol=0)
                seqp.append_token(lp[0].argmax().item())
                seqd.append_token(ld[0].argmax().item())
            p.block_manager.deallocate(seqp)
            d.block_manager.deallocate(seqd)
            d.block_manager.deallocate(filler)
            self.assertFalse(p.block_manager.used_block_ids)
            self.assertFalse(d.block_manager.used_block_ids)
        finally:
            Sequence.block_size = old

    def test_bad_payload_rejected_without_mutation(self):
        engine = tiny_engine()
        seq = Sequence([1, 2, 3])
        reserve(engine.block_manager, seq, 1)
        pool = engine.model_runner.kv_cache
        before = pool.clone()
        bad = torch.empty(1)
        with self.assertRaises(ValueError):
            import_pages(pool, [seq], bad)
        torch.testing.assert_close(pool, before)
        engine.block_manager.deallocate(seq)

    def test_reservation_failure_does_not_leak_pages(self):
        engine = tiny_engine()
        seq = Sequence([1])
        with self.assertRaises(RuntimeError):
            reserve(engine.block_manager, seq, 17)
        self.assertEqual(seq.block_table, [])
        self.assertFalse(engine.block_manager.used_block_ids)


if __name__ == '__main__':
    unittest.main()
