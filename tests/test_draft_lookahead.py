"""Contract checks for the independent lookahead adapter (no weights/GPU)."""

import unittest
from types import SimpleNamespace

from nanovllm.compression import DraftLookaheadGenerator


class FakeEngine:
    def __init__(self):
        self.config = SimpleNamespace(
            enable_prefix_cache=False, max_num_seqs=1, with_mtp=False,
            hf_config=SimpleNamespace(model_type="qwen3", vocab_size=100),
            max_model_len=128, block_size=16, num_kvcache_blocks=8,
            max_num_batched_tokens=128, eos=99,
        )
        self.busy = False
        self.scheduler = SimpleNamespace(is_finished=lambda: not self.busy)
        self.block_manager = SimpleNamespace(used_block_ids=set(), free_block_ids=list(range(8)))
        self.completion = [4] * 64
        self.calls = []
        self.change_prefix = False
        self.leak = False

    def generate(self, prompts, params):
        self.calls.append((list(prompts[0]), params))
        prompts[0].extend(self.completion)  # Must not mutate caller's list.
        if self.change_prefix:
            prompts[0][0] = 98
        if self.leak:
            self.block_manager.used_block_ids.add(0)
        return [{"token_ids": prompts[0]}]


class LookaheadTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.generator = DraftLookaheadGenerator(self.engine, target_max_model_len=128)

    def test_length_total_budget_and_exact_ids(self):
        prompt = [1, 2, 3]
        result = self.generator.generate(prompt)
        self.assertEqual(prompt, [1, 2, 3])
        self.assertEqual(result.target_input_ids, (1, 2, 3) + (4,) * 64)
        self.assertEqual(result.actual_tokens, 64)
        self.assertEqual(result.stop_reason, "length")
        params = self.engine.calls[0][1]
        self.assertEqual(params.max_tokens, 67)
        self.assertEqual(params.temperature, 0)
        self.assertFalse(params.ignore_eos)

    def test_eos_kept_and_repeat_isolated(self):
        self.engine.completion = [7, 99]
        for _ in range(2):
            result = self.generator.generate([1, 2])
            self.assertEqual(result.draft_token_ids, (7, 99))
            self.assertEqual(result.actual_tokens, 2)
            self.assertEqual(result.stop_reason, "eos")

    def test_zero_does_not_submit_request(self):
        result = self.generator.generate([1], 0)
        self.assertEqual(result.target_input_ids, (1,))
        self.assertEqual(result.stop_reason, "disabled")
        self.assertFalse(self.engine.calls)

    def test_invalid_inputs_rejected_before_scheduling(self):
        for prompt, count in [([], 64), ([100], 1), ([-1], 1), ([True], 1),
                              ([1], -1), ([1], 1.5), ([1], True), ([1] * 65, 64)]:
            with self.subTest(prompt=prompt, count=count), self.assertRaises(ValueError):
                self.generator.generate(prompt, count)
        self.assertFalse(self.engine.calls)

    def test_prefill_target_and_page_limits(self):
        for field, value in [("max_num_batched_tokens", 1), ("num_kvcache_blocks", 1)]:
            with self.subTest(field=field):
                engine = FakeEngine()
                setattr(engine.config, field, value)
                with self.assertRaises(ValueError):
                    DraftLookaheadGenerator(engine, target_max_model_len=128).generate([1, 2])
        with self.assertRaises(ValueError):
            DraftLookaheadGenerator(self.engine, target_max_model_len=65).generate([1, 2])

    def test_busy_engine_and_outstanding_pages_rejected(self):
        self.engine.busy = True
        with self.assertRaises(RuntimeError):
            self.generator.generate([1])
        self.engine.busy = False
        self.engine.block_manager.used_block_ids.add(0)
        with self.assertRaises(RuntimeError):
            self.generator.generate([1])
        self.assertFalse(self.engine.calls)

    def test_bad_engine_outputs_detected(self):
        for completion in [[], [2], [2] * 65, [99, 2], [100] * 64]:
            with self.subTest(completion=completion), self.assertRaises(RuntimeError):
                self.engine.completion = completion
                self.generator.generate([1])

    def test_changed_prefix_and_page_leak_detected(self):
        for field in ("change_prefix", "leak"):
            with self.subTest(field=field):
                engine = FakeEngine()
                setattr(engine, field, True)
                with self.assertRaises(RuntimeError):
                    DraftLookaheadGenerator(engine, target_max_model_len=128).generate([1])

    def test_integrated_modes_rejected(self):
        for field, value in [("enable_prefix_cache", True), ("max_num_seqs", 2), ("with_mtp", True)]:
            with self.subTest(field=field):
                engine = FakeEngine()
                setattr(engine.config, field, value)
                with self.assertRaises(ValueError):
                    DraftLookaheadGenerator(engine, target_max_model_len=128)


if __name__ == "__main__":
    unittest.main()
