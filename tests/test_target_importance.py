"""Independent small-tensor oracle and scoring-session lifecycle tests."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from nanovllm.compression.importance import ImportanceConfig, score_target_qk
from nanovllm.compression.target_scorer import TargetImportanceScorer
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import get_context


def scalar_reference(q, k, p, cfg):
    """No GQA reshape/pooling operator: loop over heads, queries and pool windows."""
    n, hq, dim = q.shape
    hk = k.shape[1]
    start = p - cfg.window_size - 1
    rows = []
    for head in range(hk):
        observations = []
        for query_head in range(head * (hq // hk), (head + 1) * (hq // hk)):
            for position in range(start, n):
                logits = (k[:position + 1, head].double() @ q[position, query_head].double()) / dim ** 0.5
                observations.append(logits.softmax(-1).float()[:start])
        observations = torch.stack(observations)
        reduced = observations.max(0).values if cfg.reduction_type == "max" else observations.mean(0)
        values = []
        radius = cfg.kernel_size // 2
        for pos in range(start):
            window = reduced[max(0, pos-radius):min(start, pos+radius+1)]
            values.append(window.max() if cfg.pool_type == "max" else window.sum() / cfg.kernel_size)
        rows.append(torch.stack(values))
    return torch.stack(rows)


class ImportanceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.q = torch.randn(23, 6, 8, dtype=torch.float64)
        self.k = torch.randn(23, 2, 8, dtype=torch.float64)
        self.cfg = ImportanceConfig(max_capacity_prompt=10, window_size=3, kernel_size=3)

    def test_matches_independent_causal_gqa_oracle(self):
        for reduction in ("mean", "max"):
            for pool in ("mean", "max"):
                cfg = ImportanceConfig(10, 3, 3, reduction, pool)
                with self.subTest(reduction=reduction, pool=pool):
                    got = score_target_qk(self.q, self.k, prompt_tokens=19, config=cfg)
                    expected = scalar_reference(self.q, self.k, 19, cfg)
                    torch.testing.assert_close(got.scores, expected, atol=1e-7, rtol=1e-6)
                    self.assertEqual(got.query_start, 15)
                    self.assertEqual(got.query_count, 8)
                    wanted = expected.argsort(descending=True, stable=True)[:, :7].sort().values
                    torch.testing.assert_close(got.selected_history_indices, wanted)

    def test_original_positions_tail_and_no_draft_or_last_prompt(self):
        got = score_target_qk(self.q, self.k, prompt_tokens=19, config=self.cfg)
        self.assertEqual(tuple(got.keep_prompt_indices.shape), (2, 10))
        self.assertTrue((got.keep_prompt_indices[:, 1:] > got.keep_prompt_indices[:, :-1]).all())
        torch.testing.assert_close(got.keep_prompt_indices[:, -3:], torch.tensor([[15,16,17]]).expand(2,-1))
        self.assertTrue((got.selected_history_indices < 15).all())
        self.assertTrue((got.keep_prompt_indices < 18).all())

    def test_actual_lookahead_controls_query_count(self):
        for actual in (0, 1, 4):
            got = score_target_qk(self.q[:19+actual], self.k[:19+actual], prompt_tokens=19, config=self.cfg)
            self.assertEqual(got.query_count, 4+actual)
            expected = scalar_reference(self.q[:19+actual], self.k[:19+actual], 19, self.cfg)
            torch.testing.assert_close(got.scores, expected, atol=1e-7, rtol=1e-6)

    def test_softmax_denominator_includes_recent_and_draft_keys(self):
        got = score_target_qk(torch.zeros_like(self.q), torch.zeros_like(self.k), prompt_tokens=19, config=self.cfg)
        # Earliest observed query is position 15: 16 visible keys, not 15 historical keys.
        torch.testing.assert_close(got.scores, torch.full((2, 15), 1/16))

    def test_stable_ties_and_input_unchanged(self):
        q, k = torch.zeros_like(self.q), self.k.clone()
        before_q, before_k = q.clone(), k.clone()
        got = score_target_qk(q, k, prompt_tokens=19, config=self.cfg)
        torch.testing.assert_close(got.selected_history_indices, torch.arange(7).expand(2,-1))
        torch.testing.assert_close(q, before_q, rtol=0, atol=0)
        torch.testing.assert_close(k, before_k, rtol=0, atol=0)

    def test_small_prompt_bypass_and_capacity_boundary(self):
        for p in (1, 10, 11):
            got = score_target_qk(self.q, self.k, prompt_tokens=p, config=self.cfg)
            self.assertTrue(got.bypassed)
            torch.testing.assert_close(got.keep_prompt_indices, torch.arange(p-1).expand(2,-1))
            self.assertEqual(got.scores.numel(), 0)
        self.assertFalse(score_target_qk(self.q, self.k, prompt_tokens=12, config=self.cfg).bypassed)

    def test_invalid_shapes_counts_and_nonfinite(self):
        for q,k,p in [(self.q,self.k,0), (self.q,self.k,24), (self.q[:2],self.k,1),
                       (self.q[:,:5],self.k,19), (self.q.long(),self.k.long(),19),
                       (self.q*float('nan'),self.k,19)]:
            with self.subTest(p=p), self.assertRaises(ValueError):
                score_target_qk(q,k,prompt_tokens=p,config=self.cfg)

    def test_invalid_config(self):
        for values in ({"window_size":0}, {"kernel_size":2}, {"max_capacity_prompt":32},
                       {"kernel_size":True}, {"reduction_type":"sum"}, {"pool_type":"sum"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ImportanceConfig(**values)


class PassthroughAttention(nn.Module):
    def forward(self, q, k, v):
        return q


def fake_engine():
    cfg = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3",vocab_size=100),
                          tensor_parallel_size=1,max_num_seqs=1,enable_prefix_cache=False,with_mtp=False,
                          block_size=4,num_kvcache_blocks=8,max_model_len=32,max_num_batched_tokens=32)
    attention = PassthroughAttention()
    layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    def run_model(seqs, is_prefill):
        n = len(seqs[0])
        q = torch.ones(n,2,4)
        attention(q,q[:,:1],q[:,:1])
        return torch.tensor([[1.,2.,3.]]), torch.tensor([0.])
    runner.run_model = run_model
    return SimpleNamespace(config=cfg,model_runner=runner,block_manager=BlockManager(8,4,False),
                           scheduler=SimpleNamespace(is_finished=lambda:True))


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.previous_block_size = Sequence.block_size
        Sequence.block_size = 4
        self.engine = fake_engine()
        self.scorer = TargetImportanceScorer(self.engine, ImportanceConfig(6,2,3))
        self.attn = self.engine.model_runner.model.model.layers[0].self_attn.attn

    def tearDown(self):
        Sequence.block_size = self.previous_block_size

    def check_released(self):
        self.assertEqual(len(self.engine.block_manager.free_block_ids),8)
        self.assertFalse(self.engine.block_manager.used_block_ids)
        self.assertFalse(self.attn._forward_pre_hooks)
        self.assertIsNone(get_context().slot_mapping)

    def test_hooks_transparent_and_repeated_sessions(self):
        ids = [1]*20
        baseline = self.scorer.prefill_logits(ids)
        for _ in range(2):
            result = self.scorer.score(ids[:16],ids[16:])
            torch.testing.assert_close(result.last_input_logits,baseline,atol=0,rtol=0)
            self.check_released()

    def test_exception_releases_hooks_and_pages(self):
        def fail(*args):
            raise RuntimeError("injected forward failure")
        self.engine.model_runner.run_model = fail
        with self.assertRaisesRegex(RuntimeError,"injected"):
            self.scorer.score([1]*16,[2]*4)
        self.check_released()

    def test_busy_and_overcapacity_rejected_without_allocation(self):
        with self.assertRaises(ValueError):
            self.scorer.score([1]*30,[2]*4)
        self.engine.scheduler.is_finished = lambda:False
        with self.assertRaises(RuntimeError):
            self.scorer.score([1]*16,[2]*4)
        self.check_released()


if __name__ == "__main__":
    unittest.main()
