"""Paged repacking and real tiny-Qwen3 decode tests; no external weights/GPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from nanovllm.compression.importance import ImportanceConfig
from nanovllm.compression.paged_cache import compact_paged_kv, StandaloneKVGenerator
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context


def tiny_engine():
    torch.manual_seed(42)
    hf = SimpleNamespace(model_type="qwen3",vocab_size=32,hidden_size=16,head_dim=4,
                         num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=2,
                         intermediate_size=32,max_position_embeddings=128,rope_theta=10000,
                         rms_norm_eps=1e-6,tie_word_embeddings=False)
    cfg = SimpleNamespace(hf_config=hf,tensor_parallel_size=1,max_num_seqs=1,
                          max_model_len=64,max_num_batched_tokens=64,block_size=4,
                          num_kvcache_blocks=16,enable_prefix_cache=False,with_mtp=False,
                          device="cpu",eos=31)
    runner = ModelRunner.__new__(ModelRunner)
    runner.config,runner.device,runner.dtype,runner.world_size = cfg,"cpu",torch.float32,1
    runner.is_qwen35 = False
    runner.model = Qwen3ForCausalLM(hf)
    with torch.no_grad():
        for param in runner.model.parameters():
            param.normal_(0,0.2)
    runner.allocate_kv_cache()
    engine = LLMEngine.__new__(LLMEngine)
    engine.config,engine.model_runner = cfg,runner
    engine.block_manager = BlockManager(16,4,False)
    engine.scheduler = Scheduler(cfg,engine.block_manager)
    engine.tokenizer = SimpleNamespace(decode=lambda ids,**kw:str(ids))
    return engine


def selected_contiguous_kv(engine, seq, keep):
    """Independent oracle: first gather logical sequence, then each head's positions."""
    pool = engine.model_runner.kv_cache
    result = []
    for layer in range(pool.shape[0]):
        kv = []
        for kind in range(2):
            logical = torch.cat([pool[layer,kind,b] for b in seq.block_table],dim=0)[:len(seq)]
            kv.append(torch.stack([logical[keep[layer,h],h] for h in range(pool.shape[4])],dim=1).clone())
        result.append(kv)
    return result


class ContiguousOracle:
    """Same model weights, independent contiguous KV and SDPA; no paged reads/writes."""
    def __init__(self,engine,cache):
        self.engine,self.cache = engine,cache

    @torch.inference_mode()
    def advance(self, token, position):
        from contextlib import ExitStack
        model = self.engine.model_runner.model
        with ExitStack() as stack:
            for index,layer in enumerate(model.model.layers):
                attention = layer.self_attn.attn
                def forward(q,k,v,index=index,attention=attention):
                    key = torch.cat((self.cache[index][0],k),dim=0)
                    value = torch.cat((self.cache[index][1],v),dim=0)
                    self.cache[index] = [key,value]
                    repeat = q.shape[1]//k.shape[1]
                    out = F.scaled_dot_product_attention(
                        q.transpose(0,1).unsqueeze(0),
                        key.repeat_interleave(repeat,dim=1).transpose(0,1).unsqueeze(0),
                        value.repeat_interleave(repeat,dim=1).transpose(0,1).unsqueeze(0),
                        attn_mask=torch.ones(1,1,1,len(key),device=q.device,dtype=torch.bool),
                        is_causal=False,scale=attention.scale)
                    return out.squeeze(0).transpose(0,1).reshape(1,-1)
                stack.enter_context(patch.object(attention,"forward",forward))
            device = self.engine.model_runner.kv_cache.device
            hidden = model(torch.tensor([token],device=device),torch.tensor([position],device=device))
            return model.compute_logits(hidden)


class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.old_size = Sequence.block_size
        Sequence.block_size = 4
        self.engine = tiny_engine()
        self.generator = StandaloneKVGenerator(self.engine,ImportanceConfig(6,2,3))
        self.unrelated_hashes = {}

    def tearDown(self):
        Sequence.block_size = self.old_size

    def assert_released(self):
        self.assertEqual(len(self.engine.block_manager.free_block_ids),16)
        self.assertFalse(self.engine.block_manager.used_block_ids)
        for key,block_id in self.engine.block_manager.hash_to_block_id.items():
            self.assertEqual(self.unrelated_hashes.get(key),block_id)
        self.assertIsNone(get_context().slot_mapping)
        for layer in self.engine.model_runner.model.model.layers:
            self.assertFalse(layer.self_attn.attn._forward_pre_hooks)

    def test_fragmented_pages_overlap_and_head_specific_values(self):
        manager = self.engine.block_manager
        # Rotate free-list order: positions must not be confused with physical slots.
        manager.free_block_ids.rotate(5)
        seq = Sequence(list(range(20)))
        manager.allocate(seq)
        pool = self.engine.model_runner.kv_cache
        with torch.no_grad():
            pool.copy_(torch.arange(pool.numel()).reshape_as(pool))
        keep = torch.tensor([[[0,2,8,9,13,18],[1,3,7,8,14,18]],
                             [[0,3,4,9,12,18],[2,5,6,8,15,18]]])
        expected = selected_contiguous_kv(self.engine,seq,keep)
        before = list(seq.block_table)
        stats = compact_paged_kv(self.engine,seq,keep,prompt_tokens=20)
        self.assertEqual(stats["released_pages"],3)
        self.assertEqual(seq.block_table,before[:2])
        for layer in range(2):
            for kind in range(2):
                got = torch.cat([pool[layer,kind,b] for b in seq.block_table])[:6]
                torch.testing.assert_close(got,expected[layer][kind],rtol=0,atol=0)
        manager.deallocate(seq)
        self.assert_released()

    def test_invalid_indices_fail_before_any_write(self):
        seq = Sequence(list(range(20)))
        self.engine.block_manager.allocate(seq)
        pool = self.engine.model_runner.kv_cache
        before = pool.clone()
        for values in ([0,0,1],[0,2,19],[0,3,2],[-1,0,1]):
            with self.subTest(values=values),self.assertRaises(ValueError):
                compact_paged_kv(self.engine,seq,torch.tensor(values).expand(2,2,-1),prompt_tokens=20)
            torch.testing.assert_close(pool,before,rtol=0,atol=0)
        self.engine.block_manager.deallocate(seq)

    def test_decode_matches_contiguous_oracle_across_pages(self):
        saved = {}
        def observe(engine,seq,keep):
            saved["kv"] = selected_contiguous_kv(engine,seq,keep)
        prompt = list(range(1,17))
        with self.generator.prepare(prompt,[4,5,6],before_compaction=observe) as session:
            oracle = ContiguousOracle(self.engine,saved["kv"])
            token = prompt[-1]
            for step in range(11):
                expected = oracle.advance(token,len(prompt)-1+step)
                got = session.advance(token)
                torch.testing.assert_close(got,expected,rtol=1e-6,atol=1e-6)
                self.assertEqual(session.trace[-1]["cache_write_index"],6+step)
                self.assertEqual(session.trace[-1]["position"],15+step)
                token = got.argmax().item()
            self.assertEqual(len(session.seq.block_table),5)
        with self.assertRaises(RuntimeError):
            session.advance(1)
        self.assert_released()

    def test_retaining_all_matches_ordinary_generation(self):
        self.engine.config.eos = -1
        self.engine.scheduler.eos = -1
        prompt = [1,2,3,4,5,6]
        expected = self.engine.generate([prompt],SamplingParams(temperature=0,max_tokens=14))[0]["token_ids"][len(prompt):]
        # Ordinary generation leaves hashes even with prefix caching disabled.
        # A new allocation may overwrite a matching hash before compaction clears
        # it. Any surviving entries must come from the preceding ordinary request.
        self.unrelated_hashes = dict(self.engine.block_manager.hash_to_block_id)
        result = self.generator.generate(prompt,[],max_new_tokens=8)
        self.assertEqual(list(result.token_ids),expected)
        self.assertFalse(result.cache_stats["selection_applied"])
        self.assert_released()

    def test_empty_history_and_first_page_allocation(self):
        with self.generator.prepare([1],[]) as session:
            self.assertEqual(session.cache_length,0)
            self.assertEqual(session.seq.block_table,[])
            session.advance(1)
            self.assertEqual(session.trace[0]["position"],0)
            self.assertEqual(session.trace[0]["cache_write_index"],0)
            self.assertEqual(len(session.seq.block_table),1)
        self.assert_released()

    def test_eos_early_stop_and_repeat_isolation(self):
        with patch.object(self.engine.model_runner.model,"compute_logits",return_value=torch.eye(32)[31:32]):
            for _ in range(2):
                result = self.generator.generate(list(range(1,17)),[2,3],max_new_tokens=10)
                self.assertEqual(result.token_ids,(31,))
                self.assertEqual(result.stop_reason,"eos")
                self.assert_released()

    def test_decode_failure_frees_pages_and_invalidates_session(self):
        session = None
        with self.assertRaisesRegex(RuntimeError,"injected"):
            with self.generator.prepare(list(range(1,17)),[2,3]) as session:
                with patch.object(self.engine.model_runner.model,"forward",side_effect=RuntimeError("injected")):
                    session.advance(16)
        self.assertTrue(session.failed)
        self.assert_released()

    def test_compaction_failure_cleanup(self):
        with patch("nanovllm.compression.paged_cache.compact_paged_kv",side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError,"injected"):
                with self.generator.prepare(list(range(1,17)),[2,3]):
                    pass
        self.assert_released()

    def test_context_and_pool_limits(self):
        with self.assertRaises(ValueError):
            self.generator.generate([1]*60,[],max_new_tokens=8)
        self.engine.config.num_kvcache_blocks = 2
        with self.assertRaises(ValueError):
            self.generator.generate([1]*7,[],max_new_tokens=3)
        self.engine.config.num_kvcache_blocks = 16
        self.assert_released()


if __name__ == "__main__":
    unittest.main()
