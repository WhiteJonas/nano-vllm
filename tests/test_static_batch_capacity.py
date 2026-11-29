import unittest

import torch

from nanovllm.compression.static_batch import required_pages, StaticBatchKVGenerator, PageAdmissionError
from nanovllm.compression.importance import ImportanceConfig
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import get_context
from test_paged_compression import tiny_engine


class CapacityTests(unittest.TestCase):
    def test_full_output_boundary(self):
        self.assertEqual(required_pages([4096], 256, 64), 68)
        self.assertEqual(required_pages([8192], 256, 64), 132)
        self.assertEqual(required_pages([4096], 1, 64), 64)

    def test_transient_prefill_and_decode(self):
        self.assertEqual(required_pages([8192], 256, 64, 1024), 129)
        self.assertEqual(required_pages([8192]*32, 256, 64, 1024), 640)
        self.assertEqual(required_pages([8192]*2, 1, 64, 1024), 145)

    def test_short_prompt_bypass(self):
        self.assertEqual(required_pages([20], 1, 64, 1024), 1)
        self.assertEqual(required_pages([65], 64, 64, 1024), 2)


class StaticBatchTests(unittest.TestCase):
    def setUp(self):
        self.old_size=Sequence.block_size
        Sequence.block_size=4
        self.engine=tiny_engine()
        self.batcher=StaticBatchKVGenerator(self.engine,ImportanceConfig(6,2,3))
        self.prompts=[list(range(1,17)),list(range(2,21))]
        self.drafts=[[4,5],[6,7,8]]

    def tearDown(self):
        Sequence.block_size=self.old_size

    def assert_clean(self):
        self.assertFalse(self.engine.block_manager.used_block_ids)
        self.assertEqual(len(self.engine.block_manager.free_block_ids),16)
        self.assertIsNone(get_context().slot_mapping)
        for layer in self.engine.model_runner.model.model.layers:
            self.assertFalse(layer.self_attn.attn._forward_pre_hooks)

    def test_mixed_batch_matches_independent_requests(self):
        for compressed in (False,True):
            singles, expected_logits=[],[]
            for prompt,draft in zip(self.prompts,self.drafts):
                observed=[]
                result=self.batcher.run([prompt],output_tokens=9,compressed=compressed,
                    lookahead_tokens=3,fixed_drafts=[draft] if compressed else None,
                    observer=lambda step,logits:observed.append(logits.clone()))
                singles.append(result['requests'][0]['token_ids'])
                expected_logits.append(observed)
            got_logits=[]
            result=self.batcher.run(self.prompts,output_tokens=9,compressed=compressed,
                lookahead_tokens=3,fixed_drafts=self.drafts if compressed else None,
                observer=lambda step,logits:got_logits.append(logits.clone()))
            self.assertEqual(singles,[r['token_ids'] for r in result['requests']])
            for step,logits in enumerate(got_logits):
                expected=torch.cat([rows[step] for rows in expected_logits])
                torch.testing.assert_close(logits,expected,rtol=1e-5,atol=1e-5)
            self.assert_clean()

    def test_failure_releases_every_request(self):
        def fail(*args):raise RuntimeError('observer failure')
        with self.assertRaisesRegex(RuntimeError,'observer failure'):
            self.batcher.run(self.prompts,output_tokens=9,compressed=True,
                lookahead_tokens=3,fixed_drafts=self.drafts,observer=fail)
        self.assert_clean()

    def test_over_capacity_rejected_before_allocation(self):
        with self.assertRaises(PageAdmissionError):
            self.batcher.run(self.prompts*3,output_tokens=9,compressed=False,lookahead_tokens=3)
        self.assert_clean()


if __name__ == '__main__':
    unittest.main()
