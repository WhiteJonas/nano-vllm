import unittest
from unittest.mock import patch
import torch

from nanovllm.pd.topology import (PDTopology, partition_batches, collect_outputs,
                                  build_batches, partition_length_batches, prompt_class)
from nanovllm.utils import parallel


class PDTopologyTests(unittest.TestCase):
    def test_exact_threshold_is_long(self):
        self.assertEqual([prompt_class(n) for n in [1, 255, 256, 257]],
                         ['short', 'short', 'long', 'long'])

    def test_length_pools_preserve_requests_without_mixing(self):
        cases = [dict(id=i, prompt_token_ids=[1]*n)
                 for i, n in enumerate([256, 1, 257, 255, 2, 300, 3, 400, 4, 500])]
        batches = build_batches(cases, 2, 256)
        plans = [list(partition_length_batches(batches, i)) for i in range(4)]
        self.assertTrue(all(plans))
        ids = []
        for instance, plan in enumerate(plans):
            for _, batch in plan:
                self.assertLessEqual(len(batch), 2)
                self.assertTrue(all((len(c['prompt_token_ids']) < 256) == (instance < 2)
                                    for c in batch))
                ids.extend(c['id'] for c in batch)
        self.assertEqual(sorted(ids), list(range(len(cases))))
        # Arrival order is preserved within each class before pool dispatch.
        flattened = [c['id'] for batch in batches for c in batch]
        self.assertEqual(flattened, [1, 3, 4, 6, 8, 0, 2, 5, 7, 9])

    def test_one_class_does_not_borrow_other_pool(self):
        for n, idle in [(255, [2, 3]), (256, [0, 1])]:
            batches = build_batches([dict(id=i, prompt_token_ids=[1]*n) for i in range(5)], 2, 256)
            for instance in idle:
                self.assertEqual(list(partition_length_batches(batches, instance)), [])

    def test_length_routing_rejects_mixed_batch(self):
        mixed = [[dict(prompt_token_ids=[1]*255), dict(prompt_token_ids=[1]*256)]]
        with self.assertRaisesRegex(ValueError, 'homogeneous'):
            list(partition_length_batches(mixed, 0))

    def test_eight_independent_model_groups(self):
        topo = PDTopology(1)
        self.assertEqual(topo.groups, [[r] for r in range(8)])
        self.assertEqual(topo.prefill_instances, 4)
        self.assertEqual([topo.leader(r) for r in range(8)], list(range(8)))

    def test_tp4_compatibility(self):
        topo = PDTopology(4)
        self.assertEqual(topo.groups, [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(topo.prefill_instances, 1)
        self.assertEqual(topo.leader(7), 4)

    def test_tail_and_idle_instances_are_routed_once(self):
        for count in (1, 3, 4, 9, 17):
            for instances in (1, 2, 4, 8):
                routed = [item for i in range(instances)
                          for item in partition_batches(list(range(count)), i, instances)]
                self.assertEqual(sorted(routed), list(enumerate(range(count))))
        self.assertEqual(list(partition_batches([1], 3, 4)), [])

    def test_output_collection_rejects_duplicates_and_missing_rows(self):
        report = dict(batches=[dict(case_ids=['a'], token_ids=[[1, 2]])])
        self.assertEqual(collect_outputs([report, dict(batches=[])]), {'a': [1, 2]})
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            collect_outputs([report, report])
        with self.assertRaisesRegex(ValueError, 'count'):
            collect_outputs([dict(batches=[dict(case_ids=['a'], token_ids=[])])])

    def test_external_tp1_keeps_gpu_placement_and_skips_model_collectives(self):
        try:
            with patch.object(parallel.dist, 'is_initialized', return_value=True), \
                 patch.object(parallel.dist, 'get_rank', return_value=0), \
                 patch.object(parallel.dist, 'get_world_size', return_value=1), \
                 patch.object(torch.cuda, 'set_device') as set_device, \
                 patch.object(parallel.dist, 'all_reduce') as reduce, \
                 patch.object(parallel.dist, 'all_gather') as gather:
                parallel.init_distributed(0, 1, 'cuda', group=object())
                tensor = torch.ones(2)
                self.assertIs(parallel.all_reduce(tensor), tensor)
                self.assertIs(parallel.all_gather_last_dim(tensor), tensor)
                set_device.assert_not_called()
                reduce.assert_not_called()
                gather.assert_not_called()
        finally:
            parallel.init_distributed(0, 1, 'cpu')


if __name__ == '__main__':
    unittest.main()
