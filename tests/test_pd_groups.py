import unittest
from unittest.mock import patch
import torch
from nanovllm.utils import parallel


class PDGroupTests(unittest.TestCase):
    def tearDown(self):
        parallel.init_distributed(0, 1, 'cpu')

    def test_decode_leader_is_global_rank_four(self):
        group = object()
        with patch.object(parallel.dist, 'is_initialized', return_value=True), \
             patch.object(parallel.dist, 'get_rank', return_value=0), \
             patch.object(parallel.dist, 'get_world_size', return_value=4):
            parallel.init_distributed(0, 4, 'cpu', group=group)
        self.assertEqual(parallel.get_rank(), 0)
        with patch.object(parallel.dist, 'get_global_rank', return_value=4), \
             patch.object(parallel.dist, 'broadcast_object_list') as call:
            parallel.broadcast_object({'test': True})
            self.assertEqual(call.call_args.kwargs, {'src': 4, 'group': group})
        with patch.object(parallel.dist, 'all_reduce') as call:
            parallel.all_reduce(torch.ones(1))
            self.assertIs(call.call_args.kwargs['group'], group)
        with patch.object(parallel.dist, 'destroy_process_group') as call:
            parallel.destroy_distributed()
            call.assert_not_called()

    def test_reject_incompatible_external_group(self):
        with patch.object(parallel.dist, 'is_initialized', return_value=True), \
             patch.object(parallel.dist, 'get_rank', return_value=1):
            with self.assertRaises(ValueError):
                parallel.init_distributed(0, 4, 'cpu', group=object())

    def test_standalone_single_rank_needs_no_collective(self):
        parallel.init_distributed(0, 1, 'cpu')
        tensor = torch.ones(1)
        with patch.object(parallel.dist, 'all_reduce') as call:
            self.assertIs(parallel.all_reduce(tensor), tensor)
            call.assert_not_called()


if __name__ == '__main__':
    unittest.main()
