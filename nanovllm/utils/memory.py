"""显存测量 —— 给 allocate_kv_cache 估算能开多少 KV block。"""

from __future__ import annotations

import torch


def get_gpu_memory_info(device: int = 0) -> tuple[int, int]:
    """返回 (free_bytes, total_bytes)。CPU 调试时此函数不会被调用。"""
    return torch.cuda.mem_get_info(device)


def kv_cache_bytes_per_block(num_layers: int, block_size: int, num_kv_heads: int,
                             head_dim: int, dtype: torch.dtype) -> int:
    """一个 block 在所有层上的 KV 总字节数（K + V）。
    """
    return 2 * num_layers * block_size * num_kv_heads * head_dim * torch.tensor([], dtype=dtype).element_size()
