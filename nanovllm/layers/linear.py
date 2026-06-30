from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class ReplicatedLinear(nn.Module):
    """普通线性层（单卡，无切分）。"""

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.bias = nn.Parameter(torch.empty(output_size)) if bias else None

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

class MergedColumnLinear(ReplicatedLinear):
    """合并多个投影（如 MLP 的 gate+up）：一次 matmul 出多段。
    """

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias=bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: int) -> None:
        size = self.output_sizes[shard_id]
        offset = 0
        for i in range(shard_id):
            offset += self.output_sizes[i]

        param.data.narrow(0, offset, size).copy_(loaded_weight)

class QKVLinear(ReplicatedLinear):
    """QKV 合并投影（单卡，不切 head，但仍保留 GQA：kv head 数可能 < q head 数）。"""

    def __init__(self, hidden_size: int, head_dim: int, total_num_heads: int,
                 total_num_kv_heads: int, bias: bool = False):
        self.head_dim = head_dim
        self.num_heads = total_num_heads
        self.num_kv_heads = total_num_kv_heads
        output_size = (total_num_heads + 2 * total_num_kv_heads) * head_dim
        super().__init__(hidden_size, output_size, bias=bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: str) -> None:
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        offset, size = 0,0
        if shard_id == "q":
            offset, size = 0, q_size
        elif shard_id == "k":
            offset, size = q_size, kv_size
        else:
            offset, size = q_size + kv_size, kv_size

        param_slice = param.data.narrow(0, offset, size)
        param_slice.copy_(loaded_weight)