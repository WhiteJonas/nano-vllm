"""线性层 —— v3 + 张量并行(TP)版：Column / Row / 合并投影。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TP 心智模型（记住这张图，面试直接画）：

  一个线性层  y = x W^T   把 W 切到 tp 张卡上，有两种切法：

  ┌ ColumnParallel：切【输出维】(W 的第 0 维 / output_size)
  │   每卡拿 W 的一部分行 → 各自算出 y 的一部分列 → 无需通信，天然是"切开的 y"
  │   用于：qkv_proj（切 head）、gate_up_proj（切 intermediate）
  │
  └ RowParallel：切【输入维】(W 的第 1 维 / input_size)
      每卡拿 W 的一部分列 + x 的对应一部分 → 各自算出"部分和" → 末尾 all_reduce 求全和
      用于：o_proj、down_proj

  为什么这样配对：Column 的输出正好是"切开的"，喂给紧随其后的 Row 作输入刚好对齐，
  所以 attn(Column qkv → Row o_proj) 和 mlp(Column gate_up → Row down_proj)
  各只在最后做【一次】all_reduce。一层 Transformer = 2 次 all_reduce。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanovllm.utils.parallel import get_rank, get_world_size, all_reduce


class ReplicatedLinear(nn.Module):
    """不切分的线性层：每张卡都持有完整权重（如某些 norm 后的小投影）。
    o_proj/qkv 等会用下面的并行版；这个留作 baseline / 不切的场景。"""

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


# ══════════════════════════════════════════════════════════════════════════
# 单卡版（你原来填好、能跑的实现）—— qwen3.py 默认用这两个。
# TP 版在下方（ColumnParallelLinear 等），要做 TP 时再切换 qwen3.py 的 import。
# ══════════════════════════════════════════════════════════════════════════

class MergedColumnLinear(ReplicatedLinear):
    """合并多个投影（如 MLP 的 gate+up）：一次 matmul 出多段。
    weight_loader 需要 shard_id 指明加载的是第几段，把 HF 分开的权重拼进合并参数。
    """

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias=bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: int) -> None:
        # 按 shard_id 定位该段在合并权重输出维上的偏移区间，把 loaded_weight 拷进去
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
        # shard_id in {"q","k","v"}，按对应 head 范围算输出维偏移，拷入合并权重
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        offset, size = 0, 0
        if shard_id == "q":
            offset, size = 0, q_size
        elif shard_id == "k":
            offset, size = q_size, kv_size
        else:
            offset, size = q_size + kv_size, kv_size

        param_slice = param.data.narrow(0, offset, size)
        param_slice.copy_(loaded_weight)

# ══════════════════════════════════════════════════════════════════════════
# TP 版（骨架，带 TODO）—— 见 TP_TASKS.md。填完并把 qwen3.py import 切到这些类。
# ══════════════════════════════════════════════════════════════════════════

class ColumnParallelLinear(nn.Module):
    """按【输出维】切分：output_size 被 tp 张卡平分，每卡只持有 output_size/tp 行。

    forward 无通信（各卡产出 y 的不同列，本来就该是切开的）。
    weight_loader 要把"完整权重"里属于本 rank 的那一段切出来加载。
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__()
        self.tp_rank = get_rank() #GPU编号
        self.tp_size = get_world_size() #GPU数量
        self.input_size = input_size
        self.output_size = output_size
        self.output_size_per_partition = output_size // self.tp_size
        self.weight = nn.Parameter(torch.empty(self.output_size_per_partition, input_size))
        self.bias = nn.Parameter(torch.empty(self.output_size_per_partition)) if bias else None

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        lenth = self.output_size_per_partition
        now_weight = loaded_weight.narrow(0, self.tp_rank * lenth, lenth)
        param.data.copy_(now_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

class MergedColumnParallelLinear(ColumnParallelLinear):
    """合并 + Column 并行：如 gate_up_proj，把 [gate, up] 合并成一个 Column 层。

    难点：既要按 shard_id 定位是 gate 段还是 up 段，又要在每段内部按 rank 再切。
    """
    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes                # 如 [intermediate, intermediate]
        self.tp_rank = get_rank() #GPU编号
        self.tp_size = get_world_size() #GPU数量

        for size in output_sizes:
            assert size % self.tp_size == 0, (
                f"Output size {size} must be divisible by tp_size {self.tp_size}."
            )

        super().__init__(input_size, sum(output_sizes), bias=bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor,
                      shard_id: int) -> None:
        # loaded_weight 是【单个 shard】(gate 或 up)的完整权重，loader.py 分开传进来，
        # 还没按 tp 切。所以：param_offset 要累加前面 shard 的段(定位本段在合并参数里的位置)，
        # 但 weight_offset 只在【本 shard 自己的权重】里按 rank 切，不累加前面 shard。
        param_offset = 0
        for i in range(shard_id):
            param_offset += self.output_sizes[i] // self.tp_size

        lenth = self.output_sizes[shard_id] // self.tp_size
        weight_offset = self.tp_rank * lenth

        now_weight = loaded_weight.narrow(0, weight_offset, lenth)
        param_slice = param.data.narrow(0, param_offset, lenth)
        param_slice.copy_(now_weight)

class QKVParallelLinear(ColumnParallelLinear):
    """QKV 合并 + Column 并行：按 head 切到各卡（GQA 下 q/kv head 数不同）。

    单卡 v3 里 QKVLinear 不切 head；TP 版每卡只负责 num_heads/tp 个 q head、
    num_kv_heads/tp 个 kv head。这正是"KV cache 按 kv_head 切"能成立的原因。
    """

    def __init__(self, hidden_size: int, head_dim: int, total_num_heads: int,
                 total_num_kv_heads: int, bias: bool = False,
                 q_head_dim: int | None = None):
        """q_head_dim：q 段【每个 head】的宽度，默认等于 head_dim。

        Qwen3.5 / Qwen3-Next 的 Gated Attention 把输出门控融进 q_proj —— q 段每 head
        宽 head_dim*2，前半是 q、后半是 gate（checkpoint 里没有独立的 gate 权重）。
        传 q_head_dim=head_dim*2 即可，k/v 段仍是 head_dim。
        """
        self.tp_rank = get_rank() #GPU编号
        self.tp_size = get_world_size()
        self.head_dim = head_dim
        self.q_head_dim = q_head_dim if q_head_dim is not None else head_dim
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        self.num_heads = total_num_heads // self.tp_size
        self.num_kv_heads = total_num_kv_heads // self.tp_size
        output_size = total_num_heads * self.q_head_dim + 2 * total_num_kv_heads * head_dim
        super().__init__(hidden_size, output_size, bias=bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor,
                      shard_id: str) -> None:
        # loaded_weight 是【单个 q/k/v shard】的完整权重(loader.py 分开传)，
        # 所以 weight_offset 只在本 shard 内按 rank 切，不含 q/k/v 之间的段偏移；
        # param_offset 才需要 q→k→v 的段偏移(定位到合并参数里的位置)。
        # ★ q 段用 q_head_dim（门控融合时是 head_dim*2），k/v 段用 head_dim。
        q_len = self.num_heads * self.q_head_dim
        kv_len = self.num_kv_heads * self.head_dim

        if shard_id == 'q':
            weight_offset = self.tp_rank * q_len
            param_offset = 0
            lenth = q_len

        elif shard_id == 'k':
            weight_offset = self.tp_rank * kv_len
            param_offset = q_len
            lenth = kv_len

        else:
            weight_offset = self.tp_rank * kv_len
            param_offset = q_len + kv_len
            lenth = kv_len

        param_slice = param.data.narrow(0, param_offset, lenth)
        now_weight = loaded_weight.narrow(0, weight_offset, lenth)
        param_slice.copy_(now_weight)

class RowParallelLinear(nn.Module):
    """按【输入维】切分：input_size 被 tp 张卡平分，每卡持有 input_size/tp 列。

    forward：每卡拿到"切开的输入"，各算部分和，末尾 all_reduce 求全和。
    用于 o_proj / down_proj —— 它们的输入正好是前面 Column 层切开的输出。
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__()
        self.tp_rank = get_rank()
        self.tp_size = get_world_size()
        self.input_size = input_size
        self.output_size = output_size
        self.input_size_per_partition = self.input_size // self.tp_size
        self.weight = nn.Parameter(torch.empty(self.output_size, self.input_size_per_partition))
        self.bias = nn.Parameter(torch.empty(self.output_size)) if bias else None

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        if param.dim() == 1:
            if self.tp_rank == 0:
                param.data.copy_(loaded_weight)
            else:
                param.data.zero_()
            return

        lenth = self.input_size_per_partition
        offset = self.tp_rank * lenth
        now_weight = loaded_weight.narrow(1, offset, lenth)
        param.data.copy_(now_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_rank == 0:
            out = F.linear(x, self.weight, self.bias)
        else:
            out = F.linear(x, self.weight, None)

        if self.tp_size > 1:
            out = all_reduce(out)
        return out
