"""稀疏 MoE FFN —— Qwen3.5 MoE 版把 dense 的单个 SwiGLU 换成 N 个专家 + top-k 路由。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
dense MLP：每个 token 都过同一个 gate_up_proj/down_proj。
MoE   MLP：每个 token 先过一个 router（Linear: hidden -> num_experts），选 top-k 个
          专家，只过这 k 个专家的 SwiGLU，再按 router 权重加权求和。

关键 config（以目标 config.json 为准）：
  num_experts               总专家数（如 128）
  num_experts_per_tok       每 token 选几个（top-k，如 8）
  moe_intermediate_size     每个专家的中间维（比 dense intermediate_size 小很多）
  norm_topk_prob            是否把 top-k 的 router 权重归一化（softmax 后再 /sum）
  decoder_sparse_step       每隔几层用 MoE（其余层可能仍是 dense）——由 model 组装时判断
  mlp_only_layers           指定哪些层强制用 dense（不走 MoE）——由 model 组装时判断

v3 单卡先不做专家并行（EP），所有专家都在本卡；正确性优先，性能其次。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanovllm.layers.linear import MergedColumnLinear, ReplicatedLinear
from nanovllm.layers.activation import SiluAndMul
from nanovllm.utils.parallel import get_world_size


class Qwen3MoeExpert(nn.Module):
    """单个专家 = 一个 SwiGLU（结构同 dense MLP，只是中间维用 moe_intermediate_size）。"""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        # 复用你现成的合并列 + SiluAndMul，和 Qwen3MLP 完全同构
        self.gate_up_proj = MergedColumnLinear(hidden_size, [intermediate_size, intermediate_size])
        self.down_proj = ReplicatedLinear(intermediate_size, hidden_size)
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Qwen3MoeSparseMLP(nn.Module):
    """稀疏 MoE 块：router + N 个专家 + top-k 加权聚合。"""

    def __init__(self, config):
        super().__init__()
        # 护栏：专家用的是不切分的 MergedColumnLinear/ReplicatedLinear，没做 EP/TP。
        # tp_size>1 时每张卡都会存满 num_experts 份完整专家权重并重复算一遍
        # （显存翻 tp 倍），和同项目 dense MLP 走 Parallel 版是刻意不一致的。
        # 宁可在建模型时就炸，也别跑到一半 OOM 再回来查这里。
        assert get_world_size() == 1, (
            f"Qwen3MoeSparseMLP 未实现专家并行(EP/TP)，专家权重在每卡都是全量副本；"
            f"当前 world_size={get_world_size()}，请先做 EP 或改用单卡运行。"
        )
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = getattr(config, "norm_topk_prob", True)
        hidden_size = config.hidden_size
        moe_inter = config.moe_intermediate_size

        # router：无 bias 的线性打分层，输出每个专家的 logit
        self.gate = ReplicatedLinear(hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            Qwen3MoeExpert(hidden_size, moe_inter) for _ in range(self.num_experts)
        )
        # Qwen3.5 / Qwen3-Next 特有：shared_expert（每个 token 都过）+ sigmoid 门控。
        # Qwen3-MoE 没有这两个字段 -> has_shared_expert=False，退化成纯 top-k。
        # 属性名对齐 HF（shared_expert / shared_expert_gate），便于 loader 同名加载。
        sz = getattr(config, "shared_expert_intermediate_size", None)
        self.has_shared_expert = bool(sz)

        if self.has_shared_expert:
            self.shared_expert = Qwen3MoeExpert(hidden_size, config.shared_expert_intermediate_size)
            self.shared_expert_gate = ReplicatedLinear(hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [num_tokens, hidden]。返回同形状。
        """
        logits = self.gate(x)  # [T, num_experts]
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = probs.topk(self.top_k, dim=-1)  # [T, k]

        if self.norm_topk_prob: topk_w = topk_w / topk_w.sum(-1, keepdim=True)
        topk_w = topk_w.to(x.dtype)

        final_output = torch.zeros_like(x)

        # ── 按专家聚拢，全程只同步一次 ────────────────────────────────────────
        # 朴素写法是每个专家一轮 `if not mask.any()`：那是 Python 层的 bool 判断，
        # 每轮都强制 cudaStreamSynchronize。128 专家 × MoE 层数 = 一次 forward
        # 几千次同步；decode 时单 token 只激活 top_k 个专家，却要空转 128 轮。
        #
        # 改法：把 [T, k] 个"(token, 专家)配对"拉平成 T*k 个 slot，按专家号排序让
        # 同一专家的 slot 连续，再用 bincount 数出每个专家占几个 slot。只有把这份
        # 计数取回 CPU（.tolist()）需要一次同步，切片和 gather 全在 GPU 上。
        flat_idx = topk_idx.flatten()                # [T*k] 每个 slot 归属哪个专家
        flat_w = topk_w.flatten()                    # [T*k] 对应的路由权重
        order = flat_idx.argsort()                   # slot 下标，按专家号聚拢
        # slot 下标 // top_k 还原成 token 行号（flatten 是行主序）。一次算好，
        # 避免在循环里对每个专家各起一个除法 kernel。
        token_of_slot = order // self.top_k          # [T*k]

        # 唯一的一次 GPU→CPU 同步
        counts = torch.bincount(flat_idx, minlength=self.num_experts).tolist()

        start = 0
        for e_id, n in enumerate(counts):
            if n:
                slots = order[start:start + n]           # 该专家的 slot 下标
                token_ids = token_of_slot[start:start + n]
                expert_out = self.experts[e_id](x[token_ids])
                weights = flat_w[slots].unsqueeze(-1)
                final_output.index_add_(0, token_ids, expert_out * weights)
            start += n

        if self.has_shared_expert:
            shared_expert_out = self.shared_expert(x)
            shared_expert_out = shared_expert_out * torch.sigmoid(self.shared_expert_gate(x) )
            final_output = final_output + shared_expert_out

        return final_output
