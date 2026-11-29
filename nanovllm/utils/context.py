"""前向上下文 —— attention 和 model_runner 之间传"这一步的分页/变长元数据"。

骨架：用一个全局 Context（dataclass）+ get/set/reset。attention.forward 从这里读
slot_mapping / block_tables / cu_seqlens 等，避免一路透传参数。
v3 保留：即便降级用 SDPA，变长 prefill 仍需 cu_seqlens 切序列、decode 仍需分页元数据。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Context:
    is_prefill: bool = False
    # prefill 用（变长序列切分）：
    cu_seqlens_q: torch.Tensor | None = None    # query 累计长度前缀和
    cu_seqlens_k: torch.Tensor | None = None    # key 累计长度前缀和
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    # KV 写入 / decode 读取用：
    slot_mapping: torch.Tensor | None = None    # 每个 token 写到 KV 池的全局槽位
    context_lens: torch.Tensor | None = None    # decode 时各序列当前长度
    block_tables: torch.Tensor | None = None    # 各序列的物理块号表（padding 成矩形）

    # ── Qwen3.5 线性注意力层用（全注意力层不用）──
    # linear_state[layer_idx] = 本层、本 batch 各序列的 recurrent state（+ conv 滑窗 state）。
    # 与分页 KV 不同：大小恒定，不随 token 数增长。GatedDeltaNet 从这里按 layer_idx 读写。
    # 结构建议：dict[int, dict]，如 {layer_idx: {"recurrent": Tensor, "conv": Tensor}}。
    linear_state: dict | None = None
    # decode 时本 batch 各序列在 state buffer 里的行号（哪几条序列参与这步），供索引用。
    seq_state_ids: torch.Tensor | None = None

    # ── 投机解码用 ──
    # None     普通 prefill / decode：线性层 prefill 从零状态起算
    # "verify" verify 一次推进 γ+1 步：线性层必须【从 buffer 里的当前 state 起算】
    # "advance" 被拒后用真正确认的 token 重推 state，同样从当前 state 起算
    # ★ 走 prefill 的代码路径但语义是"接着推"，所以不能靠 is_prefill 区分。
    spec_phase: str | None = None


_CONTEXT = Context()


def get_context() -> Context:
    return _CONTEXT


def set_context(is_prefill: bool, cu_seqlens_q=None, cu_seqlens_k=None,
                max_seqlen_q: int = 0, max_seqlen_k: int = 0,
                slot_mapping=None, context_lens=None, block_tables=None,
                linear_state=None, seq_state_ids=None, spec_phase=None) -> None:
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                       max_seqlen_k, slot_mapping, context_lens, block_tables,
                       linear_state, seq_state_ids, spec_phase)


def reset_context() -> None:
    global _CONTEXT
    _CONTEXT = Context()
