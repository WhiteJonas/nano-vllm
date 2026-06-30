"""前向上下文 —— attention 和 model_runner 之间传分页/变长元数据。

用一个全局 Context（dataclass）+ get/set/reset，attention.forward 从这里读
slot_mapping / block_tables / cu_seqlens 等，避免一路透传参数。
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

_CONTEXT = Context()

def get_context() -> Context:
    return _CONTEXT

def set_context(is_prefill: bool, cu_seqlens_q=None, cu_seqlens_k=None,
                max_seqlen_q: int = 0, max_seqlen_k: int = 0,
                slot_mapping=None, context_lens=None, block_tables=None) -> None:
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                       max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context() -> None:
    global _CONTEXT
    _CONTEXT = Context()
