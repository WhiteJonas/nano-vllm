"""词嵌入 + 输出头 —— v3 单卡版：普通 Embedding / Linear，不做 vocab 并行。

v2 这里做了 VocabParallel（按 vocab 维切 + all_reduce / gather）。单卡直接用
完整词表，结构最简单。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Embedding(nn.Module):
    """完整词嵌入（单卡，不切 vocab）。"""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        param.data.copy_(loaded_weight)


    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weight)


class LMHead(Embedding):
    """输出头：复用权重张量（可与 embedding tie），forward 出完整 logits。"""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # TODO: F.linear(hidden_states, self.weight)  -> [n, vocab]
        return F.linear(hidden_states, self.weight)
