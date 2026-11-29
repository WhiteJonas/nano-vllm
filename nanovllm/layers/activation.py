"""SiLU 门控激活（Qwen2 MLP 用）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    """输入是 gate/up 拼接的张量，按一半切开：silu(gate) * up。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # TODO: 沿最后一维对半切成 gate, up；返回 F.silu(gate) * up
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
