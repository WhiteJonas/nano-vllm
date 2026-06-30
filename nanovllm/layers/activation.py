"""SiLU 门控激活（SwiGLU 的 silu(gate) * up）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class SiluAndMul(nn.Module):
    """输入是 gate/up 拼接的张量，按一半切开：silu(gate) * up。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
