"""RMSNorm（Qwen3 用的归一化）—— 直白版：只做归一化，不掺残差。

残差相加由 DecoderLayer 显式负责（output = input + 子块(norm(input))）。
"""

from __future__ import annotations

import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)        # [..., 1]
        out = x * torch.rsqrt(var + self.eps)            # [..., H]
        return out.to(orig_dtype) * self.weight
