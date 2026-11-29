"""RMSNorm（Qwen3 用的归一化）—— 直白版：只做归一化，不掺残差。

残差相加由 DecoderLayer 显式负责（output = input + 子块(norm(input))）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm，两种 weight 约定二选一。

    ★ residual_weight=False（默认，Qwen3）：`out * weight`，weight 一初始化。
    ★ residual_weight=True（Qwen3.5 的各层 layernorm）：`out * (1 + weight)`，
      weight **零初始化**。

    这两种约定不能混用 —— 用错的后果很吓人但很好认：
      拿 1+w 约定的 checkpoint（weight≈0）喂给 `out * weight`，输出**全是 0**。
    Qwen3.5 dense 里两种同时存在：
      - Qwen3_5RMSNorm（input_layernorm / post_attention_layernorm / model.norm）-> 1+w
      - Qwen3_5RMSNormGated（GatedDeltaNet 内部的 norm）-> 普通 w
    所以同一个模型里要按位置分别传。
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6,
                 residual_weight: bool = False):
        super().__init__()
        self.eps = eps
        self.residual_weight = residual_weight
        init = torch.zeros if residual_weight else torch.ones
        self.weight = nn.Parameter(init(hidden_size))

    def forward(self, x: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        """把 x 沿最后一维（hidden 维）归一化，再乘可学习权重。

        步骤：
          - var = mean(x^2, dim=-1)     # 每个 token 各自的均方
          - out = x * rsqrt(var + eps)  # 归一化（用 float32 算更稳）
          - 乘 weight，转回原 dtype 返回

        gate（可选）：Qwen3.5 的 GatedDeltaNet 用的 gated RMSNorm。
          ★ 顺序是 **norm 完再上门控**：`norm(x) * silu(gate)`，
            不是 `norm(x * silu(gate))` —— 官方 Qwen3_5RMSNormGated 里
            注释明写 "Norm before gate"。反了不报错、输出通顺，属静默算错。
          ★ silu(gate) 在 fp32 里算（官方 `F.silu(gate.to(torch.float32))`），
            算完再一起降回原 dtype。
        """
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)        # [..., 1]
        out = x * torch.rsqrt(var + self.eps)            # [..., H]

        if self.residual_weight:
            # Qwen3_5RMSNorm：fp32 里乘 (1+w) 再降回（官方注释提到 HF PR #29402
            # 的约定差异：Llama 是 x.to(fp16)*w，Qwen3.5 是 (x*w).to(fp16)）
            out = out * (1.0 + self.weight.float())
            out = out.to(orig_dtype)
        else:
            out = out.to(orig_dtype) * self.weight

        if gate is not None:
            out = out.float() * torch.nn.functional.silu(gate.float())
            out = out.to(orig_dtype)
        return out
