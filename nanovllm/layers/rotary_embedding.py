"""旋转位置编码 RoPE。

骨架：给结构和 forward 签名，cos/sin 预计算与 apply 留 TODO。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rotary_dim: int, max_position: int, base: float):
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        #旋转角度：cos( m * θ_i)
        # m = 0,1,2... 代表第几个token
        # i = 0,1,2... 代表第几个维度组（每两个维度是一组)
        # TODO: 预计算 inv_freq，并按 max_position 缓存好 cos/sin 表（register_buffer）
        #inv_freq: θ_0， θ_1， θ_2， ...，θ_rotary_dim
        inv_freq = 1.0 / (
            base ** ( torch.arange(0, rotary_dim, 2).float() / rotary_dim )
        )

        positions = torch.arange(max_position).float()
        temp = torch.outer(positions, inv_freq)
        cos_freq = torch.cos(temp)
        sin_freq = torch.sin(temp)
        """ cos_freq:{  
            [0 * θ_0, 0 * θ_1, 0 * θ_2, ..., 0 * θ_(rotary_dim-1) ],
            [1 * θ_0, 1 * θ_1, 1 * θ_2, ..., 1 * θ_(rotary_dim-1) ],
            ...
            [(max_position - 1) * θ_0, (max_position - 1)  * θ_1, (max_position - 1)  * θ_2, ..., (max_position - 1)  * θ_(rotary_dim-1) ],
        }"""
        self.register_buffer("cos_freq", cos_freq)
        self.register_buffer("sin_freq", sin_freq)

    def rotate_half(self, x: torch.Tensor):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor):
        """按 positions 取 cos/sin，对 query/key 做旋转。

        TODO：
          - 用 positions 索引 cos/sin 表
          - 对 q/k 的前 rotary_dim 维做 rotate_half 旋转
          - 返回旋转后的 query, key
        """
        cos = self.cos_freq[positions]
        sin = self.sin_freq[positions]
        cos = torch.cat([cos, cos], dim = -1).unsqueeze(1)
        sin = torch.cat([sin, sin], dim = -1).unsqueeze(1)
        cos = cos.to(query.dtype)
        sin = sin.to(query.dtype)
        """ 
        [a, b] -> [a, a, b, b]
        }"""
        rotary_dim = cos.shape[-1]

        query_rot = query[..., :rotary_dim]
        query_pass = query[..., rotary_dim:]

        query_rot = query_rot * cos + self.rotate_half(query_rot) * sin

        query = torch.cat([query_rot, query_pass], dim=-1)

        key_rot = key[..., :rotary_dim]
        key_pass = key[..., rotary_dim:]

        key_rot = key_rot * cos + self.rotate_half(key_rot) * sin

        key = torch.cat([key_rot, key_pass], dim=-1)
        return query, key
