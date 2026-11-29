"""采样参数。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SamplingParams:
    """单个请求的采样配置。"""

    temperature: float = 1.0       # 温度；0 表示贪心（取 argmax）
    max_tokens: int = 64           # 最多生成多少 token
    ignore_eos: bool = False       # 是否忽略 eos（强制生成满 max_tokens）
