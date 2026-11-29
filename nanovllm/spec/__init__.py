"""投机解码（Speculative Decoding）—— draft-verify + 修正拒绝采样 + 状态回滚。

适配 Qwen3.5 混合栈：全注意力层走分页 KV 回滚，线性注意力层走 state 快照/恢复。
任务清单与设计说明见仓库根目录 SPEC_DECODE_TASKS.md。
"""

from nanovllm.spec.config import SpecDecodeConfig

__all__ = ["SpecDecodeConfig"]
