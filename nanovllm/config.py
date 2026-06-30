"""全局配置 Config —— 模型、内存、调度参数集中一处。单卡单进程。"""
from __future__ import annotations

import os
from dataclasses import dataclass

from transformers import AutoConfig

@dataclass
class Config:
    # ---- 模型 ----
    model: str = ""                          # 模型目录（含 safetensors + config.json）
    hf_config: object | None = None          # 从 config.json 读出的 HF 配置对象

    # ---- 内存 / KV ----
    block_size: int = 256                    # 每个 KV block 容纳多少 token
    gpu_memory_utilization: float = 0.9      # 给 KV cache 用的显存比例
    num_kvcache_blocks: int = -1             # KV block 总数；-1 表示运行时按显存测出
    enable_prefix_cache: bool = True         # 是否开启前缀缓存（关掉则每次全量 prefill）

    # ---- 调度 ----
    max_num_seqs: int = 256                  # 同时最多多少个序列在 batch
    max_num_batched_tokens: int = 32768      # 一个 prefill 批最多多少 token（token 预算）
    max_model_len: int = 4096                # 单序列最大长度（prompt + output）

    # ---- 执行 ----
    eos: int = -1                            # eos token id（运行时从 tokenizer 填）
    device: str = "cuda"                     # 单卡设备；无 GPU 时可设 "cpu" 跑通逻辑

    def __post_init__(self):
        assert os.path.isdir(self.model), f"模型目录不存在: {self.model}"
        assert self.block_size > 0, f"block_size 必须 > 0，当前 {self.block_size}"
        self.hf_config = AutoConfig.from_pretrained(self.model)
        max_pos = getattr(self.hf_config, "max_position_embeddings", self.max_model_len)
        self.max_model_len = min(self.max_model_len, max_pos)

