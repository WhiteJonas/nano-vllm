"""全局配置 Config —— 把模型、内存、调度相关的参数集中一处。

v3 简化：单卡单进程，去掉 tensor_parallel_size 与 CUDA Graph 开关。
骨架：字段给全（带默认值和注释），__post_init__ 里从模型 config.json 读出
hf_config 的逻辑留 TODO（你填）。引擎各处都从这里取参数。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from transformers import AutoConfig


@dataclass
class Config:
    # ---- 模型 ----
    model: str = ""                          # 模型目录（含 safetensors + config.json）
    hf_config: object | None = None          # 从 config.json 读出的 HF 配置对象（TODO 填）

    # ---- 内存 / KV ----
    block_size: int = 256                    # 每个 KV block 容纳多少 token
    gpu_memory_utilization: float = 0.9      # 给 KV cache 用的显存比例
    num_kvcache_blocks: int = -1             # KV block 总数；-1 表示运行时按显存测出（TODO）
    enable_prefix_cache: bool = True         # 是否开启前缀缓存（A/B 实验用，关掉则每次全量 prefill）

    # ---- 调度 ----
    max_num_seqs: int = 256                  # 同时最多多少个序列在 batch
    # Qwen3.5 线性注意力的 state 行数上限（0 = 跟随 max_num_seqs）。
    # 每行每层约 (num_v_heads*k_head_dim*v_head_dim + conv_dim*(K-1)) * 2B，
    # 32头/128/128 × 36 个线性层下【每行约 37 MiB】—— 256 行就是 9.4 GiB。
    # 这块显存是从 KV 池预算里扣的（见 ModelRunner.allocate_kv_cache），
    # 显存紧张时调小这个值，会连带把 max_num_seqs 一起夹紧（并发上限必须 <= 行数）。
    max_linear_state_seqs: int = 0
    max_num_batched_tokens: int = 32768      # 一个 prefill 批最多多少 token（token 预算）
    max_model_len: int = 4096                # 单序列最大长度（prompt + output）

    # LAPS: 按原始 prompt 长度分短/长队列，默认保持现有调度。
    enable_laps_scheduler: bool = False
    laps_length_threshold: int = 256

    # ---- 执行 ----
    eos: int = -1                            # eos token id（运行时从 tokenizer 填）
    device: str = "cuda"                     # 单卡设备；无 GPU 时可设 "cpu" 跑通逻辑
    # 计算 dtype，None -> bfloat16。设成 torch.float32 可全程 fp32 跑，
    # 这是对齐 HF 时区分"bf16 累积舍入"和"真 bug"的判据（KV 池/state buffer 一起跟着变）。
    dtype: object | None = None

    # ---- 张量并行(TP) ----
    tensor_parallel_size: int = 1            # 用几张卡切模型；1=单卡（退化回原 v3 行为）

    # ---- 投机解码 ----
    # 是否建 Qwen3.5 自带的 MTP 头（自产候选，不需要外挂 draft 模型）。
    # ★ 默认 False：MTP 头是一整层 256 专家 MoE（2.5B 参数 / bf16 5 GiB），
    #   不做投机解码时白占显存；且 checkpoint 里没有 mtp.* 权重时 loader 断言会报错。
    #   SpecLLMEngine 在 spec_config.method == "mtp" 时把它置 True。
    with_mtp: bool = False

    def __post_init__(self):
        # TODO：
        #   - assert 模型路径存在
        #   - 用 transformers.AutoConfig.from_pretrained(self.model) 读出 hf_config
        #   - 据 hf_config 校正 max_model_len（不超过模型的 max_position_embeddings）
        #   - 校验 block_size 合法（> 0）
        if type(self.laps_length_threshold) is not int or self.laps_length_threshold <= 0:
            raise ValueError("laps_length_threshold 必须是正整数")
        assert os.path.isdir(self.model), f"模型目录不存在: {self.model}"
        assert self.block_size > 0, f"block_size 必须 > 0，当前 {self.block_size}"

        # 从模型目录的 config.json 读出 HF 配置（含 hidden_size / num_hidden_layers /
        # num_attention_heads / num_key_value_heads / head_dim / rope_theta /
        # rms_norm_eps / vocab_size / max_position_embeddings / tie_word_embeddings 等）
        hf = AutoConfig.from_pretrained(self.model)

        # ★ 多模态模型（Qwen3.5 是 Qwen3_5ForConditionalGeneration）把 LLM 字段放在
        #   text_config 子对象里，顶层只有 vision_config / image_token_id 之类。
        #   直接读顶层的 hidden_size / num_hidden_layers / layer_types 会 AttributeError。
        #   所以这里解包成语言塔的 config —— 全项目只建语言塔，不需要视觉部分。
        #
        #   model_type 要从顶层取：ModelRunner 用它选 Qwen3 还是 Qwen3.5，而 text_config
        #   的 model_type 可能是 "qwen3_5_text" 之类的变体，也可能干脆没有。先存好。
        top_model_type = getattr(hf, "model_type", None)
        text_config = getattr(hf, "text_config", None)
        if text_config is not None:
            self.hf_config = text_config
            # 保留顶层判断用的信息（子 config 里可能没有或不一致）
            if top_model_type and "qwen3_5" not in str(getattr(text_config, "model_type", "")):
                self.hf_config.model_type = top_model_type
            print(f"[nanovllm] 检测到多模态 config（顶层 model_type={top_model_type}），"
                  f"已解包 text_config 作为语言塔配置")
        else:
            self.hf_config = hf

        # transformers 5.x 把 rope_theta 挪进了 rope_parameters 字典，顶层属性没了。
        # qwen3.py 仍读 config.rope_theta，这里做兼容回填（4.x 有顶层属性则跳过）。
        if not hasattr(self.hf_config, "rope_theta") or getattr(self.hf_config, "rope_theta", None) is None:
            rope_params = getattr(self.hf_config, "rope_parameters", None) or {}
            if "rope_theta" in rope_params:
                self.hf_config.rope_theta = rope_params["rope_theta"]

        # 单序列最大长度不能超过模型本身支持的位置上限
        max_pos = getattr(self.hf_config, "max_position_embeddings", self.max_model_len)
        self.max_model_len = min(self.max_model_len, max_pos)
