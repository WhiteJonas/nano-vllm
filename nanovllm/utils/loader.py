"""权重加载 —— 从 safetensors 加载到模型。

合并层（QKVLinear / MergedColumnLinear）按 shard_id 把 HF 分开的权重拼进合并
参数，其余按同名直接 copy_。处理 tie_word_embeddings（lm_head 与 embed 共享）。
"""

from __future__ import annotations

import os
import glob

import torch
from safetensors import safe_open

# HF 权重名片段 -> (模型内合并参数名, shard_id) 的映射（Qwen3）
PACKED_MODULES_MAPPING = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
    # 注意：Qwen3 的 q/k/v_proj 不带 bias（attention_bias=false），只拼 weight；
    #       但多了 q_norm / k_norm 两个权重（直接同名 copy_，不走合并映射）
}

def load_model(model: torch.nn.Module, path: str) -> None:
    """把 path 下的 safetensors 权重加载进 model（单卡，不分片）。

            找到对应模块，调 module.weight_loader(param, loaded, shard_id)
          * 否则：找到同名 param，有 weight_loader 用之，否则直接 param.data.copy_
            （q_norm / k_norm / input_layernorm 等都走这条）
      - tie_word_embeddings：Qwen3-0.6B 权重里【有】独立 lm_head.weight，可直接加载；
        若按 tie 绑定（lm_head.weight = embed_tokens.weight），则跳过 lm_head 权重即可
    """
    # 名字 -> Parameter / 名字 -> Module 两张表。
    # weight_loader 是 Module 的方法（QKVLinear/ReplicatedLinear...），不是 Parameter 的，
    # 所以要先按参数名定位到它所属的 Module，再调 module.weight_loader(param, ...)。
    params = dict(model.named_parameters())
    modules = dict(model.named_modules())

    def module_of(param_name: str):
        # "model.layers.0.self_attn.qkv_proj.weight" -> module "model.layers.0.self_attn.qkv_proj"
        module_name = param_name.rsplit(".", 1)[0]
        return modules.get(module_name)

    # 遍历该目录下所有 safetensors 分片文件
    for file in glob.glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as f:
            for weight_name in f.keys():
                # 1) 先看这个权重名是否命中合并映射（q_proj / k_proj / gate_proj / ... ）
                for hf_key, (packed_name, shard_id) in PACKED_MODULES_MAPPING.items():
                    if hf_key not in weight_name:
                        continue
                    # 把权重名里的片段换成模型里合并参数的名字，
                    # 如 ...self_attn.q_proj.weight -> ...self_attn.qkv_proj.weight
                    param_name = weight_name.replace(hf_key, packed_name)
                    if param_name not in params:
                        break
                    module = module_of(param_name)
                    # 合并层（QKVLinear / MergedColumnLinear）的 weight_loader 带 shard_id，
                    # 把这一段拼进合并参数的对应区间
                    module.weight_loader(params[param_name], f.get_tensor(weight_name), shard_id)
                    break
                else:
                    # 2) 没命中合并映射：走同名加载
                    #    （q_norm / k_norm / *_layernorm / o_proj / down_proj / embed_tokens 等）
                    if weight_name not in params:
                        # tie 绑定时 lm_head.weight 不在 params 里（与 embed_tokens 共享），跳过
                        continue
                    param = params[weight_name]
                    loaded = f.get_tensor(weight_name)
                    module = module_of(weight_name)
                    # 该 module 有 weight_loader（ReplicatedLinear / Embedding）用之，否则直接 copy
                    loader = getattr(module, "weight_loader", None)
                    if loader is not None:
                        loader(param, loaded)
                    else:
                        param.data.copy_(loaded)
