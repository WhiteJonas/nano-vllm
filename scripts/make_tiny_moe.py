"""造一个极小的随机权重 Qwen3.5-MoE，并**dump 出真实的权重名与形状**。

这一步是 MoE 适配的前置：官方 Qwen3_5MoeExperts 在**模块**里用融合 3D 张量
（gate_up_proj: [num_experts, 2*inter, hidden]），但 **checkpoint 里存成什么样**
是另一件事 —— HF 有些模型是逐专家存、load 时才拼。两种布局对 loader 的要求
完全不同，猜错就是"权重名一个都对不上"。所以先 save_pretrained 一次，看真名字。

只造 8 个专家（真模型是 256），够验结构和数值，不需要装下真模型。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import os
import glob

import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5_moe import Qwen3_5MoeConfig

OUT = os.path.join(str(_PROJECT_ROOT), "tiny_qwen35moe")
os.makedirs(OUT, exist_ok=True)

# 4 层 = 3 线性 + 1 全注意力，保留 3:1 混合栈；专家数缩到 8、top-2
text_kwargs = dict(
    vocab_size=512, hidden_size=128,
    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6,
    tie_word_embeddings=False, attention_bias=False,
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=4,
    partial_rotary_factor=0.25,
    moe_intermediate_size=64, shared_expert_intermediate_size=64,
    num_experts=8, num_experts_per_tok=2,
)
cfg = Qwen3_5MoeConfig(text_config=text_kwargs)
tc = cfg.text_config
print("model_type      :", cfg.model_type)
print("layer_types     :", tc.layer_types)
print("num_experts     :", tc.num_experts, " top_k:", tc.num_experts_per_tok)
print("moe_inter       :", tc.moe_intermediate_size,
      " shared_inter:", getattr(tc, "shared_expert_intermediate_size", None))

torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval()
print("params          : %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

model.save_pretrained(OUT, safe_serialization=True)
cfg.save_pretrained(OUT)
print("saved to", OUT)

# ---- 关键：dump checkpoint 里的真实权重名与形状 ----
from safetensors import safe_open

names = {}
for f in sorted(glob.glob(os.path.join(OUT, "*.safetensors"))):
    with safe_open(f, framework="pt") as sf:
        for k in sf.keys():
            names[k] = tuple(sf.get_slice(k).get_shape())

print("\n=== layer0（线性注意力层 + MoE）的全部权重 ===")
for k in sorted(n for n in names if n.startswith("model.layers.0.")):
    print("   %-58s %s" % (k, names[k]))

print("\n=== layer3（全注意力层 + MoE）的 attn 部分 ===")
for k in sorted(n for n in names if n.startswith("model.layers.3.self_attn")):
    print("   %-58s %s" % (k, names[k]))

print("\n=== 专家权重布局判定 ===")
per_expert = [n for n in names if ".experts." in n and n.split(".experts.")[1][0].isdigit()]
fused = [n for n in names if ".experts." in n and not n.split(".experts.")[1][0].isdigit()]
if fused and not per_expert:
    print("   -> 融合 3D 张量（每层一个 tensor 装全部专家）")
    for k in sorted(fused)[:4]:
        print("      %-55s %s" % (k, names[k]))
elif per_expert:
    print("   -> 逐专家存（每个专家各自的 tensor）")
    for k in sorted(per_expert)[:4]:
        print("      %-55s %s" % (k, names[k]))
else:
    print("   -> 没找到 experts 权重？")

print("\n总权重数 =", len(names))
