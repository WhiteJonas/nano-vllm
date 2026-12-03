"""造一个极小的随机权重 Qwen3.5（dense），供 nano-vllm 对齐 HF 用。
用官方 Qwen3_5Config/Qwen3_5ForConditionalGeneration 建，保证结构/权重名 100% 是官方的。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import torch, os, json
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.qwen3_5 import Qwen3_5Config

OUT = "/path/to/workspace/nvllm35/tiny_qwen35_bench"
os.makedirs(OUT, exist_ok=True)

# 小到能秒跑，但保留 3:1 混合栈（4 层 = 3 线性 + 1 全注意力）
text_kwargs = dict(
    vocab_size=512, hidden_size=128, intermediate_size=256,
    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=32, max_position_embeddings=8192, rms_norm_eps=1e-6,
    tie_word_embeddings=False, attention_bias=False,
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=4,
    partial_rotary_factor=0.25,
)
cfg = Qwen3_5Config(text_config=text_kwargs)
print("model_type:", cfg.model_type)
print("text_config.layer_types:", cfg.text_config.layer_types)
print("text_config.head_dim:", cfg.text_config.head_dim)

torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
model = model.eval()
n = sum(p.numel() for p in model.parameters())
print(f"params: {n/1e6:.2f}M")

model.save_pretrained(OUT, safe_serialization=True)
cfg.save_pretrained(OUT)
print("saved to", OUT)
print("=== 权重名（语言塔前 40 个）===")
from safetensors import safe_open
import glob
names = []
for f in sorted(glob.glob(os.path.join(OUT, "*.safetensors"))):
    with safe_open(f, framework="pt") as sf:
        names += list(sf.keys())
lang = [x for x in names if "visual" not in x]
for x in sorted(lang)[:40]:
    print("  ", x)
print(f"总权重数={len(names)}, 语言塔={len(lang)}, 视觉={len(names)-len(lang)}")
