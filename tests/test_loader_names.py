"""loader 的权重名匹配回归测试 —— stub 掉 torch/safetensors，不需要 GPU/依赖。

    python tests/test_loader_names.py

为什么值得留着：这里锁住的是两个真实踩过的坑，改 loader 时极易复发。
  1. MoE 专家权重 `mlp.experts.5.gate_proj.weight` 必须能命中合并映射。
     用"`mlp.gate_proj` 前缀限定"的写法会漏掉它（中间隔了 `experts.5.`），
     256 个专家的 gate/up 会被整体静默跳过。
  2. MoE router `mlp.gate.weight` 不能被误当 gate_up_proj 的一段。
两条都属"能跑完、输出通顺、但权重是错的"，端到端测不出来，只能在名字层面锁。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys, types

# --- stub torch / safetensors，只为能 import loader ---
torch = types.ModuleType("torch"); torch.nn = types.ModuleType("torch.nn")
torch.nn.Module = type("Module", (), {}); torch.nn.Parameter = type("Parameter", (), {})
torch.Tensor = type("Tensor", (), {})
sys.modules["torch"] = torch; sys.modules["torch.nn"] = torch.nn
st = types.ModuleType("safetensors"); st.safe_open = lambda *a, **k: None
sys.modules["safetensors"] = st

# 直接按路径加载 loader.py —— 走 nanovllm 包会触发 __init__ 里的 transformers import
import importlib.util, os
_spec = importlib.util.spec_from_file_location(
    "_ld", os.path.join(str(_PROJECT_ROOT), "nanovllm", "utils", "loader.py"))
_ld = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_ld)
_rewrite_name = _ld._rewrite_name
_split_param_name = _ld._split_param_name
M = _ld.PACKED_MODULES_MAPPING_QWEN35

FUSED = _ld.FUSED_EXPERT_NAMES

def resolve(hf_name, load_mtp=True):
    """复刻 load_model 的解析：返回 (目标参数名, shard_id) 或 ('SKIP'/'SAME'/'FUSED', ...)

    load_mtp 默认 True —— 大部分用例要验的是"名字解析对不对"，
    MTP 头开关本身另有专门用例（见 CASES 末尾）。
    """
    name = _rewrite_name(hf_name, load_mtp=load_mtp)
    if name is None:
        return ("SKIP", None)
    prefix, module_name, suffix = _split_param_name(name)
    # 分支 0：融合 3D 专家（真实发布的 MoE checkpoint）。
    # 融合名没有 .weight 后缀 -> rsplit 把 `experts` 切进 module_name、融合张量名切进 suffix。
    if module_name == "experts" and suffix in FUSED:
        return ("FUSED", f"{prefix}.experts.{{e}}.{FUSED[suffix]}.weight")
    entry = M.get(module_name) if suffix in ("weight", "bias") else None
    if entry is None:
        return ("SAME", name)
    packed, shard = entry
    return (f"{prefix}.{packed}.{suffix}" if prefix else f"{packed}.{suffix}", shard)

CASES = [
    # (HF 权重名, 期望结果)
    # --- 全注意力层：q/k/v 走合并 ---
    ("model.language_model.layers.3.self_attn.q_proj.weight",
     ("model.layers.3.self_attn.qkv_proj.weight", "q")),
    ("model.language_model.layers.3.self_attn.k_proj.weight",
     ("model.layers.3.self_attn.qkv_proj.weight", "k")),
    ("model.language_model.layers.3.self_attn.o_proj.weight",
     ("SAME", "model.layers.3.self_attn.o_proj.weight")),
    ("model.language_model.layers.3.self_attn.q_norm.weight",
     ("SAME", "model.layers.3.self_attn.q_norm.weight")),
    # --- ★ MoE 专家：原文档建议的 "mlp.gate_proj" 前缀限定会漏掉这一条 ---
    ("model.language_model.layers.0.mlp.experts.5.gate_proj.weight",
     ("model.layers.0.mlp.experts.5.gate_up_proj.weight", 0)),
    ("model.language_model.layers.0.mlp.experts.5.up_proj.weight",
     ("model.layers.0.mlp.experts.5.gate_up_proj.weight", 1)),
    ("model.language_model.layers.0.mlp.experts.5.down_proj.weight",
     ("SAME", "model.layers.0.mlp.experts.5.down_proj.weight")),
    # --- ★ MoE router：模块名 gate，不能被误当 gate_up 的一段 ---
    ("model.language_model.layers.0.mlp.gate.weight",
     ("SAME", "model.layers.0.mlp.gate.weight")),
    # --- shared expert：单复数重写 + gate/up 合并 ---
    ("model.language_model.layers.0.mlp.shared_experts.gate_proj.weight",
     ("model.layers.0.mlp.shared_expert.gate_up_proj.weight", 0)),
    ("model.language_model.layers.0.mlp.shared_expert_gate.weight",
     ("SAME", "model.layers.0.mlp.shared_expert_gate.weight")),
    # --- 线性注意力层（GDN）：全部同名。Qwen3.5 是四个独立投影 ---
    ("model.language_model.layers.1.linear_attn.in_proj_qkv.weight",
     ("SAME", "model.layers.1.linear_attn.in_proj_qkv.weight")),
    ("model.language_model.layers.1.linear_attn.in_proj_z.weight",
     ("SAME", "model.layers.1.linear_attn.in_proj_z.weight")),
    ("model.language_model.layers.1.linear_attn.in_proj_b.weight",
     ("SAME", "model.layers.1.linear_attn.in_proj_b.weight")),
    ("model.language_model.layers.1.linear_attn.in_proj_a.weight",
     ("SAME", "model.layers.1.linear_attn.in_proj_a.weight")),
    ("model.language_model.layers.1.linear_attn.conv1d.weight",
     ("SAME", "model.layers.1.linear_attn.conv1d.weight")),
    # ★ A_log / dt_bias 的 suffix 不是 weight/bias，不能误入合并分支
    ("model.language_model.layers.1.linear_attn.A_log",
     ("SAME", "model.layers.1.linear_attn.A_log")),
    ("model.language_model.layers.1.linear_attn.dt_bias",
     ("SAME", "model.layers.1.linear_attn.dt_bias")),
    # --- 视觉塔：跳过 ---
    ("model.visual.blocks.0.attn.qkv.weight", ("SKIP", None)),
    ("visual.patch_embed.proj.weight", ("SKIP", None)),
    # --- ★ 融合 3D 专家（真实发布的 Qwen3.5-MoE 主干用这个布局）---
    # 注意名字末尾【没有 .weight】—— 是裸 nn.Parameter。修 loader 前这两条会静默进 skipped，
    # 同时模型侧全部专家参数进 missing。
    ("model.language_model.layers.47.mlp.experts.gate_up_proj",
     ("FUSED", "model.layers.47.mlp.experts.{e}.gate_up_proj.weight")),
    ("model.language_model.layers.47.mlp.experts.down_proj",
     ("FUSED", "model.layers.47.mlp.experts.{e}.down_proj.weight")),
    # --- ★ 两种布局必须能共存：MTP 头是逐专家存的，不能误入融合分支 ---
    # 前缀是 `mtp.layers.0.mlp.experts.5`，不以 `.experts` 结尾 -> 走正常合并映射
    ("mtp.layers.0.mlp.experts.5.gate_proj.weight",
     ("mtp.layers.0.mlp.experts.5.gate_up_proj.weight", 0)),
    ("mtp.layers.0.mlp.experts.5.down_proj.weight",
     ("SAME", "mtp.layers.0.mlp.experts.5.down_proj.weight")),
    # ★ 逐专家的 down_proj 前缀以 `.experts.5` 结尾而非 `.experts`，判据不会误命中
    ("model.language_model.layers.0.mlp.experts.5.up_proj.weight",
     ("model.layers.0.mlp.experts.5.gate_up_proj.weight", 1)),
    # --- 非多模态命名（Qwen3 老路径）也要照常工作 ---
    ("model.layers.2.mlp.gate_proj.weight",
     ("model.layers.2.mlp.gate_up_proj.weight", 0)),
    ("lm_head.weight", ("SAME", "lm_head.weight")),
    ("model.embed_tokens.weight", ("SAME", "model.embed_tokens.weight")),
    ("model.norm.weight", ("SAME", "model.norm.weight")),
    # --- MTP 头的其余权重（load_mtp=True 下都走同名，属性名照 checkpoint 起）---
    ("mtp.fc.weight", ("SAME", "mtp.fc.weight")),
    ("mtp.pre_fc_norm_hidden.weight", ("SAME", "mtp.pre_fc_norm_hidden.weight")),
    ("mtp.pre_fc_norm_embedding.weight", ("SAME", "mtp.pre_fc_norm_embedding.weight")),
    ("mtp.norm.weight", ("SAME", "mtp.norm.weight")),
    ("mtp.layers.0.self_attn.q_proj.weight",
     ("mtp.layers.0.self_attn.qkv_proj.weight", "q")),
    ("mtp.layers.0.mlp.gate.weight", ("SAME", "mtp.layers.0.mlp.gate.weight")),
]

# load_mtp 开关：同一个名字在两种模式下的结果必须不同。
# ★ 这两条锁的是"建了模型但没加载 / 加载了但没建"这类接线错误的第一道防线。
MTP_SWITCH_CASES = [
    # (HF 权重名, load_mtp, 期望)
    ("mtp.fc.weight", False, ("SKIP", None)),
    ("mtp.fc.weight", True, ("SAME", "mtp.fc.weight")),
    # checkpoint 若把 MTP 写成 model.mtp.*，load_mtp=True 时要削掉 model. 前缀
    ("model.mtp.fc.weight", True, ("SAME", "mtp.fc.weight")),
    ("model.mtp.fc.weight", False, ("SKIP", None)),
]

fails = 0
for hf_name, expected in CASES:
    got = resolve(hf_name)
    if got != expected:
        fails += 1
        print(f"FAIL {hf_name}\n  期望 {expected}\n  实际 {got}")

for hf_name, load_mtp, expected in MTP_SWITCH_CASES:
    got = resolve(hf_name, load_mtp=load_mtp)
    if got != expected:
        fails += 1
        print(f"FAIL {hf_name} (load_mtp={load_mtp})\n  期望 {expected}\n  实际 {got}")

total = len(CASES) + len(MTP_SWITCH_CASES)
print(f"\n{total - fails}/{total} 通过")
sys.exit(1 if fails else 0)
