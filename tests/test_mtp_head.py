"""MTP 头的结构与接线测试 —— 需要 torch（无需 GPU，tiny config 即可）。

    python tests/test_mtp_head.py

分三组，从"不依赖 forward 实现"往上爬。**第 1 组在你填 TODO 之前就能跑**，
它验的是权重名与结构，不碰 forward。

★ 这个文件【验不了 MTP 头产的 token 好不好】—— 那没有"正确"可言（draft 是猜测，
  猜错是正常的，拒绝采样会兜住）。能验的只有"我的实现是否等于它应该是的那个函数"。
  主力判据是 mtp_proposer.offline_acceptance（一次 prefill 量出接受率），
  但它需要【真实权重】—— 随机权重下 agree 天然接近 1/vocab，测不出信息。
  所以本文件只锁结构和不变式，接受率判据要等真权重。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util
import os
import sys
import types

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("SKIP: 本机没有 torch（服务器上跑）")
    sys.exit(0)

_HERE = str(_PROJECT_ROOT)
sys.path.insert(0, _HERE)

fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)
        print(f"FAIL {msg}")


class TinyConfig:
    """最小 Qwen3.5 MoE config —— 4 层主干（3 线性 + 1 全注意力）+ 1 层 MTP。

    ★ full_attention_interval=4 -> (i+1)%4==0 才是全注意力，所以主干层 3 是全注意力，
      MTP 的 base_layer_idx=4 -> (4+1)%4=1 != 0 -> 会被判成【线性层】！
      这正是 Qwen35MTP.__init__ 里那个 assert 要抓的情况 —— 见第 3 组。
    """
    hidden_size = 64
    num_hidden_layers = 4
    num_attention_heads = 4
    num_key_value_heads = 2
    head_dim = 16
    intermediate_size = 128
    rms_norm_eps = 1e-6
    vocab_size = 128
    max_position_embeddings = 512
    rope_theta = 10000.0
    tie_word_embeddings = False
    full_attention_interval = 4
    partial_rotary_factor = 0.25
    attention_bias = False
    mtp_num_hidden_layers = 1
    # MoE 关掉（decoder_sparse_step 很大 -> 没有层是 MoE），避免 tiny 下专家太多
    decoder_sparse_step = 999
    num_experts = 4
    num_experts_per_tok = 2
    moe_intermediate_size = 32
    norm_topk_prob = True
    # 线性注意力（GDN）参数
    linear_num_value_heads = 4
    linear_num_key_heads = 2
    linear_key_head_dim = 16
    linear_value_head_dim = 16
    linear_conv_kernel_dim = 4


cfg = TinyConfig()

from nanovllm.models.qwen3_5_mtp import Qwen35MTP, get_mtp_num_layers

# ══════════════════════════════════════════════════════════════════════════
# 组 1 —— config 读取与层号选择（不碰 forward，填 TODO 前就能跑）
# ══════════════════════════════════════════════════════════════════════════
check(get_mtp_num_layers(cfg) == 1, f"应读出 1 层 MTP，实际 {get_mtp_num_layers(cfg)}")

class NoMTP:
    pass
check(get_mtp_num_layers(NoMTP()) == 0, "没有 MTP 字段时应返回 0")

class NextN:
    num_nextn_predict_layers = 2
check(get_mtp_num_layers(NextN()) == 2, "应认 num_nextn_predict_layers 这个别名")

# ══════════════════════════════════════════════════════════════════════════
# 组 2 —— 结构与权重名（★ 这组锁的是"loader 能不能对上 checkpoint"）
# ══════════════════════════════════════════════════════════════════════════
# base_layer_idx 要选一个能让 (idx+1)%interval==0 的层号，否则 MTP 层被判成线性层。
# 真实 checkpoint：48 层主干、interval=4 -> base=47 时 (47+1)%4==0 ✓ 是全注意力。
# tiny 这里 interval=4、主干 4 层 -> base 必须是 3、7、11...
# ★ 用 base=7（主干之外的第一个满足条件的层号），避免与主干层 3 撞号。
mtp = Qwen35MTP(cfg, num_layers=1, base_layer_idx=7)

names = set(n for n, _ in mtp.named_parameters())
expected_names = {
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "fc.weight",
    "norm.weight",
}
for n in expected_names:
    check(n in names, f"缺少参数 {n}（loader 会因此对不上 checkpoint）")

# fc 的输入维必须是 2*hidden（concat 两路）
check(mtp.fc.weight.shape == (cfg.hidden_size, cfg.hidden_size * 2),
      f"fc.weight 应是 [{cfg.hidden_size}, {cfg.hidden_size*2}]，"
      f"实际 {tuple(mtp.fc.weight.shape)}")

# 三个 norm 都必须是 (1+w) 约定（Qwen3_5RMSNorm），否则拿真权重会输出全 0
for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
    norm = getattr(mtp, name)
    check(norm.residual_weight is True,
          f"{name} 的 residual_weight 应为 True（Qwen3_5RMSNorm 是 (1+w) 约定，"
          f"w 零初始化）—— 传 False 会让输出全 0")
    check(torch.all(norm.weight == 0),
          f"{name} 的 weight 应零初始化（1+w 约定）")

# MTP 层必须是全注意力（真 checkpoint dump 已确认）
check(not mtp.layers[0].is_linear, "MTP 层应是全注意力层")
check(mtp.layers[0]._attn_attr == "self_attn",
      f"MTP 层的 attn 属性名应是 self_attn，实际 {mtp.layers[0]._attn_attr}")
check(mtp.full_attn_layer_ids == [7],
      f"full_attn_layer_ids 应是 [7]，实际 {mtp.full_attn_layer_ids}")

# 不该有自己的 lm_head / embed_tokens（都复用主干的）
check(not any("lm_head" in n for n in names), "MTP 头不该有自己的 lm_head")
check(not any("embed_tokens" in n for n in names), "MTP 头不该有自己的 embed_tokens")

# ══════════════════════════════════════════════════════════════════════════
# 组 3 —— ★ 层号选错时必须【立刻报错】而不是静默算错
# ══════════════════════════════════════════════════════════════════════════
# base=4 时 (4+1)%4 = 1 != 0 -> 被判成线性层 -> GatedDeltaNet 会去抢 linear_state
# 的行（主干某层的 state buffer），属静默算错。assert 必须挡住。
try:
    Qwen35MTP(cfg, num_layers=1, base_layer_idx=4)
    check(False, "base_layer_idx=4 会让 MTP 层被判成线性层，应该 assert 但没有")
except AssertionError as e:
    check("线性注意力" in str(e) or "full_attention_interval" in str(e),
          f"assert 消息应说明层号问题，实际：{e}")

# ★ 默认 base_layer_idx 必须自动挑一个【会被判成全注意力】的层号。
#   朴素做法（直接用 num_hidden_layers）在真实 config 上就是错的：
#   48 层 / interval 4 -> (48+1)%4 = 1 != 0 -> 判成线性层 -> 抢 linear_state 的行。
#   _pick_full_attn_layer_idx 负责往上找到第一个满足条件的。
mtp_auto = Qwen35MTP(cfg, num_layers=1)
check(not mtp_auto.layers[0].is_linear,
      "默认 base_layer_idx 挑出的层号必须判成全注意力层")
check((mtp_auto.base_layer_idx + 1) % cfg.full_attention_interval == 0,
      f"自动挑的层号 {mtp_auto.base_layer_idx} 不满足 (idx+1)%interval==0")
check(mtp_auto.base_layer_idx >= cfg.num_hidden_layers,
      f"自动挑的层号 {mtp_auto.base_layer_idx} 与主干层号冲突"
      f"（应 >= num_hidden_layers={cfg.num_hidden_layers}）")

# 真实配置（48 层 / interval 4）下也要能自动挑对 —— 这条防的是"tiny 过了真模型炸"
class RealShape(TinyConfig):
    num_hidden_layers = 48
    full_attention_interval = 4
real_mtp = Qwen35MTP(RealShape(), num_layers=1)
check(not real_mtp.layers[0].is_linear,
      f"真实层数下自动挑的层号 {real_mtp.base_layer_idx} 被判成线性层了")
check(real_mtp.base_layer_idx == 51,
      f"48 层 / interval 4 应挑出 51（(51+1)%4==0），实际 {real_mtp.base_layer_idx}")

# ══════════════════════════════════════════════════════════════════════════
# 组 4 —— forward 的形状与不变式（★ 依赖你填的 TODO MTP-1，未填会 SKIP）
# ══════════════════════════════════════════════════════════════════════════
T = 5
torch.manual_seed(0)
with torch.no_grad():
    # Inference linear layers use torch.empty; a standalone fixture needs weights.
    for name, param in mtp.named_parameters():
        if param.ndim >= 2:
            param.normal_(mean=0.0, std=0.02)
        elif name.endswith("bias"):
            param.zero_()
positions = torch.arange(T)
hidden = torch.randn(T, cfg.hidden_size)
embeds = torch.randn(T, cfg.hidden_size)

try:
    # forward 需要 Context（decoder layer 里的 attention 要读 ctx）
    from nanovllm.utils.context import set_context, reset_context
    from nanovllm.layers.attention import Attention
    for module in mtp.modules():
        if isinstance(module, Attention):
            shape = (1, T, module.num_kv_heads, module.head_dim)
            module.k_cache = torch.zeros(shape, dtype=hidden.dtype)
            module.v_cache = torch.zeros(shape, dtype=hidden.dtype)
    set_context(is_prefill=True,
                cu_seqlens_q=torch.tensor([0, T]),
                slot_mapping=torch.arange(T),
                block_tables=[[0]],
                context_lens=torch.tensor([T]))
    out = mtp(positions, hidden, embeds)

    check(out.shape == (T, cfg.hidden_size),
          f"forward 输出应是 [{T}, {cfg.hidden_size}]，实际 {tuple(out.shape)}")
    check(torch.isfinite(out).all(), "forward 输出含 nan/inf")

    # ★ concat 顺序的敏感性：交换两路输入，输出必须【不同】。
    #   若相同，说明 fc 没真的用上两路（比如只 concat 了一路、或写成了相加）。
    out_swapped = mtp(positions, embeds, hidden)
    check(not torch.allclose(out, out_swapped, atol=1e-6),
          "交换 hidden/embeds 后输出相同 —— fc 没有真正区分两路输入。"
          "concat 顺序是 [emb; hidden]，见 vllm qwen3_5_mtp.py:122-128")
    reset_context()
except NotImplementedError:
    print("SKIP 组 4：forward 的 TODO MTP-1 还没填")
except Exception as e:
    check(False, f"组 4 抛异常：{type(e).__name__}: {e}")
finally:
    reset_context()

print(f"\n{'FAIL' if fails else 'PASS'}: {len(fails)} 处失败")
if fails:
    print("\n失败详情：")
    for m in fails:
        print(f"  - {m}")
sys.exit(1 if fails else 0)
