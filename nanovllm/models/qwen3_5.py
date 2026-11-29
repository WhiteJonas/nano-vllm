"""Qwen3.5 模型 —— v3 单卡版：在 Qwen3 基础上加三处结构改动，组成混合栈。

相比 nanovllm/models/qwen3.py 的三个差异（其余复用同名 layers）：
  1. 混合注意力栈：按 config.layer_types（每层 "linear_attention" / "full_attention"）
     决定这一层建 GatedDeltaNet（线性）还是 Qwen35Attention（全注意力）。
     默认每 full_attention_interval(=4) 层放一个全注意力，其余是线性注意力。
  2. Gated Attention：全注意力层在输出上多一个 sigmoid 门控分支（o = o * sigmoid(gate)）。
  3. partial RoPE：只旋转 head_dim 的前 partial_rotary_factor(=0.25) 维；
     且 MoE 版把 dense MLP 换成稀疏 MoE（按 decoder_sparse_step / mlp_only_layers 判断）。

关键 config 字段（以目标模型 config.json 为准，命名可能微调）：
  hidden_size, num_attention_heads=16, num_key_value_heads=4, head_dim=256,
  num_hidden_layers, rms_norm_eps, rope_theta, vocab_size, max_position_embeddings,
  layer_types(list) / full_attention_interval=4, partial_rotary_factor=0.25,
  linear_*(见 gated_deltanet.py), MoE: num_experts / num_experts_per_tok /
  moe_intermediate_size / decoder_sparse_step / mlp_only_layers。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from nanovllm.layers.linear import (
    QKVParallelLinear, RowParallelLinear, MergedColumnParallelLinear, ColumnParallelLinear,
)
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.embed_head import Embedding, LMHead
from nanovllm.layers.gated_deltanet import GatedDeltaNet
from nanovllm.layers.moe import Qwen3MoeSparseMLP
from nanovllm.utils.parallel import get_world_size


# ────────────────────────── 差异 2：Gated 全注意力 ──────────────────────────

#: 门控来源。True = 融进 q_proj（Qwen3-Next / Qwen3.5 的做法，默认）；
#: False = 从 hidden 单独投影出一个 attn_gate。
#:
#: ★ 这个开关是给"拿到真 checkpoint 后发现猜错了"留的一行退路。判据很简单：
#:   看 checkpoint 里 `model.layers.<全注意力层号>.self_attn.q_proj.weight` 的第 0 维。
#:     == num_attention_heads * head_dim * 2  -> 融合式，保持 True
#:     == num_attention_heads * head_dim      -> 独立式，改成 False
#:   （独立式下 checkpoint 里应另有一个 gate 权重，把它的模块名填进 ATTN_GATE_HF_NAME。）
GATE_FUSED_IN_QKV = True

#: 独立式时，HF checkpoint 里注意力门控的模块名。**刻意不叫 gate_proj** ——
#: 那个名字被 MLP/MoE 的 gate_proj 占了（见 loader.PACKED_MODULES_MAPPING），
#: 撞上会被当成 gate_up_proj 的一段拼进去。
ATTN_GATE_HF_NAME = "attn_gate"


class Qwen35Attention(nn.Module):
    """Qwen3 全注意力 + 输出门控（Gated Attention）+ partial RoPE。

    与 qwen3.py 的 Qwen3Attention 相比：
      - 输出门控：o = o * sigmoid(gate)，作用在 attn 输出上、**o_proj 之前**。
      - rotary 只旋转前 rotary_dim = int(head_dim * partial_rotary_factor) 维。
    q_norm / k_norm 沿用 Qwen3（只作用在 q 上，**不作用在 gate 上**）。

    ★ 门控的权重布局（GATE_FUSED_IN_QKV=True 时）：
      q_proj 的输出宽度是 2 倍 —— 每个 head 占 head_dim*2，前半 q、后半 gate。
      checkpoint 里没有独立的 gate 权重。所以必须**先分 head 再 chunk**：
          q.view(-1, num_heads, head_dim*2).chunk(2, dim=-1)
      直接在扁平维上 chunk 会把"前一半 head 的全部"当成 q —— gate 与 head 是交错的，
      切错了不报错，是静默算错。
    """

    def __init__(self, config):
        super().__init__()
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = getattr(config, "head_dim", hidden_size // num_heads)
        rms_norm_eps = config.rms_norm_eps

        tp = get_world_size()
        self.num_heads = num_heads // tp
        self.num_kv_heads = num_kv_heads // tp
        self.head_dim = head_dim
        self.gate_fused = GATE_FUSED_IN_QKV

        # 融合式：q 段每 head 宽 head_dim*2（q | gate）；独立式：照常 head_dim。
        q_head_dim = head_dim * 2 if self.gate_fused else head_dim
        # attention_bias 是 config 项（Qwen3.5 默认 False，但可配）。硬编码 False 的话，
        # 带 bias 的 checkpoint 里那些 bias 会静默落进 loader 的 skipped 列表。
        attn_bias = getattr(config, "attention_bias", False)
        self.qkv_proj = QKVParallelLinear(hidden_size, head_dim, num_heads, num_kv_heads,
                                          attn_bias, q_head_dim=q_head_dim)
        self.o_proj = RowParallelLinear(num_heads * head_dim, hidden_size, bias=attn_bias)
        self.q_norm = RMSNorm(head_dim, rms_norm_eps, residual_weight=True)
        self.k_norm = RMSNorm(head_dim, rms_norm_eps, residual_weight=True)

        if not self.gate_fused:
            # 独立式：按输出维切（和 attn 输出的切法对齐），不能用 ReplicatedLinear ——
            # 否则 tp>1 时 gate 是全宽、o 是 1/tp 宽，形状对不上。
            setattr(self, ATTN_GATE_HF_NAME,
                    ColumnParallelLinear(hidden_size, num_heads * head_dim, bias=False))

        # partial RoPE：只旋转前 25%（其余维度在 RotaryEmbedding 里作 *_pass 原样透传）
        partial = getattr(config, "partial_rotary_factor", 1.0)
        rotary_dim = int(head_dim * partial)
        self.rotary_emb = RotaryEmbedding(head_dim, rotary_dim,
                                          config.max_position_embeddings, config.rope_theta)

        scale = head_dim ** -0.5
        self.attn = Attention(self.num_heads, head_dim, scale, self.num_kv_heads)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q_size = self.num_heads * self.head_dim * (2 if self.gate_fused else 1)
        kv_size = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

        if self.gate_fused:
            # ★ 先分 head 再 chunk —— 顺序反了就切错（gate 与 head 交错）
            q = q.view(-1, self.num_heads, self.head_dim * 2)
            q, gate = q.chunk(2, dim=-1)          # 各 [T, num_heads, head_dim]
        else:
            q = q.view(-1, self.num_heads, self.head_dim)
            gate = getattr(self, ATTN_GATE_HF_NAME)(hidden_states)
            gate = gate.view(-1, self.num_heads, self.head_dim)

        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        # q_norm 只作用在 q 上，gate 不过 norm
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)  # [T, num_heads*head_dim]

        # 门控作用在 attn 输出上、o_proj 之前。gate 升 fp32 算 sigmoid 再降回：
        # bf16 的 sigmoid 在饱和区精度很差，而门控值会被逐 token 乘进残差流。
        gate = torch.sigmoid(gate.float()).to(o.dtype).view(-1, self.num_heads * self.head_dim)
        return self.o_proj(o * gate)


# ────────────────────────── 差异 3：MLP（dense 或 MoE） ──────────────────────

class Qwen35MLP(nn.Module):
    """dense SwiGLU（与 qwen3.py 的 Qwen3MLP 相同），MoE 层不用这个。"""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size, intermediate_size])
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size)
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


# ────────────────────────── 差异 1：按 layer_types 组装的解码层 ──────────────

#: 线性注意力层在 decoder layer 上的属性名，必须与 HF checkpoint 的权重名一致。
#: Qwen3-Next 用 `linear_attn`（全注意力层才叫 `self_attn`），Qwen3.5 沿用。
#: 若真 checkpoint 里是 `self_attn`，改这一个字符串即可 —— loader 的覆盖率断言会在
#: 加载时报错并列出对不上的参数名，不会静默跑错。
LINEAR_ATTN_ATTR = "linear_attn"


def _is_full_attention(config, layer_idx: int) -> bool:
    """这一层是否用全注意力。优先读 config.layer_types，否则按 full_attention_interval 推。

    ★ layer_idx 可能【超出主干层数】：MTP 头的层接在主干后面（层号从
      num_hidden_layers 起），而 layer_types 只覆盖主干。直接索引会 IndexError。
      超出范围时一律判成全注意力 —— 真实 checkpoint 里 MTP 层确实是全注意力
      （dump 确认：有 self_attn.q_proj，没有 linear_attn/conv1d/A_log），
      见 qwen3_5_mtp.Qwen35MTP 里那条 assert。
    """
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None:
        if layer_idx >= len(layer_types):
            return True
        return layer_types[layer_idx] == "full_attention"
    interval = getattr(config, "full_attention_interval", 4)
    # 惯例：每 interval 层的最后一层放全注意力（(idx+1) % interval == 0）
    return (layer_idx + 1) % interval == 0


def _is_moe_layer(config, layer_idx: int) -> bool:
    """这一层的 MLP 是否用 MoE。非 MoE 模型恒为 False。"""
    if not hasattr(config, "num_experts"):
        return False
    if layer_idx in set(getattr(config, "mlp_only_layers", []) or []):
        return False
    step = getattr(config, "decoder_sparse_step", 1)
    return (layer_idx + 1) % step == 0


class Qwen35DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        hidden_size = config.hidden_size

        # 差异 1：按层类型二选一。GatedDeltaNet 需要知道自己的层号以取 recurrent state。
        #
        # ★ 属性名必须和 HF checkpoint 对齐，否则 loader 找不到权重：
        #   全注意力层 -> self_attn（同 Qwen3）
        #   线性注意力层 -> linear_attn（Qwen3-Next 的命名，Qwen3.5 沿用）
        #   两类层名字不同，所以 forward 里要按 is_linear 取。若真 checkpoint 里线性层
        #   也叫 self_attn，改 LINEAR_ATTN_ATTR 这一个常量即可（loader 的覆盖率断言
        #   会在加载时就把不匹配报出来，不会静默跑错）。
        if _is_full_attention(config, layer_idx):
            self.self_attn = Qwen35Attention(config)
            self.is_linear = False
        else:
            gdn = GatedDeltaNet(config)
            gdn.layer_idx = layer_idx
            setattr(self, LINEAR_ATTN_ATTR, gdn)
            self.is_linear = True

        # 差异 3：MoE 层 or dense 层
        if _is_moe_layer(config, layer_idx):
            self.mlp = Qwen3MoeSparseMLP(config)
        else:
            self.mlp = Qwen35MLP(hidden_size, config.intermediate_size)

        self.input_layernorm = RMSNorm(hidden_size, config.rms_norm_eps, residual_weight=True)
        self.post_attention_layernorm = RMSNorm(hidden_size, config.rms_norm_eps, residual_weight=True)

        # 两类层的属性名不同（见上），这里只记【名字】。
        # 不能记模块本身 —— nn.Module.__setattr__ 会把它作为第二个子模块再注册一遍，
        # 同一个对象出现在 _modules 的两个 key 下，named_parameters 虽然会去重，
        # 但"哪个名字胜出"取决于注册顺序，loader 的参数名匹配会变得难以推理。
        self._attn_attr = LINEAR_ATTN_ATTR if self.is_linear else "self_attn"

    def forward(self, positions, hidden_states):
        # pre-norm 残差结构与 Qwen3 相同；线性/全注意力/MoE 差异都封在子模块里
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h = getattr(self, self._attn_attr)(positions, h)
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h = self.mlp(h)
        hidden_states = residual + h
        return hidden_states


class Qwen35Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Qwen35DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, residual_weight=True)

        # 混合栈的层类型清单，供引擎侧读取（判断逻辑只在 _is_full_attention 一处，
        # runner 别自己重推一遍，否则以后改规则容易只改一处）。
        #   - linear_layer_ids   -> allocate_linear_state 要给哪些层建 state buffer
        #   - full_attn_layer_ids-> allocate_kv_cache 算每 block 开销时的层数
        self.linear_layer_ids = [i for i, L in enumerate(self.layers) if L.is_linear]
        self.full_attn_layer_ids = [i for i, L in enumerate(self.layers) if not L.is_linear]

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(positions, h)
        return self.norm(h)


class Qwen35ForCausalLM(nn.Module):
    def __init__(self, config, with_mtp: bool = False):
        """with_mtp：是否建 MTP 头（投机解码用）。

        默认 False —— 不做投机解码时不该建它：MTP 头是一整层 256 专家 MoE
        （2.5B 参数 / bf16 5 GiB），白占显存；而且 checkpoint 里没有 mtp.* 权重时
        loader 的覆盖率断言会直接报错。
        """
        super().__init__()
        self.model = Qwen35Model(config)
        # 转发层类型清单：runner 拿到的是 Qwen35ForCausalLM，少一层 .model 更顺手
        self.linear_layer_ids = self.model.linear_layer_ids
        self.full_attn_layer_ids = self.model.full_attn_layer_ids
        self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

        # ── MTP 头（投机解码的 draft）──
        # ★ 它的层号接在主干后面（base_layer_idx = num_hidden_layers），并把自己的
        #   全局层号追加进 full_attn_layer_ids —— 这样 allocate_kv_cache 会多分一个
        #   layer 平面给它，MTP 层就成了"第 13 个全注意力层"，共用主 block_table。
        #   候选被拒时截断 block_table，target 和 MTP 写的 KV 一起被撤，本来就该一起撤。
        self.mtp = None
        if with_mtp:
            from nanovllm.models.qwen3_5_mtp import Qwen35MTP, get_mtp_num_layers
            n_mtp = get_mtp_num_layers(config)
            assert n_mtp > 0, (
                "with_mtp=True 但 config 里没有 mtp_num_hidden_layers / "
                "num_nextn_predict_layers —— 该模型不带 MTP 头，"
                "请改用外挂 draft（nanovllm/spec/draft_runner.py）。"
            )
            self.mtp = Qwen35MTP(config, num_layers=n_mtp)
            # ★ 顺序：MTP 的层号必须排在主干之后，allocate_kv_cache 按这个清单的
            #   【顺序】给 module.k_cache 赋平面（model.modules() 的遍历顺序与
            #   注册顺序一致，mtp 在 lm_head 之后注册，所以排在最后）。
            self.full_attn_layer_ids = (
                self.full_attn_layer_ids + self.mtp.full_attn_layer_ids
            )

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
