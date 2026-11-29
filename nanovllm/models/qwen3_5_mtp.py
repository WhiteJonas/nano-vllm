"""Qwen3.5 的 MTP（Multi-Token Prediction）头 —— 自带的 draft 模型，投机解码用。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
方法：MTP 头是【一层 decoder layer】，站在主模型的肩膀上多看一步。

    h_i (主模型 48 层 + final norm 的输出，它已经预测了 t_{i+1})  ─┐
                                                                  ├─ concat -> fc
    emb(t_{i+1})  (下一个 token 的 embedding)                     ─┘
                                                                     |
                                    decoder layer -> norm -> lm_head -> t_{i+2}

参数量 2.5B（一整层 256 专家 MoE），但**激活量**只有 ~164M ≈ 主干一层
（top-8 路由 75M + shared 9M + attn 79M）。所以 draft 一步 ≈ 主干前向的 1/48，
这是它便宜的来源，也是"不需要独立 draft 模型"的意思。

★ draft γ 步靠【自递归】—— 这是 MTP 与外挂 draft 的根本差异：

    步 1: (h_{L-1} 来自 target,      emb(t_L))  -> c_0
    步 2: (h'_L    来自 MTP 自己,    emb(c_0))  -> c_1
    步 3: (h'_{L+1} 来自 MTP 自己,   emb(c_1))  -> c_2

MTP 头训练时的输入分布是【主模型的特征】，从第 2 步起喂的是【它自己的特征】，
属 off-distribution -> 接受率随位置衰减，而且是加速衰减不是线性。
这解释了社区实测"num_speculative_tokens=1 往往最优"（见 SPEC_DECODE_TASKS.md §7）。

对比外挂 draft：小模型自己是完整自回归模型，每步都在自己分布内，对 γ 更平缓。
MTP 的优势是【第 1 步准得多】（用了 target 的特征），劣势是【后续步衰减快】。
这个 trade-off 值得实测出来当对照数据。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

权重布局（来自真实 checkpoint dump，不是推断）：

    mtp.pre_fc_norm_embedding.weight   [3072]          Qwen3_5RMSNorm (1+w)
    mtp.pre_fc_norm_hidden.weight      [3072]          Qwen3_5RMSNorm (1+w)
    mtp.fc.weight                      [3072, 6144]    6144 = 2 * hidden
    mtp.layers.0.*                     一个完整 decoder layer（全注意力 + 256 专家 MoE）
    mtp.norm.weight                    [3072]          Qwen3_5RMSNorm (1+w)
                                       复用主干 lm_head，MTP 头【没有】自己的

★ MTP 头里的专家是【逐专家 2D】（mtp.layers.0.mlp.experts.5.gate_proj.weight），
  而主干是【融合 3D】（experts.gate_up_proj [256, 2048, 3072]）。同一份 checkpoint
  两种布局并存，loader.py 的分支 0 特意保住了逐专家这条路径 —— 所以本文件的属性名
  照 checkpoint 起，loader 一行都不用改。

★ 两个坑（都会导致"输出完全正确但接受率趋近 0"，不是静默错误但会白排查很久）：
  1) fc 的 concat 顺序是 [norm(emb); norm(h)]，embedding 在前
     （对齐 vllm/model_executor/models/qwen3_5_mtp.py:122-128，与 DeepSeek 的 eh_proj 同序）
  2) input_ids 相对 hidden_states 【错开一位】—— 位置 i 配 input_ids[i+1]。
     错位由【调用方】做，不在本模块内部（vLLM 也是这样分工的）。

★ 第三个坑（这个是真静默）：本项目 RMSNorm.forward 的第二个位置参数是 `gate`
  不是 `residual`。照 vLLM 那句 `self.norm(hidden_states, residual)` 抄会把
  residual 当门控用 —— 输出通顺、数值全错。本文件用显式残差风格（同
  Qwen35DecoderLayer），不引二元组。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import ReplicatedLinear
from nanovllm.models.qwen3_5 import Qwen35DecoderLayer


#: MTP 头在 checkpoint 里的顶层前缀。改这个常量即可适配命名变体。
MTP_PREFIX = "mtp"


def get_mtp_num_layers(hf_config) -> int:
    """从 config 读 MTP 头的层数（0 = 该 checkpoint 没有 MTP 头）。

    真实 Qwen3.5 config.json 里是 `mtp_num_hidden_layers: 1`。
    Qwen3-Next / DeepSeek 系用 `num_nextn_predict_layers`，一并认。

    ★ config 声明了不代表 checkpoint 里【有】权重 —— 见 Qwen35MTP.__init__ 的注释。
    """
    for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
        n = getattr(hf_config, key, None)
        if n:
            return int(n)
    return 0


def _pick_full_attn_layer_idx(config, num_layers: int) -> int:
    """给 MTP 层挑一个【不与主干冲突、且会被判成全注意力】的起始层号。

    ★ 为什么不能简单用 num_hidden_layers：Qwen35DecoderLayer 按
      `(layer_idx + 1) % full_attention_interval == 0` 判层类型。真实 Qwen3.5 是
      48 层 / interval 4 -> 直接用 48 会算出 (48+1)%4 = 1 != 0 -> **判成线性注意力层**。
      后果是 GatedDeltaNet 去 linear_state 里抢一行（可能是主干某层的 state buffer），
      静默算错。dump 已确认真实 checkpoint 里 MTP 层是全注意力。

    做法：从 num_hidden_layers 起往上找第一个满足 (idx+1)%interval==0 的层号，
    并保证连续 num_layers 个都满足（num_layers>1 时 interval 必须为 1，
    否则无解 —— 那种情况下报错让人显式指定）。

    ★ config 用 layer_types（真实 Qwen3.5 就是这种）时，判层类型走的是
      `layer_types[idx]` 而不是 interval 取模。此时超出主干范围的层号
      一律被判成全注意力（见 qwen3_5._is_full_attention），所以直接接在
      num_hidden_layers 后面即可 —— 不能再去看 full_attention_interval，
      那个字段在这类 config 里根本不存在，getattr 兜底成 1 反而误导。
    """
    n = config.num_hidden_layers
    if getattr(config, "layer_types", None) is not None:
        return n
    interval = getattr(config, "full_attention_interval", 1) or 1
    if interval <= 1:
        return n     # 每层都是全注意力，随便接

    for base in range(n, n + interval):
        if all((base + i + 1) % interval == 0 for i in range(num_layers)):
            return base
    raise AssertionError(
        f"找不到能让 {num_layers} 个 MTP 层都判成全注意力的连续层号"
        f"（num_hidden_layers={n}, full_attention_interval={interval}）。"
        f"请显式传 base_layer_idx，或检查 MTP 层在该 checkpoint 里到底是什么类型。"
    )


class Qwen35MTP(nn.Module):
    """MTP 头：fc 融合 + N 层 decoder + final norm。

    ★ 不含 lm_head 和 embed_tokens —— 两者都复用主干的（checkpoint 里 MTP 头没有
      自己的 lm_head，dump 已确认）。调用方负责把主干的 embed_tokens / lm_head 传进来
      或在外面调，本模块只做 hidden -> hidden 的变换。

    ★ 为什么 fc 用 ReplicatedLinear 而不是 vLLM 的 ColumnParallelLinear：
      MTP 头带 MoE，而 Qwen3MoeSparseMLP 有 `assert get_world_size() == 1`
      （moe.py:54，未实现 EP）—— MTP 头本来就上不了 TP，按 Column 建只是形式好看。
      真要做 TP 时记得同时改这里和 moe.py。
    """

    def __init__(self, config, num_layers: int = 1, base_layer_idx: int | None = None):
        """
        config:         hf_config（已解包 text_config）
        num_layers:     MTP 头的层数，通常 1
        base_layer_idx: MTP 层在【全局层号】里的起始编号。默认接在主干后面
                        （num_hidden_layers 起）。

        ★ base_layer_idx 的用途：Qwen35DecoderLayer 用 layer_idx 判断自己是
          线性层还是全注意力层、以及 GatedDeltaNet 取 state 的行。MTP 层必须拿到
          一个【不与主干冲突】的层号，否则：
            - 若判成线性层，会去 linear_state 里抢主干某层的 state buffer -> 静默算错
            - 若与主干某全注意力层同号，KV 池的 layer 平面会被占两次
          真实 checkpoint 里 MTP 层是【全注意力】（dump 确认：有 self_attn.q_proj，
          没有 linear_attn/conv1d/A_log），所以下面 assert 住这一点。
        """
        super().__init__()
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps

        # 三个 norm 全是 Qwen3_5RMSNorm -> residual_weight=True（(1+w) 约定，w 零初始化）。
        # 传错成 False 的症状很好认：输出全 0（拿 1+w 的权重喂给 out*w）。
        self.pre_fc_norm_embedding = RMSNorm(hidden_size, eps, residual_weight=True)
        self.pre_fc_norm_hidden = RMSNorm(hidden_size, eps, residual_weight=True)
        self.fc = ReplicatedLinear(hidden_size * 2, hidden_size, bias=False)

        if base_layer_idx is None:
            base_layer_idx = _pick_full_attn_layer_idx(config, num_layers)
        self.base_layer_idx = base_layer_idx
        self.layers = nn.ModuleList(
            Qwen35DecoderLayer(config, base_layer_idx + i) for i in range(num_layers)
        )
        # dump 确认 MTP 层是全注意力（mtp.layers.0.self_attn.q_proj.weight 存在，
        # 且没有 conv1d / A_log / dt_bias）。判错的后果见上面 base_layer_idx 的注释。
        for i, layer in enumerate(self.layers):
            assert not layer.is_linear, (
                f"MTP 层 {i}（全局层号 {base_layer_idx + i}）被判成了线性注意力层，"
                f"但真实 checkpoint 里它是全注意力。检查 base_layer_idx "
                f"（当前 {base_layer_idx}）与 full_attention_interval "
                f"（{getattr(config, 'full_attention_interval', '?')}）—— "
                f"(idx+1) % interval == 0 才是全注意力。"
            )

        self.norm = RMSNorm(hidden_size, eps, residual_weight=True)

        #: 全局层号清单，供 model_runner 给 MTP 层的 KV 分平面用（见 §KV 池那节）
        self.full_attn_layer_ids = [base_layer_idx + i for i in range(num_layers)]

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor,
                inputs_embeds: torch.Tensor) -> torch.Tensor:
        """一步 MTP 前向：融合 (hidden, embedding) -> decoder layer -> norm。

        positions:     [T]           位置编号（与 hidden_states 对齐，不是与 embedding）
        hidden_states: [T, hidden]   上游 hidden state（首步来自 target，后续来自自己）
        inputs_embeds: [T, hidden]   【下一个】token 的 embedding，调用方已错位好

        返回: [T, hidden]  过了 final norm，可直接喂主干的 lm_head

        ★ 调用方必须保证错位：位置 i 的 hidden 配 token t_{i+1} 的 embedding。
          本模块不做错位（对齐 vLLM 的分工），传同 index 进来不会报错、只是接受率归零。

        TODO（核心，你写）：
          1) 两路各自 norm，然后 concat —— 顺序是 [emb; hidden]，embedding 在前：
                 e = self.pre_fc_norm_embedding(inputs_embeds)
                 h = self.pre_fc_norm_hidden(hidden_states)
                 x = self.fc(torch.cat([e, h], dim=-1))
             ★ concat 反了不报错（fc 的输入维照样是 2*hidden），接受率直接归零。
               判据见文件头。

          2) 过 decoder layer（复用 Qwen35DecoderLayer，内部已含 pre-norm 残差）：
                 for layer in self.layers:
                     x = layer(positions, x)

          3) final norm：
                 return self.norm(x)

        ★ 不要在这里调 lm_head —— 主干的 lm_head 由调用方持有。分开的理由是
          draft γ 步里每步都要 logits，而 hidden 还要喂给下一步，两者生命周期不同。
        """
        e = self.pre_fc_norm_embedding(inputs_embeds)
        h = self.pre_fc_norm_hidden(hidden_states)
        x = self.fc(torch.cat([e, h], dim=-1))

        for layer in self.layers:
            x = layer(positions, x)

        o = self.norm(x)
        return o
