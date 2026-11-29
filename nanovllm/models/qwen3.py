"""Qwen3 模型 —— v3 单卡版：用 layers/ 组装，不做 Tensor Parallelism 切分。

目标模型：Qwen3-0.6B（/path/to/workspace/models/Qwen3-0.6B）。

Qwen3 与 Qwen2 的结构差异（写 forward 时务必注意，已从真实权重确认）：
  1. QKV 投影【不带 bias】（attention_bias=false）—— QKVLinear(bias=False)
  2. attention 里 Q、K 各多一个 RMSNorm（q_norm / k_norm），作用在 head_dim 维上，
     在 RoPE 之前对每个 head 的向量做归一化。Qwen2 没有这两个。
  3. head_dim 由 config 显式给出（128），≠ hidden_size/num_heads（1024/16=64）。
     所以 q_proj 输出 = num_heads*head_dim = 16*128 = 2048，别用 hidden_size 推。
其余（RMSNorm / GQA / RoPE / SwiGLU / 分页KV）和 Qwen2 一致。

关键 config 字段（Qwen3-0.6B）：
  hidden_size=1024, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
  num_hidden_layers=28, intermediate_size=3072, vocab_size=151936,
  rope_theta=1000000, rms_norm_eps=1e-6, tie_word_embeddings=true
"""

from __future__ import annotations

import torch
import torch.nn as nn
from nanovllm.layers.linear import (
    QKVParallelLinear, RowParallelLinear, MergedColumnParallelLinear,
)
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.embed_head import Embedding, LMHead
from nanovllm.utils.parallel import get_world_size


class Qwen3Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int,
                 head_dim: int, rope_theta: float, max_position: int, rms_norm_eps: float):
        super().__init__()
        # TODO（单卡，不切 head）：
        #   - self.num_heads = num_heads；self.num_kv_heads = num_kv_heads；self.head_dim = head_dim
        #   - self.qkv_proj = QKVLinear(hidden_size, head_dim, num_heads, num_kv_heads, bias=False)
        #     ★ Qwen3 不带 bias，和 Qwen2 不同
        #   - self.o_proj = ReplicatedLinear(num_heads*head_dim, hidden_size, bias=False)
        #   - ★ Qwen3 专属：self.q_norm = RMSNorm(head_dim, eps); self.k_norm = RMSNorm(head_dim, eps)
        #   - self.rotary_emb = RotaryEmbedding(head_dim, head_dim, max_position, rope_theta)
        #   - scale = head_dim ** -0.5
        #   - self.attn = Attention(num_heads, head_dim, scale, num_kv_heads)
        tp = get_world_size()
        self.num_heads = num_heads // tp
        self.num_kv_heads = num_kv_heads // tp
        self.head_dim = head_dim
        self.qkv_proj = QKVParallelLinear(hidden_size, head_dim, num_heads,
                 num_kv_heads, False)
        self.o_proj = RowParallelLinear(num_heads * head_dim, hidden_size, bias=False)

        scale = head_dim ** -0.5
        self.rotary_emb = RotaryEmbedding(head_dim, head_dim, max_position, rope_theta)
        self.q_norm = RMSNorm(head_dim, rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, rms_norm_eps)
        self.attn = Attention(self.num_heads, head_dim, scale, self.num_kv_heads)


    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        # TODO:
        #   qkv = qkv_proj(h) -> split q/k/v
        #   q = q.view(-1, num_heads, head_dim); k = k.view(-1, num_kv_heads, head_dim); v 同理
        #   ★ Qwen3 专属：q = q_norm(q); k = k_norm(k)  （对最后一维 head_dim 做 RMSNorm）
        #   q, k = rotary_emb(positions, q, k)
        #   o = attn(q, k, v)  -> o_proj(o)
        qkv = self.qkv_proj(hidden_states)
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k =self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        o = self.o_proj(o)
        return o


class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        # TODO：
        #   - self.gate_up_proj = MergedColumnLinear(hidden_size, [intermediate, intermediate])
        #   - self.down_proj = ReplicatedLinear(intermediate, hidden_size)
        #   - self.act_fn = SiluAndMul()
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size, intermediate_size])
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size)
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: down_proj(act_fn(gate_up_proj(x)))
        x = self.gate_up_proj(x)
        x = self.act_fn(x)
        x = self.down_proj(x)
        return x

class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = config.hidden_size
        head_dim = getattr(config, "head_dim", hidden_size // config.num_attention_heads)
        self.self_attn = Qwen3Attention(
            hidden_size=hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            rope_theta=config.rope_theta,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.mlp = Qwen3MLP(hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, config.rms_norm_eps)

    def forward(self, positions, hidden_states):
        # ---- 注意力子块（pre-norm 残差）----
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h = self.self_attn(positions, h)
        hidden_states = residual + h
        # ---- MLP 子块 ----
        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h = self.mlp(h)
        hidden_states = residual + h
        return hidden_states


class Qwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(positions, h)
        return self.norm(h)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        # Qwen3-0.6B tie_word_embeddings=true：lm_head 与 embedding 共享权重
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # 返回 hidden_states；采样前在 runner 里取最后位置过 compute_logits
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
