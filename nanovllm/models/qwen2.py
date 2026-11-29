"""Qwen2/Qwen2.5 dense model, sharing the paged Qwen execution primitives."""
import torch.nn as nn
from .qwen3 import Qwen3Attention, Qwen3MLP, Qwen3DecoderLayer, Qwen3Model, Qwen3ForCausalLM
from nanovllm.layers.linear import QKVParallelLinear
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.embed_head import Embedding, LMHead


class Qwen2Attention(Qwen3Attention):
    def __init__(self, config):
        dim = config.hidden_size // config.num_attention_heads
        super().__init__(config.hidden_size, config.num_attention_heads,
                         config.num_key_value_heads, dim, config.rope_theta,
                         config.max_position_embeddings, config.rms_norm_eps)
        self.qkv_proj = QKVParallelLinear(config.hidden_size, dim,
                                         config.num_attention_heads,
                                         config.num_key_value_heads, True)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()


class Qwen2DecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.self_attn = Qwen2Attention(config)
        self.mlp = Qwen3MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class Qwen2Model(Qwen3Model):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Qwen2DecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class Qwen2ForCausalLM(Qwen3ForCausalLM):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.model = Qwen2Model(config)
        self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        if getattr(config, 'tie_word_embeddings', False):
            self.lm_head.weight = self.model.embed_tokens.weight
