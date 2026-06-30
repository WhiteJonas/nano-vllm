from __future__ import annotations

import torch

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.loader import load_model
from nanovllm.utils.context import set_context, reset_context

class ModelRunner:
    def __init__(self, config: Config):
        self.config = config
        self.block_size = config.block_size
        self.device = config.device
        if(self.device == "cuda"): torch.cuda.set_device(0)
        self.dtype = torch.bfloat16
        self.model = Qwen3ForCausalLM(config.hf_config).to(self.device, self.dtype)

        load_model(self.model, config.model)
        self.allocate_kv_cache()

    # ---- KV cache 分配（PagedAttention 的物理池）----
    def allocate_kv_cache(self) -> None:
        """按显存预算定 block 数，建每层的 K/V 池，并挂到各 attention 层。

        """
        config = self.config
        hf = config.hf_config

        num_layers = hf.num_hidden_layers
        # TP 下每张卡只存自己那份 kv head
        num_kv_heads = hf.num_key_value_heads
        head_dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
        block_size = config.block_size  # nano-vllm 默认 256（per-block token
        block_bytes = 2 * num_layers * block_size * num_kv_heads * head_dim * self.dtype.itemsize

        if self.device == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            used_bytes = total_bytes - free_bytes
            budget_bytes = total_bytes * config.gpu_memory_utilization - used_bytes
            num_blocks = int(budget_bytes // block_bytes)

        else:
            num_blocks = config.num_kvcache_blocks if config.num_kvcache_blocks > 0 else 256
        config.num_kvcache_blocks = num_blocks

        assert(num_blocks > 0)

        self.kv_cache = torch.zeros(
            num_layers,
            2,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            dtype = self.dtype,
            device = self.device,
        )

        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[layer_id, 0]
                module.v_cache = self.kv_cache[layer_id, 1]
                layer_id += 1

    # ---- 输入准备 ----
    def prepare_prefill(self, seqs: list[Sequence]):
        """组 prefill 输入。

        """

        input_ids = []
        cu_seqlens_q = [0]
        sum = 0
        slot_mapping = []
        positions = []
        block_size = self.config.block_size
        block_tables = []
        context_lens = []

        for seq in seqs:
            input_ids += seq.token_ids[seq.num_cached_tokens:]
            positions += range(seq.num_cached_tokens, len(seq.token_ids))

            sum += len(seq.token_ids) - seq.num_cached_tokens
            cu_seqlens_q.append(sum)

            block_tables.append(seq.block_table)
            context_lens.append(len(seq.token_ids))

            for i in range( seq.num_cached_tokens, len(seq.token_ids) ):
                block_id = seq.block_table[i // block_size]
                offset = i % block_size
                slot_mapping.append(block_id * block_size + offset)

        cu_seqlens_q = torch.tensor(
            cu_seqlens_q,
            device = self.device
        )

        slot_mapping = torch.tensor(
            slot_mapping,
            device=self.device
        )

        set_context(
            is_prefill=True,
            cu_seqlens_q = cu_seqlens_q,
            slot_mapping = slot_mapping,
            block_tables = block_tables,
            context_lens = context_lens,
        )

        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        """组 decode 输入。

        """
        input_ids = []
        block_tables = []
        context_lens = []
        slot_mapping = []
        positions = []
        block_size = self.config.block_size

        for seq in seqs:
            input_ids.append(seq.token_ids[-1])
            positions.append(len(seq.token_ids) - 1)
            block_tables.append(seq.block_table)
            context_lens.append(len(seq.token_ids))

            end_pos = len(seq.token_ids) - 1
            block_id = seq.block_table[end_pos // block_size]
            offset = end_pos % block_size
            slot_mapping.append(block_id * block_size + offset)

        slot_mapping = torch.tensor(
            slot_mapping,
            device=self.device
        )

        set_context(
            is_prefill=False,
            block_tables=block_tables,
            slot_mapping = slot_mapping,
            context_lens=context_lens,
        )

        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]) -> torch.Tensor:
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.sampling_params.temperature)

        temperatures =  torch.tensor(
            temperatures,
            device = self.device
        )
        return temperatures

    # ---- 前向 + 采样 ----
    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """对外主入口：准备输入 -> 前向 -> 采样 -> 返回 token id 列表。
        """

        if(is_prefill):
            input_ids, positions = self.prepare_prefill(seqs)
        else:
            input_ids, positions = self.prepare_decode(seqs)

        input_ids = torch.tensor(
            input_ids,
            device=self.device
        )

        positions = torch.tensor(
            positions,
            device=self.device
        )

        temperatures = self.prepare_sample(seqs)
        hidden = self.model(input_ids, positions)

        if (is_prefill):
            last_indices = []
            sum = 0
            for seq in seqs:
                sum += len(seq.token_ids) - seq.num_cached_tokens
                last_indices.append(sum - 1)

            last_indices = torch.tensor(
                last_indices,
                device=self.device
            )
            last_hidden = hidden[last_indices]

        else:
            last_hidden = hidden

        logits = self.model.compute_logits(last_hidden)

        return self.sample(logits, temperatures)
    @torch.inference_mode()
    def sample(self, logits: torch.Tensor, temperatures: torch.Tensor) -> list[int]:
        temperatures = temperatures.tolist()
        token_ids = []
        for i in range( len(temperatures) ):
            temperature = temperatures[i]
            if(temperature == 0):
                token_ids.append( torch.argmax(logits[i], dim = -1).item())
            else:
                probs = torch.softmax(logits[i] / temperature, dim = -1)
                token_ids.append(torch.multinomial(probs, num_samples=1).item() )

        return token_ids