"""注意力层 —— v3 降级版：用 torch SDPA 替代 FlashAttention，仍接 PagedAttention 的分页 KV。

两条路径（保留 vLLM 的标准结构）：
  - prefill：变长序列。按 cu_seqlens 把拼平的 batch 切回每条序列，逐条（或构造
    block-diagonal mask 一次性）调 SDPA，causal=True。若前缀缓存命中，K/V 要把
    缓存里的历史块读出来拼到当前 K/V 前面。
  - decode：每序列 1 个 query。按 block_tables 从分页 KV 池里 gather 出每条序列
    的完整历史 K/V，再调 SDPA（query 长度 1，causal 对单 query 无所谓）。
两步都先把当前 K/V 写进分页 KV 池（store_kvcache）。

实现建议：先把 prefill 跑通（最简单：无前缀缓存时，K/V 就是当前这批，按 cu_seqlens
逐条 SDPA）；再做 decode 的分页 gather；前缀缓存命中读历史块最后做。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanovllm.utils.context import get_context


def store_kvcache(key: torch.Tensor, value: torch.Tensor,
                  k_cache: torch.Tensor, v_cache: torch.Tensor,
                  slot_mapping: torch.Tensor) -> None:
    """把当前步算出的 K/V 写进分页 KV 池对应槽位。
        q/k/v 已是投影 + RoPE 后的结果，形状 [num_tokens, num_heads, head_dim]
        （k/v 是 [num_tokens, num_kv_heads, head_dim]）

    TODO（纯 torch 即可，单卡不需要 triton）：
      - k_cache/v_cache 形状约 [num_blocks, block_size, num_kv_heads, head_dim]
        先 view 成 [num_blocks*block_size, num_kv_heads, head_dim]
      - k_flat.index_copy_(0, slot_mapping, key)；value 同理
    slot_mapping[i] = 第 i 个 token 在池中的全局槽位 = block_id*block_size + offset
    """
    num_blocks, block_size, num_kv_heads, head_dim = k_cache.shape

    k_flat = k_cache.view(
        num_blocks * block_size,
        num_kv_heads,
        head_dim,
    )

    v_flat = v_cache.view(
        num_blocks * block_size,
        num_kv_heads,
        head_dim,
    )

    k_flat.index_copy_(0, slot_mapping, key)
    v_flat.index_copy_(0, slot_mapping, value)

def gather_kv_for_decode(k_cache: torch.Tensor, v_cache: torch.Tensor,
                         block_tables: list, context_lens: list):
    """decode 时按 block_tables 从分页池 gather 出每条序列的连续 K/V（padding 成矩形）。
    block_tables 形状： [batch_size, max_num_blocks_per_seq]

    block_tables = torch.tensor([
        [5, 8, -1, -1],
        [2, 9, 10, -1],
        [7, -1, -1, -1],
    ])

    seq0: 逻辑 block 0 -> 物理 block 5
          逻辑 block 1 -> 物理 block 8

    seq1: 逻辑 block 0 -> 物理 block 2
          逻辑 block 1 -> 物理 block 9
          逻辑 block 2 -> 物理 block 10

    seq2: 逻辑 block 0 -> 物理 block 7

    context_lens: 记录 batch 中每条序列当前的有效上下文长度。

    TODO：
      - 对每条序列，按它的 block_table（去掉 padding 的 -1）依序取块，
        拼出长度 = context_len 的 K/V
      - 返回 [batch, max_len, num_kv_heads, head_dim] 的 K/V 和一个 mask
      - 这一步就是 PagedAttention 的"逻辑块表 -> 物理块"映射在做注意力时的体现
    """

    max_len = max(context_lens)
    batch_size = len(block_tables)
    num_kv_heads = k_cache.shape[2]
    head_dim = k_cache.shape[3]

    k_out = k_cache.new_zeros(
        batch_size,
        max_len,
        num_kv_heads,
        head_dim,
    )

    v_out = v_cache.new_zeros(
        batch_size,
        max_len,
        num_kv_heads,
        head_dim,
    )

    block_size = k_cache.shape[1]
    for i in range(batch_size):
        block_table = block_tables[i]
        now_max_len = context_lens[i]
        now_len = 0

        for block_id in block_table:
            if block_id == -1: break

            k_block = k_cache[block_id]
            v_block = v_cache[block_id]
            if now_len + block_size <= now_max_len:
                k_out[i, now_len : now_len + block_size] = k_block[ : block_size]
                v_out[i, now_len : now_len + block_size] = v_block[ : block_size]
                now_len += block_size
            else:
                k_out[i, now_len : now_max_len] = k_block[: now_max_len - now_len]
                v_out[i, now_len : now_max_len] = v_block[: now_max_len - now_len]
                break

     # padding mask：True 表示有效位置（< 该序列 context_len）

    mask = torch.zeros(
        batch_size,
        1,
        1,
        max_len,
        dtype=torch.bool,
        device=k_cache.device,
    )
    for i in range(batch_size):
        now_max_len = context_lens[i]
        mask[i, :, :, :now_max_len] = True

    return k_out, v_out, mask

class Attention(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, scale: float, num_kv_heads: int):
        super().__init__()
        self.num_heads = num_heads          # q head 数（单卡，不切）
        self.num_kv_heads = num_kv_heads    # kv head 数（GQA 时 < num_heads）
        self.head_dim = head_dim
        self.scale = scale
        # KV 池由 model_runner.allocate_kv_cache 在初始化后赋值
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q/k/v 已是投影 + RoPE 后的结果，形状 [num_tokens, num_heads, head_dim]
        （k/v 是 [num_tokens, num_kv_heads, head_dim]）。

        TODO：
          ctx = get_context()
          若 k_cache 已分配：store_kvcache(k, v, k_cache, v_cache, ctx.slot_mapping)

          if ctx.is_prefill:
            - 按 ctx.cu_seqlens_q 把拼平的 batch 切回每条序列
            - GQA：kv head 数少，用 repeat_interleave 把 k/v 扩到 num_heads
            - 逐条调 F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True,
                scale=self.scale)，再拼回
            - （进阶）前缀缓存命中时，从 k_cache 读历史块拼到 k_i/v_i 前面
          else (decode):
            - k_all, v_all, mask = gather_kv_for_decode(k_cache, v_cache,
                ctx.block_tables, ctx.context_lens)
            - GQA repeat_interleave
            - q 形状 [batch, num_heads, 1, head_dim]
            - F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, scale=scale)

          reshape 回 [num_tokens, num_heads*head_dim] 返回

          scaled_dot_product_attention：要求输入格式：
                q.shape = [batch_size, num_heads, q_len, head_dim]
                k.shape = [batch_size, num_heads, kv_len, head_dim]
                v.shape = [batch_size, num_heads, kv_len, head_dim]
        """
        ctx = get_context()
        if self.k_cache is not None and self.v_cache is not None:
            store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping)

        repeat = self.num_heads // self.num_kv_heads

        if ctx.is_prefill:
            seqlens_q = ctx.cu_seqlens_q
            batch_size  = seqlens_q.numel() - 1

            o = torch.empty_like(q)

            all_k, all_v, mask = gather_kv_for_decode(
                self.k_cache, self.v_cache,
                ctx.block_tables,
                ctx.context_lens
            )

            if repeat != 1:
                all_k = all_k.repeat_interleave(repeat, dim=2)
                all_v = all_v.repeat_interleave(repeat, dim=2)

            for i in range(batch_size):
                start = seqlens_q[i].item()
                end = seqlens_q[i+1].item()
                q_len = end - start
                ctx_len = ctx.context_lens[i]
                prefix_len = ctx_len - q_len

                q_i = q[start:end]
                q_i = q_i.transpose(0, 1).unsqueeze(0)

                #k_out = [batch_size, max_len, num_kv_heads, head_dim]
                #计算要求 = [batch_size, num_heads, max_len, head_dim]
                k_i = all_k[i][:ctx.context_lens[i]].transpose(0, 1).unsqueeze(0)
                v_i = all_v[i][:ctx.context_lens[i]].transpose(0, 1).unsqueeze(0)


                q_pos = torch.arange(prefix_len, ctx_len, device=q.device)[:, None]
                k_pos = torch.arange(ctx_len, device=q.device)[None, :]

                attn_mask = k_pos <= q_pos

                o_i = F.scaled_dot_product_attention(
                    q_i, k_i, v_i,
                    is_causal=False,
                    scale=self.scale,
                    attn_mask = attn_mask
                )
                o_i = o_i.squeeze(0).transpose(0, 1)

                o[start:end] = o_i

            o = o.reshape(o.shape[0], self.num_heads * self.head_dim)
            return o

        else:
            all_k, all_v, mask = gather_kv_for_decode(
                self.k_cache, self.v_cache,
                ctx.block_tables,
                ctx.context_lens
            )

            if repeat != 1:
                all_k = all_k.repeat_interleave(repeat, dim=2)
                all_v = all_v.repeat_interleave(repeat, dim=2)

            all_k = all_k.transpose(1, 2)
            all_v = all_v.transpose(1, 2)

            q = q.unsqueeze(2)

            o = F.scaled_dot_product_attention(
                q,
                all_k,
                all_v,
                attn_mask=mask,
                is_causal=False,
                scale=self.scale,
            )

            o = o.squeeze(2)

            o = o.reshape(o.shape[0], self.num_heads * self.head_dim)
            return o
