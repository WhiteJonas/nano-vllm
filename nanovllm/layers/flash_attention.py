"""FlashAttention-2 (Triton) —— Week 2 亮点：把 A2 手写的 flash kernel 落到本引擎。

现状（attention.py 的 prefill）：gather 出矩形 K/V -> 逐序列构造 attn_mask -> 逐条 SDPA。
问题：物化了 [q_len, kv_len] 的注意力分数、显式 mask、Python for 循环。序列一长就吃显存、
且带宽瓶颈。FlashAttention 把 Q/K/V 分块，在片上用 online softmax 增量计算，不落地整个
n×n 分数矩阵，显存 O(n²)->O(n)。

落点策略（建议按序做）：
  1) 先把 A2 里已经写好、测过的 Triton kernel 原样搬进本文件（forward 够用，backward 推理不需要）。
  2) 用下面的 flash_attn_prefill(...) 包一层，抹平「本引擎的变长 cu_seqlens 布局」与「kernel 期望的布局」。
  3) 在 attention.py 的 prefill 分支用开关切到这里，与原 SDPA 输出做 allclose 对齐（见 SCAFFOLD_GUIDE）。

留给你的核心：kernel 本体（tiling + online softmax）。搬 A2 的实现即可。
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:      # 没装 triton（如纯 CPU 环境）时，让 import 不炸，运行时再报
    _HAS_TRITON = False


# ─────────────────────────────────────────────────────────────────────────
# Triton kernel 本体 —— 搬 A2 assignment2 的 flash_attention.py 里你写好的版本
# ─────────────────────────────────────────────────────────────────────────
if _HAS_TRITON:

    @triton.jit
    def _flash_fwd_kernel(
        # 指针：Q, K, V, O 各自的 base ptr
        # 形状 / stride：按你 A2 kernel 的签名来
        # 标量：scale, seqlen, 各 BLOCK 大小（tl.constexpr）
        # TODO(核心)：把 A2 的 flash-2 forward kernel body 搬进来
        #     causal：块内/块间按 q_pos>=k_pos 掩掉未来位置
        #   本引擎推理只需 forward（不建反向图）。
        Q_base_ptr, K_base_ptr, V_base_ptr, O_base_ptr,
        scale,
        stride_tok, stride_head,
        head_dim: tl.constexpr,
        seq_len: tl.constexpr,
        block_m: tl.constexpr,
        num_blocks: tl.constexpr
    ):

        pid_block = tl.program_id(0)
        pid_head = tl.program_id(1)

        q_now_base = Q_base_ptr + pid_head * stride_head
        q_rows_offset = (pid_block * block_m + tl.arange(0, block_m)) * stride_tok
        q_cols_offset = tl.arange(0, head_dim)

        q_rows_offset = q_rows_offset[:, None]
        q_cols_offset = q_cols_offset[None, :]
        q_ptrs = q_now_base + (q_rows_offset + q_cols_offset)

        q_rows_id = pid_block * block_m + tl.arange(0, block_m)
        q_mask = q_rows_id < seq_len
        q = tl.load(q_ptrs,  mask=q_mask[:, None], other=0.0)

        m = tl.full([block_m, 1], value=float("-inf"), dtype=tl.float32)
        l = tl.zeros([block_m, 1], dtype=tl.float32)
        acc = tl.zeros([block_m, head_dim], dtype=tl.float32)

        # causal：q 块 pid_block 只需看 k 块 0..pid_block（含）。
        # 直接把循环上界设成 pid_block+1，避免用 break（旧版 triton 不支持 loop 内 break）。
        for i in range(pid_block + 1):
            k_now_base = K_base_ptr + pid_head * stride_head
            k_rows_offset = tl.arange(0, head_dim)
            # arange 边界必须是编译期常量（旧版 triton）；把运行时的 i*block_m 拆成加法。
            k_cols_offset = (i * block_m + tl.arange(0, block_m)) * stride_tok

            k_rows_offset = k_rows_offset[:, None]
            k_cols_offset = k_cols_offset[None, :]

            k_ptrs = k_now_base + (k_rows_offset + k_cols_offset)

            k_col_idx = i * block_m + tl.arange(0, block_m)
            k_mask = k_col_idx < seq_len
            k = tl.load(k_ptrs, mask=k_mask[None, :], other=0.0)

            s = tl.dot(q, k) * scale
            if(i == pid_block):
                rows = tl.arange(0, block_m)[:, None]
                cols = tl.arange(0, block_m)[None, :]
                mask = rows >= cols
                s = tl.where(mask, s, -10000.0)

            m_now = tl.max(s, axis=1)[:, None]
            m_new = tl.maximum(m, m_now)

            p = tl.exp(s - m_now) #[block_m, block_m]
            l_now = tl.sum(p, axis=1)[:, None] #[block_m, 1]

            v_now_base = V_base_ptr + pid_head * stride_head
            v_rows_offset = (i * block_m + tl.arange(0, block_m)) * stride_tok
            v_cols_offset = tl.arange(0, head_dim)

            v_rows_offset = v_rows_offset[:, None]
            v_cols_offset = v_cols_offset[None, :]

            v_ptrs = v_now_base + (v_rows_offset + v_cols_offset)
            v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

            # 用 tl.dot 而非 @（旧版 triton 不支持 @ 运算符）。
            # p 是 fp32、v 是 bf16，dot 要求同 dtype，显式把 p cast 到 v 的 dtype。
            pv = tl.dot(p.to(v.dtype), v)
            acc = tl.exp(m - m_new) * acc + tl.exp(m_now - m_new) * pv

            l = tl.exp(m - m_new) * l + tl.exp(m_now - m_new) * l_now
            m = m_new

        o_now_base = O_base_ptr + pid_head * stride_head
        o_ptrs = o_now_base + (q_rows_offset + q_cols_offset)

        acc = acc / l
        # ★ 修复1：store 必须带 q_mask，否则最后一块把 [now_len, num_blocks*block_m) 行写越界，
        #          踩到相邻序列的显存（序列长非 block_m 整数倍时几乎必触发）。
        # ★ 修复2：dtype 跟着输出指针走（本引擎是 bf16），别硬编码 float16。
        tl.store(o_ptrs, acc.to(o_ptrs.dtype.element_ty), mask=q_mask[:, None])

def flash_attn_prefill(
    q: torch.Tensor,          # [total_q, num_heads, head_dim]（cu_seqlens 拼平的变长 batch）
    k: torch.Tensor,          # [total_k, num_heads, head_dim]（GQA 已 repeat 到 num_heads 或在 kernel 内处理）
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,   # [batch+1] query 前缀和
    cu_seqlens_k: torch.Tensor,   # [batch+1] key   前缀和（无前缀缓存时 == cu_seqlens_q）
    scale: float, #缩放因子，1/sqrt(d)
    causal: bool = True,
) -> torch.Tensor:
    """变长 prefill 的 flash attention 入口，返回 [total_q, num_heads, head_dim]。

    职责：把本引擎的变长布局翻译成 kernel 的 grid/stride 调用，逐序列（或用 cu_seqlens
    直接在 kernel 里按 program_id 定位序列）跑 _flash_fwd_kernel。

    TODO(核心，接线部分)：
      - o = torch.empty_like(q)
      - 定义 grid（一般按 (num_q_blocks, batch*num_heads)）
      - _flash_fwd_kernel[grid](q, k, v, o, cu_seqlens..., scale, BLOCK_Q, BLOCK_K, ...)
      - return o
    先跑通「无前缀缓存」情形（cu_seqlens_k == cu_seqlens_q）；前缀命中读历史块的情形后做。
    """
    if not _HAS_TRITON:
        raise RuntimeError("未安装 triton，无法使用 flash_attn_prefill")

    total_len, num_heads, head_dim = q.shape

    o = torch.empty_like(q)

    BLOCK_M = 64

    for i in range(len(cu_seqlens_q) - 1):
        start = int(cu_seqlens_q[i].item())
        end = int(cu_seqlens_q[i+1].item())
        now_len = end - start
        num_blocks = triton.cdiv(now_len, BLOCK_M)

        # grid: (序列内的块号,第几个 head)
        grid = (num_blocks, num_heads)

        _flash_fwd_kernel[grid](
            q[start : end],
            k[start : end],
            v[start : end],
            o[start : end],
            scale,
            q.stride(0), q.stride(1),   # stride_tok, stride_head（顺序要跟 kernel 签名对齐！）
            head_dim,  # constexpr
            now_len,
            BLOCK_M,  # constexpr
            num_blocks,
            # D=256 with Triton's default three stages exceeds A100 shared memory.
            num_stages=2 if head_dim >= 256 else 3,
        )

    return o
