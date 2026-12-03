"""KV cache 量化 —— 非对称 + group-wise + int4/int8 打包（对标 KIVI / KVQuant 思路）。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
为什么不是一行 x.to(fp8)：那是无 scale 的对称截断，精度差、动态范围固定。
这里做"生产级/论文级"的复杂量化，四个正交维度：

  1) 非对称(asymmetric)：存 scale + zero-point，精确框住 [xmin, xmax]，
     不假设零对称 —— K/V 过 RoPE/norm 后是有偏的，对称会浪费一半量化格子。
  2) group-wise：head_dim 切成大小 G 的组，每组独立一套 (scale, zero)，
     粒度介于 per-tensor 和 per-element 之间；G 越小越准、元数据越多。
  3) int4 + 打包：真正 4-bit —— 两个 0..15 的值塞进一个 int8 字节，省一半显存。
     （不打包的话 int4 张量底层仍是 int8，等于没省。）
  4) 位宽可选：int8(0..255) / int4(0..15)，位宽 b 是一个旋钮。

量化公式（非对称，b 位，qmax = 2^b - 1）：
    scale = (xmax - xmin) / qmax
    zero  = round(-xmin / scale)                    # 让 xmin -> 0
    q     = clamp(round(x / scale) + zero, 0, qmax)
反量化：
    x ≈ (q - zero) * scale
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

★ 这是"概念核心"文件：结构给好，量化/反量化/打包的数学留 TODO 给你填。
   填之前先想清楚每个张量的形状（注释里标了），形状对了逻辑就顺。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class QuantizedKV:
    """一段被量化后的 K 或 V。把'量化数据 + 元数据'打包在一起，方便存取。

    形状约定（以量化一批 token 的某一层 K 为例，输入 x: [T, H, D]）：
      - qdata: int8。int8 位宽时形状 [T, H, D]；int4 打包后形状 [T, H, D//2]
      - scale: [T, H, num_groups]     每 (token, head, group) 一个 scale
      - zero : [T, H, num_groups]     每 (token, head, group) 一个 zero-point
      其中 num_groups = D // group_size
    """
    qdata: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    bits: int
    group_size: int


def quantize(x: torch.Tensor, bits: int, group_size: int) -> QuantizedKV:
    """把 bf16 的 x: [seq_len, num_head, head_dim] 做非对称 group-wise 量化。
        bits:4或8，量化成多少个bit， group_size：最后一维，多少个数字分成一组

    """
    seq_len, num_head, head_dim = x.shape

    #[seq_len, num_head, num_group, group_size]
    x = x.view(seq_len, num_head, -1, group_size)

    #[seq_len, num_head, num_group, 1]
    xmin = x.amin(dim = -1, keepdim=True)
    xmax = x.amax(dim = -1, keepdim=True)

    qmax = 2**bits - 1

    #[seq_len, num_head, num_group, 1]
    scale = (xmax - xmin).clamp(min=1e-8) / qmax

    #[seq_len, num_head, num_group, 1]
    zero = torch.round(-xmin / scale)

    qdata = torch.clip(torch.round(x / scale) + zero, 0, qmax)

    qdata = qdata.view(seq_len, num_head, -1).to(torch.uint8)
    if(bits == 4):
        qdata = pack_int4(qdata)

    scale = scale.squeeze(3)
    zero = zero.squeeze(3)

    quantizedkv = QuantizedKV(
        qdata, scale, zero, bits, group_size
    )
    return quantizedkv

def dequantize(qkv: QuantizedKV) -> torch.Tensor:
    """把 QuantizedKV 还原回 bf16: [T, H, D]（做 attention 前调，SDPA 不吃 int）。
    """
    qdata = qkv.qdata
    if qkv.bits == 4:
        qdata = unpack_int4(qdata)

    seq_len, num_head, head_dim = qdata.shape
    qdata = qdata.view(seq_len, num_head, -1, qkv.group_size)
    scale = qkv.scale.unsqueeze(3)
    zero = qkv.zero.unsqueeze(3)

    qdata = (qdata.float() - zero) * scale
    return qdata.view(seq_len, num_head, head_dim).to(torch.bfloat16)

# ---- int4 打包/解包（位运算，省一半显存的关键）----

def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """把最后一维为偶数 D、取值 0..15 的张量，两两打包成一个字节，输出最后一维 D//2。
    """
    assert q.shape[-1] % 2 == 0, "最后一维必须偶数"

    high = q[..., 0::2]
    low = q[..., 1::2]
    packed = (low | high << 4).to(torch.uint8)
    return packed


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """pack_int4 的逆：[..., D//2] -> [..., D]，还原 0..15。
      - 返回 out
    """

    orig_dim = packed.shape[-1] * 2
    out_shape = list(packed.shape)
    out_shape[-1] = orig_dim
    out = torch.empty(out_shape, dtype=torch.uint8, device=packed.device)

    high = (packed >> 4 ) & 0x0F
    low = packed & 0x0F
    out[...,0::2] = high
    out[...,1::2] = low
    return out
