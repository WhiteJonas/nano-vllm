"""FlashAttention 速度 + 显存基准：本 kernel vs PyTorch SDPA。

跑法：CUDA_VISIBLE_DEVICES=5 python benchmarks/bench_flash_speed.py
重点看显存：flash 不物化 n×n 注意力矩阵，长序列显存优势明显。
延迟：教学版 kernel（单序列 for + 未调优 BLOCK），延迟不一定胜过 cutlass 后端的 SDPA，如实记录。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util
import os

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "flash_attention",
    os.path.join(str(_PROJECT_ROOT), "nanovllm", "layers", "flash_attention.py"),
)
_fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fa)
flash_attn_prefill = _fa.flash_attn_prefill


def bench_once(fn, iters=50, warmup=10):
    """返回 (中位延迟 ms, 峰值显存 MB)。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        fn()
        t1.record()
        torch.cuda.synchronize()
        times.append(t0.elapsed_time(t1))
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    times.sort()
    return times[len(times) // 2], peak_mb


def run(seq_len, num_heads=16, head_dim=128, dtype=torch.bfloat16):
    device = "cuda"
    scale = head_dim ** -0.5
    q = torch.randn(seq_len, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(seq_len, num_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(seq_len, num_heads, head_dim, device=device, dtype=dtype)
    cu = torch.tensor([0, seq_len], device=device)

    def flash():
        return flash_attn_prefill(q, k, v, cu, cu, scale=scale, causal=True)

    def sdpa():
        qi = q.transpose(0, 1).unsqueeze(0)
        ki = k.transpose(0, 1).unsqueeze(0)
        vi = v.transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=scale)
        return o.squeeze(0).transpose(0, 1)

    f_ms, f_mem = bench_once(flash)
    s_ms, s_mem = bench_once(sdpa)
    print(f"seq={seq_len:<6} "
          f"flash: {f_ms:6.3f}ms {f_mem:7.1f}MB | "
          f"sdpa: {s_ms:6.3f}ms {s_mem:7.1f}MB | "
          f"延迟x{s_ms/f_ms:.2f} 显存x{s_mem/f_mem:.2f}")


def main():
    print("=" * 78)
    print("FlashAttention vs SDPA（num_heads=16, head_dim=128, bf16）")
    print("延迟x/显存x = sdpa/flash，>1 表示 flash 更优")
    print("=" * 78)
    for sl in [512, 1024, 2048, 4096, 8192]:
        try:
            run(sl)
        except RuntimeError as e:
            print(f"seq={sl:<6} 跳过：{str(e)[:60]}")
            torch.cuda.empty_cache()
    print("=" * 78)


if __name__ == "__main__":
    main()
