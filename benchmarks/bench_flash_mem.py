"""Flash vs 朴素注意力(物化 n×n 分数矩阵) 的峰值显存对比。
SDPA 内部已用 flash，显存和本 kernel 一样；真正的对比对象是【朴素实现】——
它显式构造 [H,n,n] 分数矩阵，显存 O(n²)，长序列必爆。flash 是 O(n)。

跑法: CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_flash_mem.py
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util, os, torch, torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "flash_attention",
    os.path.join(str(_PROJECT_ROOT), "nanovllm", "layers", "flash_attention.py"))
_fa = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_fa)
flash_attn_prefill = _fa.flash_attn_prefill


def peak_mb(fn):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        fn(); torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 1024**2, None
    except RuntimeError as e:
        return None, str(e)[:40]


def run(seq_len, H=16, D=128, dtype=torch.bfloat16):
    dev = "cuda"; scale = D**-0.5
    q = torch.randn(seq_len, H, D, device=dev, dtype=dtype)
    k = torch.randn(seq_len, H, D, device=dev, dtype=dtype)
    v = torch.randn(seq_len, H, D, device=dev, dtype=dtype)
    cu = torch.tensor([0, seq_len], device=dev)

    def flash(): return flash_attn_prefill(q, k, v, cu, cu, scale=scale, causal=True)

    def naive():
        qi, ki, vi = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)   # [H,n,D]
        s = torch.matmul(qi, ki.transpose(-1, -2)) * scale                     # [H,n,n] 物化!
        mask = torch.triu(torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool), 1)
        s = s.masked_fill(mask, float('-inf'))
        return torch.matmul(torch.softmax(s, -1), vi)

    fm, fe = peak_mb(flash); nm, ne = peak_mb(naive)
    fs = f"{fm:8.1f}MB" if fm else f"ERR({fe})"
    ns = f"{nm:9.1f}MB" if nm else "OOM/ERR"
    r = f"x{nm/fm:.1f}" if (fm and nm) else "—"
    print(f"seq={seq_len:<6} flash:{fs} | naive:{ns} | 显存节省 {r}")


if __name__ == "__main__":
    print("=" * 72)
    print("Flash(O(n)) vs 朴素注意力(O(n²)) 峰值显存 (H=16,D=128,bf16)")
    print("=" * 72)
    for sl in [1024, 2048, 4096, 8192, 16384, 32768]:
        run(sl)
    print("=" * 72)
