"""Flash kernel 在【Qwen3.6-27B 真实注意力维度】+ A100-40GB 上的显存/延迟基准。
维度: num_heads=24, head_dim=256 (kv_heads=4 GQA, 但 prefill kernel 按 MHA 造 q/k/v)。
对比对象: 朴素注意力 (物化 [H,n,n] 分数矩阵, O(n²)) —— flash 是 O(n)。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util, os, torch, torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "flash_attention", os.path.join(str(_PROJECT_ROOT), "nanovllm", "layers", "flash_attention.py"))
_fa = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_fa)
flash_attn_prefill = _fa.flash_attn_prefill


def peak_mb(fn):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        fn(); torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 1024**2, None
    except RuntimeError as e:
        return None, str(e)[:30]


def lat_ms(fn, iters=20, warmup=5):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(iters):
        a = torch.cuda.Event(True); b = torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort(); return ts[len(ts)//2]


def run(seq_len, H=24, D=256, dtype=torch.bfloat16):
    dev = "cuda"; scale = D**-0.5
    q = torch.randn(seq_len, H, D, device=dev, dtype=dtype)
    k = torch.randn(seq_len, H, D, device=dev, dtype=dtype)
    v = torch.randn(seq_len, H, D, device=dev, dtype=dtype)
    cu = torch.tensor([0, seq_len], device=dev)

    def flash(): return flash_attn_prefill(q, k, v, cu, cu, scale=scale, causal=True)

    def naive():
        qi, ki, vi = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        s = torch.matmul(qi, ki.transpose(-1, -2)) * scale
        m = torch.triu(torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool), 1)
        s = s.masked_fill(m, float('-inf'))
        return torch.matmul(torch.softmax(s, -1), vi)

    fm, fe = peak_mb(flash); nm, ne = peak_mb(naive)
    fms = lat_ms(flash) if fm else None
    fs = f"{fm:8.1f}MB {fms:6.2f}ms" if fm else f"ERR({fe})"
    ns = f"{nm:9.1f}MB" if nm else "OOM(>40GB)"
    r = f"x{nm/fm:.1f}" if (fm and nm) else "—"
    print(f"seq={seq_len:<7} flash:{fs} | naive:{ns} | 显存节省 {r}")


if __name__ == "__main__":
    print("=" * 78)
    print("Flash vs 朴素注意力 @ Qwen3.6-27B 维度 (H=24,D=256,bf16) on A100-40GB")
    print("=" * 78)
    for sl in [2048, 4096, 8192, 16384, 32768, 65536]:
        run(sl)
    print("=" * 78)
