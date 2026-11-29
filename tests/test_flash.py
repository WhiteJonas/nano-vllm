"""FlashAttention kernel 独立对齐测试 —— 不依赖引擎 / TP / 量化，只验证 kernel 本身。

跑法（服务器有 GPU + triton）：
    python tests/test_flash.py

原理：随机造变长 batch 的 q/k/v，用你的 flash_attn_prefill 算一遍，
再用 PyTorch 的 SDPA（causal）逐序列算参考值，比 allclose。
特意用【非 BLOCK_M 整数倍】的长度（100 等），触发之前 store 越界的路径，验证修复生效。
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

# 直接按文件路径加载 flash_attention 模块，绕过 nanovllm/__init__.py 的引擎依赖
# （避免 transformers/xxhash 等运行时依赖；本测试只需 kernel 本体）。
_spec = importlib.util.spec_from_file_location(
    "flash_attention",
    os.path.join(str(_PROJECT_ROOT), "nanovllm", "layers", "flash_attention.py"),
)
_fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fa)
flash_attn_prefill, _HAS_TRITON = _fa.flash_attn_prefill, _fa._HAS_TRITON


def sdpa_ref(q, k, v, cu_seqlens, scale):
    """逐序列 causal SDPA 参考实现。q/k/v: [total, H, D]，返回同形状。"""
    out = torch.empty_like(q)
    for i in range(len(cu_seqlens) - 1):
        s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        qi = q[s:e].transpose(0, 1).unsqueeze(0)   # [1, H, L, D]
        ki = k[s:e].transpose(0, 1).unsqueeze(0)
        vi = v[s:e].transpose(0, 1).unsqueeze(0)
        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=scale)
        out[s:e] = oi.squeeze(0).transpose(0, 1)
    return out


def run_case(seqlens, num_heads=8, head_dim=128, dtype=torch.bfloat16):
    device = "cuda"
    total = sum(seqlens)
    scale = head_dim ** -0.5

    q = torch.randn(total, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(total, num_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(total, num_heads, head_dim, device=device, dtype=dtype)

    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], device=device)

    o_flash = flash_attn_prefill(q, k, v, cu, cu, scale=scale, causal=True)
    o_ref = sdpa_ref(q, k, v, cu, scale)

    diff = (o_flash.float() - o_ref.float()).abs()
    ok = torch.allclose(o_flash, o_ref, atol=1e-2, rtol=1e-2)
    print(f"seqlens={str(seqlens):<24} max_diff={diff.max():.4f} "
          f"mean_diff={diff.mean():.5f}  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    if not _HAS_TRITON:
        print("未安装 triton 或无 GPU，跳过。请在服务器(192.0.2.1)上跑。")
        return
    if not torch.cuda.is_available():
        print("无 CUDA，跳过。")
        return

    torch.manual_seed(0)
    all_ok = True
    # 关键用例：非 64 倍数长度（触发 store 越界修复）、多序列变长、单短序列
    all_ok &= run_case([100])                 # 非 64 倍数，单序列
    all_ok &= run_case([64])                  # 正好 1 块
    all_ok &= run_case([128])                 # 正好 2 块
    all_ok &= run_case([37])                  # 小于 1 块
    all_ok &= run_case([100, 50, 200])        # 变长 batch
    all_ok &= run_case([1])                   # 极短
    all_ok &= run_case([100, 37], head_dim=256) # A100 shared-memory regression

    print("=" * 40)
    print("ALL PASS ✅" if all_ok else "有用例 FAIL ❌，回去查 kernel")
    return 0 if all_ok else 1


if __name__ == "__main__":
    _project_sys.exit(main())
