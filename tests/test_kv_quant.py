"""KV cache 量化独立测试 + 误差-压缩率曲线（路线 A，产出面试用数据）。

跑法：python tests/test_kv_quant.py
绕过 nanovllm/__init__.py 的引擎依赖，只加载 kv_quant 模块本体。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))


import importlib.util
import os
import sys

import torch

_spec = importlib.util.spec_from_file_location(
    "kv_quant",
    os.path.join(str(_PROJECT_ROOT), "nanovllm", "layers", "kv_quant.py"),
)
_kq = importlib.util.module_from_spec(_spec)
sys.modules["kv_quant"] = _kq   # @dataclass 需要模块在 sys.modules 里才能解析注解
_spec.loader.exec_module(_kq)
quantize, dequantize = _kq.quantize, _kq.dequantize
pack_int4, unpack_int4 = _kq.pack_int4, _kq.unpack_int4


def test_pack_roundtrip():
    """int4 打包往返：unpack(pack(q)) == q。"""
    q = torch.randint(0, 16, (2, 3, 8), dtype=torch.uint8)
    back = unpack_int4(pack_int4(q))
    ok = bool((back == q).all())
    print(f"[pack roundtrip] {'PASS' if ok else 'FAIL'}")
    return ok


def rel_error(x, xr):
    """相对误差（L2）+ 余弦相似度。"""
    x, xr = x.float(), xr.float()
    l2 = (x - xr).norm() / x.norm()
    cos = torch.nn.functional.cosine_similarity(
        x.flatten(), xr.flatten(), dim=0)
    return l2.item(), cos.item()


def test_quant_error():
    """量化-反量化误差；int8 应很小，int4 偏大但有限。"""
    torch.manual_seed(0)
    x = torch.randn(4, 8, 128).bfloat16()
    ok = True
    print(f"\n{'配置':<24}{'相对L2误差':>12}{'余弦相似度':>12}{'压缩率':>10}")
    print("-" * 60)
    for bits, g in [(8, 128), (8, 32), (4, 128), (4, 32)]:
        qkv = quantize(x, bits, g)
        xr = dequantize(qkv)
        l2, cos = rel_error(x, xr)
        # 压缩率：原始 bf16 = D*16 bit；量化 = D*bits + 2*num_groups*32(scale/zero fp32)
        D = x.shape[-1]
        num_groups = D // g
        orig_bits = D * 16
        quant_bits = D * bits + 2 * num_groups * 32
        ratio = orig_bits / quant_bits
        print(f"int{bits} g={g:<18}{l2:>12.4f}{cos:>12.5f}{ratio:>9.2f}x")
        # int8 误差应明显小于 int4
        if bits == 8 and l2 > 0.05:
            ok = False
        if cos < 0.9:
            ok = False
    print(f"\n[quant error] {'PASS' if ok else 'FAIL（误差过大，检查 uint8 下溢/打包）'}")
    return ok


def main():
    print("=" * 60)
    all_ok = True
    all_ok &= test_pack_roundtrip()
    all_ok &= test_quant_error()
    print("=" * 60)
    print("ALL PASS ✅" if all_ok else "有 FAIL ❌")


if __name__ == "__main__":
    main()
