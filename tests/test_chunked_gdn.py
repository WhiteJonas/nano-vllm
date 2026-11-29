"""_chunked_forward vs _recurrent_scan 等价性测试（随机张量，CPU 即可，不需要模型）。

    python tests/test_chunked_gdn.py

_chunk_kernel 还没实现时会显示 SKIP —— 这是预期的。实现完之后跑这个，
全绿再把 gated_deltanet.py 的 GDN_USE_CHUNK 改成 True。

为什么用随机张量而不是端到端比 HF：
  端到端过一遍模型，chunk 的误差会和权重加载、norm、conv 的误差混在一起，
  分不清是谁的问题；而且模型跑一次几秒，改一行等一轮很慢。
  这里直接锁住"chunk 版 == 逐 token 版"这一条，是唯一需要证明的事
  （逐 token 版已经对齐过官方 HF，见 docs/tasks/QWEN35_REMAINING.md §三点五）。

覆盖的 case 和各自能抓到的 bug：
  - 长度整除 chunk_size      : 基本正确性
  - 长度不整除（末块短）      : 末块用了 chunk_size 而非实际长度的越界/错算
  - 长度 < chunk_size        : 单块路径
  - 单 token                 : C=1 时矩阵退化成向量，容易 shape 错
  - a 接近 1 / a 很小        : cumprod 下溢（必须在 log 域做）
  - 分两次调用               : 跨块状态传递 —— 这条最容易错，
                               且端到端测不出来（prefill 只调一次）
  - GQA (num_k < num_v)      : repeat_interleave 的位置
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys

try:
    import torch
except ModuleNotFoundError:
    print("SKIP 本机没装 torch（服务器上跑：见文件头注释）")
    sys.exit(0)

import torch.nn.functional as F

from nanovllm.layers.gated_deltanet import GatedDeltaNet, GDN_CHUNK_SIZE


class TinyGDN(GatedDeltaNet):
    """只保留 state 形状相关属性，绕开权重构建 —— 我们只测递推数学。"""

    def __init__(self, num_k_heads=2, num_v_heads=4, k_head_dim=16, v_head_dim=16):
        torch.nn.Module.__init__(self)
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.k_head_dim = k_head_dim
        self.v_head_dim = v_head_dim
        self.layer_idx = 0


def make_inputs(T, gdn, a_lo=0.90, a_hi=0.999, seed=0):
    """造一组合法输入：q/k 已 L2 normalize，a∈(0,1)，beta∈(0,1)。"""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, gdn.num_k_heads, gdn.k_head_dim, generator=g)
    k = torch.randn(T, gdn.num_k_heads, gdn.k_head_dim, generator=g)
    v = torch.randn(T, gdn.num_v_heads, gdn.v_head_dim, generator=g)
    q = F.normalize(q, p=2, dim=-1, eps=1e-6)
    k = F.normalize(k, p=2, dim=-1, eps=1e-6)
    a = torch.rand(T, gdn.num_v_heads, generator=g) * (a_hi - a_lo) + a_lo
    beta = torch.rand(T, gdn.num_v_heads, generator=g)
    state = torch.zeros(1, gdn.num_v_heads, gdn.k_head_dim, gdn.v_head_dim)
    return q, k, v, a, beta, state


def cmp(name, ref, got, tol=2e-4):
    """ref/got 都是 (o, state) 二元组。"""
    o_r, s_r = ref
    o_g, s_g = got
    if o_r.shape != o_g.shape:
        print(f"  FAIL {name}: o 形状 ref={tuple(o_r.shape)} got={tuple(o_g.shape)}")
        return False
    if s_r.shape != s_g.shape:
        print(f"  FAIL {name}: state 形状 ref={tuple(s_r.shape)} got={tuple(s_g.shape)}")
        return False
    do = (o_r - o_g).abs().max().item()
    ds = (s_r - s_g).abs().max().item()
    ok = do < tol and ds < tol
    print(f"  {'OK  ' if ok else 'FAIL'} {name:<34} o_diff={do:.3e} state_diff={ds:.3e}")
    return ok


def main():
    gdn = TinyGDN()
    C = GDN_CHUNK_SIZE
    fails = 0

    # 先探一下有没有实现
    q, k, v, a, beta, st = make_inputs(4, gdn)
    try:
        gdn._chunked_forward(q, k, v, a, beta, st.clone(), chunk_size=C)
    except NotImplementedError as e:
        print("SKIP _chunk_kernel 还没实现 —— 这是预期的。")
        print("     实现后再跑本测试；全绿了再把 GDN_USE_CHUNK 设成 True。")
        print(f"     ({str(e).splitlines()[0]})")
        return 0

    print(f"chunk_size = {C}\n")

    # ── 各种长度 ──
    print("[长度]")
    for T, desc in [(C * 2, f"整除 (T={C*2})"),
                    (C * 2 + 7, f"不整除 (T={C*2+7})"),
                    (C, f"恰好一块 (T={C})"),
                    (C - 1, f"不足一块 (T={C-1})"),
                    (1, "单 token (T=1)")]:
        q, k, v, a, beta, st = make_inputs(T, gdn, seed=T)
        ref = gdn._recurrent_scan(q, k, v, a, beta, st.clone())
        got = gdn._chunked_forward(q, k, v, a, beta, st.clone(), chunk_size=C)
        fails += not cmp(desc, ref, got)

    # ── 衰减系数的极端值（cumprod 下溢） ──
    print("\n[衰减系数]")
    for lo, hi, desc in [(0.999, 1.0, "a≈1"),
                         (0.5, 0.7, "a 中等"),
                         (0.01, 0.1, "a 很小（易下溢）")]:
        T = C * 2 + 3
        q, k, v, a, beta, st = make_inputs(T, gdn, a_lo=lo, a_hi=hi, seed=7)
        ref = gdn._recurrent_scan(q, k, v, a, beta, st.clone())
        got = gdn._chunked_forward(q, k, v, a, beta, st.clone(), chunk_size=C)
        fails += not cmp(f"{desc} [{lo},{hi}]", ref, got)

    # ── 非零初始状态 ──
    print("\n[非零初始状态]")
    T = C + 5
    q, k, v, a, beta, _ = make_inputs(T, gdn, seed=11)
    st0 = torch.randn(1, gdn.num_v_heads, gdn.k_head_dim, gdn.v_head_dim) * 0.1
    ref = gdn._recurrent_scan(q, k, v, a, beta, st0.clone())
    got = gdn._chunked_forward(q, k, v, a, beta, st0.clone(), chunk_size=C)
    fails += not cmp("初始 state 非零", ref, got)

    # ── 跨块状态传递：分两次调用 == 一次调用 ──
    #    这条最容易错，而且端到端测不出来（prefill 对每条序列只调一次）
    print("\n[跨块状态传递]")
    T = C * 3
    q, k, v, a, beta, st = make_inputs(T, gdn, seed=13)
    one = gdn._chunked_forward(q, k, v, a, beta, st.clone(), chunk_size=C)
    mid = T // 2
    o1, s1 = gdn._chunked_forward(q[:mid], k[:mid], v[:mid], a[:mid], beta[:mid],
                                  st.clone(), chunk_size=C)
    o2, s2 = gdn._chunked_forward(q[mid:], k[mid:], v[mid:], a[mid:], beta[mid:],
                                  s1, chunk_size=C)
    split = (torch.cat([o1, o2], dim=0), s2)
    fails += not cmp("分两次 == 一次", one, split)

    # ── 不同 chunk_size 结果应一致 ──
    print("\n[chunk_size 无关性]")
    T = 100
    q, k, v, a, beta, st = make_inputs(T, gdn, seed=17)
    ref = gdn._recurrent_scan(q, k, v, a, beta, st.clone())
    for cs in (1, 7, 16, 64, 128):
        got = gdn._chunked_forward(q, k, v, a, beta, st.clone(), chunk_size=cs)
        fails += not cmp(f"chunk_size={cs}", ref, got)

    # ── 非 GQA（num_k == num_v） ──
    print("\n[非 GQA]")
    g2 = TinyGDN(num_k_heads=4, num_v_heads=4)
    T = C + 3
    q, k, v, a, beta, st = make_inputs(T, g2, seed=19)
    ref = g2._recurrent_scan(q, k, v, a, beta, st.clone())
    got = g2._chunked_forward(q, k, v, a, beta, st.clone(), chunk_size=C)
    fails += not cmp("num_k == num_v", ref, got)

    print("\n" + ("全部通过 —— 可以把 GDN_USE_CHUNK 设成 True 了"
                  if fails == 0 else f"{fails} 项失败"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
