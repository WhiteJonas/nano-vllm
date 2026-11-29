"""linear state 显存预算回归测试 —— 不需要 GPU（用 CPU 张量验字节数）。

    python tests/test_linear_state_budget.py

锁两件事：
  1. _plan_linear_state 算出的字节数，必须【等于】allocate_linear_state 实际分配的量。
     两边一旦漂移：预算算少 -> KV 池吃多 -> 分配 state 时 OOM。而且报错点在分配处、
     病根在预算处，很难查。所以这里逐字节比对。
  2. max_linear_state_seqs 必须把 max_num_seqs 一起夹紧。
     行池的行数就是并发上限，scheduler 只认 max_num_seqs —— 两个数不一致，
     高负载下 acquire 必撞行池耗尽 assert。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys, os

try:
    import torch
except ModuleNotFoundError:
    print("SKIP 本机没装 torch —— 这个测试需要 torch（CPU 版即可）")
    sys.exit(0)

sys.path.insert(0, str(_PROJECT_ROOT))
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.layers.gated_deltanet import GatedDeltaNet


class FakeGDN(GatedDeltaNet):
    """绕开 GatedDeltaNet.__init__ 的权重构建，只保留 state 形状相关的属性。"""
    def __init__(self, layer_idx, num_v_heads=32, k_head_dim=128, v_head_dim=128,
                 conv_dim=8192, conv_kernel=4):
        torch.nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.num_v_heads = num_v_heads
        self.k_head_dim = k_head_dim
        self.v_head_dim = v_head_dim
        self.conv_dim = conv_dim
        self.conv_kernel = conv_kernel


class FakeModel(torch.nn.Module):
    def __init__(self, linear_layer_ids):
        super().__init__()
        self.layers = torch.nn.ModuleList(FakeGDN(i) for i in linear_layer_ids)


class FakeConfig:
    def __init__(self, max_num_seqs, max_linear_state_seqs=0):
        self.max_num_seqs = max_num_seqs
        self.max_linear_state_seqs = max_linear_state_seqs


def make_runner(cfg, linear_layer_ids):
    """手工拼一个够用的 ModelRunner（不跑 __init__ —— 那会加载模型/建进程组）。"""
    r = ModelRunner.__new__(ModelRunner)
    r.config = cfg
    r.model = FakeModel(linear_layer_ids)
    r.dtype = torch.bfloat16
    r.device = "cpu"
    return r


fails = 0
LINEAR_IDS = [i for i in range(48) if (i + 1) % 4 != 0]      # 3:1 栈，36 个线性层

# ── 测试 1：预算字节数 == 实际分配字节数 ──
cfg = FakeConfig(max_num_seqs=4)
r = make_runner(cfg, LINEAR_IDS)
planned = r._plan_linear_state()
r.allocate_linear_state()

actual = sum(t.numel() * t.element_size()
             for layer in r.linear_state.values() for t in layer.values())
if planned != actual:
    print(f"FAIL 测试1：预算 {planned} B != 实际分配 {actual} B（差 {actual - planned} B）")
    fails += 1
else:
    print(f"OK   测试1：预算与实际分配一致（{planned / 2**20:.1f} MiB）")

# 层数与 key 也要对上（key 必须是不连续的全局层号）
if sorted(r.linear_state) != LINEAR_IDS:
    print(f"FAIL 测试1b：linear_state 的 key 不是全局层号")
    fails += 1
else:
    print(f"OK   测试1b：{len(LINEAR_IDS)} 个线性层，key 是不连续的全局层号")

# ── 测试 2：max_linear_state_seqs 要把 max_num_seqs 夹紧 ──
cfg2 = FakeConfig(max_num_seqs=256, max_linear_state_seqs=8)
r2 = make_runner(cfg2, LINEAR_IDS)
r2._plan_linear_state()
if cfg2.max_num_seqs != 8:
    print(f"FAIL 测试2：max_num_seqs 应被夹到 8，实际 {cfg2.max_num_seqs}")
    fails += 1
elif r2.max_state_rows != 8:
    print(f"FAIL 测试2：max_state_rows 应为 8，实际 {r2.max_state_rows}")
    fails += 1
else:
    print("OK   测试2：max_linear_state_seqs=8 把 max_num_seqs 从 256 夹到 8")

# ── 测试 3：不设 max_linear_state_seqs 时跟随 max_num_seqs，不改动它 ──
cfg3 = FakeConfig(max_num_seqs=16)
r3 = make_runner(cfg3, LINEAR_IDS)
r3._plan_linear_state()
if cfg3.max_num_seqs != 16 or r3.max_state_rows != 16:
    print(f"FAIL 测试3：应跟随 max_num_seqs=16，实际 rows={r3.max_state_rows} "
          f"max_num_seqs={cfg3.max_num_seqs}")
    fails += 1
else:
    print("OK   测试3：默认跟随 max_num_seqs，不改动并发上限")

# ── 测试 4：漏赋 layer_idx 要在启动时就炸（而不是 forward 时 KeyError: None）──
cfg4 = FakeConfig(max_num_seqs=2)
r4 = make_runner(cfg4, [0])
r4.model.layers[0].layer_idx = None
try:
    r4._plan_linear_state()
    print("FAIL 测试4：layer_idx=None 时应 assert，但没炸")
    fails += 1
except AssertionError:
    print("OK   测试4：layer_idx 未赋值时启动即 assert")

print(f"\n{'全部通过' if fails == 0 else f'{fails} 项失败'}")
sys.exit(1 if fails else 0)
