"""融合 3D 专家权重的 fan-out 测试 —— 需要 torch（无需 GPU）。

    python tests/test_loader_fused_experts.py

tests/test_loader_names.py 只锁"名字解析到哪个分支"，锁不住 fan-out 本身：
切片切错专家、gate/up 两段拼反、某个专家漏掉 —— 名字层面全看不出来。
这里用真张量走一遍 _load_fused_experts，逐字节比对。

为什么值得留着：真实发布的 Qwen3.5-MoE 主干是融合 3D
（experts.gate_up_proj [E, 2*inter, hidden]），而 MTP 头是逐专家 2D。
同一份 checkpoint 两种布局并存，改 loader 时极易只顾一头。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import importlib.util
import os
import sys

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("SKIP: 本机没有 torch（服务器上跑）")
    sys.exit(0)

_HERE = str(_PROJECT_ROOT)


def _load(rel_path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, *rel_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# parallel 被 linear.py import，先塞个单卡 stub 进 sys.modules 免得走 nanovllm 包
_par = type(sys)("_par")
_par.get_rank = lambda: 0
_par.get_world_size = lambda: 1
_par.all_reduce = lambda x: x
sys.modules["nanovllm.utils.parallel"] = _par

_lin = _load(("nanovllm", "layers", "linear.py"), "_lin")
_ld = _load(("nanovllm", "utils", "loader.py"), "_ld")

E, HIDDEN, INTER = 4, 8, 6
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)
        print(f"FAIL {msg}")


class FakeExperts(nn.Module):
    """复刻 Qwen3MoeSparseMLP.experts 的布局（ModuleList of gate_up/down）。"""

    def __init__(self, num_experts=E):
        super().__init__()
        self.experts = nn.ModuleList(
            nn.ModuleDict({
                "gate_up_proj": _lin.MergedColumnLinear(HIDDEN, [INTER, INTER]),
                "down_proj": _lin.ReplicatedLinear(INTER, HIDDEN),
            })
            for _ in range(num_experts)
        )


def run_fanout(model, fused, fused_name, prefix="experts"):
    params = dict(model.named_parameters())
    modules = dict(model.named_modules())
    loaded = set()
    n = _ld._load_fused_experts(fused, prefix, fused_name, params, modules, loaded)
    return n, loaded, params


# ══════════════════════════════════════════════════════════════════════════
# 1. gate_up_proj：[E, 2*INTER, HIDDEN] -> 每专家 [2*INTER, HIDDEN]
# ══════════════════════════════════════════════════════════════════════════
model = FakeExperts()
# 每个专家填不同的值，这样"切错专家"会被抓到
fused_gu = torch.stack([
    torch.full((2 * INTER, HIDDEN), float(e + 1)) for e in range(E)
])
# 每个专家内部 gate 段填 e+1、up 段填 -(e+1)，这样"两段拼反"也会被抓到
for e in range(E):
    fused_gu[e, INTER:] = -(e + 1)

n, loaded, params = run_fanout(model, fused_gu, "gate_up_proj")
check(n == E, f"gate_up 应加载 {E} 个专家，实际 {n}")
check(len(loaded) == E, f"loaded 应有 {E} 项，实际 {len(loaded)}")

for e in range(E):
    got = params[f"experts.{e}.gate_up_proj.weight"].data
    check(got.shape == (2 * INTER, HIDDEN), f"专家 {e} gate_up 形状 {tuple(got.shape)}")
    # FUSED_EXPERT_GATE_FIRST=True 时前半是 gate
    check(torch.all(got[:INTER] == e + 1),
          f"专家 {e} 的 gate 段应全为 {e+1}（切错专家或两段拼反）")
    check(torch.all(got[INTER:] == -(e + 1)),
          f"专家 {e} 的 up 段应全为 {-(e+1)}（切错专家或两段拼反）")

# ══════════════════════════════════════════════════════════════════════════
# 2. down_proj：[E, HIDDEN, INTER] -> 每专家 [HIDDEN, INTER]
# ══════════════════════════════════════════════════════════════════════════
model2 = FakeExperts()
fused_dn = torch.stack([
    torch.full((HIDDEN, INTER), float(e + 100)) for e in range(E)
])
n2, loaded2, params2 = run_fanout(model2, fused_dn, "down_proj")
check(n2 == E, f"down 应加载 {E} 个专家，实际 {n2}")
for e in range(E):
    got = params2[f"experts.{e}.down_proj.weight"].data
    check(got.shape == (HIDDEN, INTER), f"专家 {e} down 形状 {tuple(got.shape)}")
    check(torch.all(got == e + 100), f"专家 {e} 的 down 段切错了")

# ══════════════════════════════════════════════════════════════════════════
# 3. 模型侧没有对应模块时返回 0（调用方据此记 skipped，而不是静默成功）
# ══════════════════════════════════════════════════════════════════════════
empty = nn.Module()
n3, _, _ = run_fanout(empty, fused_gu, "gate_up_proj")
check(n3 == 0, f"模型侧无 experts 时应返回 0，实际 {n3}")

# ══════════════════════════════════════════════════════════════════════════
# 4. 专家数不匹配：checkpoint 比模型多 -> 只加载模型有的那些，返回值反映实际
#    （这个场景的价值：报出来的数字能让人发现 config 和 checkpoint 不一致）
# ══════════════════════════════════════════════════════════════════════════
small = FakeExperts(num_experts=2)
n4, _, _ = run_fanout(small, fused_gu, "gate_up_proj")
check(n4 == 2, f"模型只有 2 个专家时应加载 2 个，实际 {n4}")

# ══════════════════════════════════════════════════════════════════════════
# 5. gate/up 分开融合存的变体（gate_proj / up_proj 各自 3D）
# ══════════════════════════════════════════════════════════════════════════
model5 = FakeExperts()
fused_g = torch.stack([torch.full((INTER, HIDDEN), float(e + 1)) for e in range(E)])
fused_u = torch.stack([torch.full((INTER, HIDDEN), -float(e + 1)) for e in range(E)])
params5 = dict(model5.named_parameters())
modules5 = dict(model5.named_modules())
loaded5 = set()
_ld._load_fused_experts(fused_g, "experts", "gate_proj", params5, modules5, loaded5)
_ld._load_fused_experts(fused_u, "experts", "up_proj", params5, modules5, loaded5)
for e in range(E):
    got = params5[f"experts.{e}.gate_up_proj.weight"].data
    check(torch.all(got[:INTER] == e + 1), f"变体：专家 {e} gate 段错")
    check(torch.all(got[INTER:] == -(e + 1)), f"变体：专家 {e} up 段错")

# ══════════════════════════════════════════════════════════════════════════
# 6. ★ 未验证的假设：FUSED_EXPERT_GATE_FIRST。这里只锁"开关确实生效"，
#    锁不住"哪个才对" —— 那需要真 checkpoint 比对（见 loader.py 注释）。
# ══════════════════════════════════════════════════════════════════════════
_ld.FUSED_EXPERT_GATE_FIRST = False
model6 = FakeExperts()
n6, _, params6 = run_fanout(model6, fused_gu, "gate_up_proj")
got0 = params6["experts.0.gate_up_proj.weight"].data
check(torch.all(got0[:INTER] == -1), "GATE_FIRST=False 时前半应是 up 段（开关没生效）")
_ld.FUSED_EXPERT_GATE_FIRST = True

total = 6
print(f"\n{'FAIL' if fails else 'PASS'}: {len(fails)} 处失败 / {total} 组")
if fails:
    print("\n失败详情：")
    for m in fails:
        print(f"  - {m}")
sys.exit(1 if fails else 0)
