"""Scheduler 并发上限回归测试 —— 不需要 torch/GPU。

    python tests/test_scheduler_cap.py

锁两件事：
  1. running 的总数不能超过 max_num_seqs（跨多个 prefill 步也不能）。
     原来的准入只数本批，第二步 num_seqs 从 0 重新数，能把 running 顶到 2×。
     对 Qwen3 只是并发失控；对 Qwen3.5 是硬崩 —— LinearStatePool 的行数就是
     max_num_seqs，多出来的序列 acquire 时行池耗尽直接 assert。
  2. prefill 一条都没 admit 成功时，decode 分支仍要正常出批（不能返回空批）。
     这是修 (1) 时很容易踩的坑：两个分支共用计数器的话，decode 会立刻 break。
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys, os, types, importlib.util

BASE = str(_PROJECT_ROOT)

# --- stub 掉 scheduler 的依赖链（config/sequence/block_manager 都只用到纯 Python 部分）---
for name in ("xxhash", "numpy"):
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)

def _load(mod_name, *parts):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(BASE, *parts))
    m = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = m
    spec.loader.exec_module(m)
    return m

# sequence.py 和 policy.py 无重依赖，直接按包路径建好，供 scheduler 的 import 找到
pkg = types.ModuleType("nanovllm"); pkg.__path__ = [os.path.join(BASE, "nanovllm")]
sys.modules["nanovllm"] = pkg
eng = types.ModuleType("nanovllm.engine"); eng.__path__ = [os.path.join(BASE, "nanovllm", "engine")]
sys.modules["nanovllm.engine"] = eng
cfgmod = types.ModuleType("nanovllm.config")
class Config:  # 只带 scheduler 用到的字段
    def __init__(self, max_num_seqs, max_num_batched_tokens=32768, eos=-1):
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.eos = eos
cfgmod.Config = Config
sys.modules["nanovllm.config"] = cfgmod
_load("nanovllm.engine.sequence", "nanovllm", "engine", "sequence.py")
bm = types.ModuleType("nanovllm.engine.block_manager")
class BlockManager: pass
bm.BlockManager = BlockManager
sys.modules["nanovllm.engine.block_manager"] = bm
_load("nanovllm.engine.policy", "nanovllm", "engine", "policy.py")
sched_mod = _load("nanovllm.engine.scheduler", "nanovllm", "engine", "scheduler.py")

from nanovllm.engine.sequence import Sequence, SequenceStatus
Scheduler = sched_mod.Scheduler


class SP:
    """最小 SamplingParams：max_tokens 给大，让序列在测试期间不结束。"""
    max_tokens = 10_000
    temperature = 0.0


def mkseq(tokens=(1, 2, 3)):
    return Sequence(list(tokens), SP())


class FakeBlockManager:
    """块永远够用 —— 把"块耗尽"这个次要约束排除掉，只测并发上限本身。"""
    def can_allocate(self, seq): return True
    def allocate(self, seq): seq.block_table = [0]
    def deallocate(self, seq): seq.block_table = []
    def can_append(self, seq): return True
    def may_append(self, seq): pass


class FakePool:
    """行数 = max_num_seqs 的行池，复刻 LinearStatePool 的耗尽 assert。"""
    def __init__(self, rows):
        self.free = list(range(rows)); self.seq_to_row = {}; self.rows = rows
    def acquire(self, sid):
        if sid in self.seq_to_row: return self.seq_to_row[sid]
        assert self.free, f"行池耗尽（rows={self.rows}）—— running 超过了 max_num_seqs"
        r = self.free.pop(); self.seq_to_row[sid] = r; return r
    def release(self, sid):
        if sid in self.seq_to_row: self.free.append(self.seq_to_row.pop(sid))


MAX = 8
fails = 0

# ── 测试 1：连续多步 prefill，running 不得超过 MAX，行池不得耗尽 ──
cfg = Config(max_num_seqs=MAX)
pool = FakePool(MAX)
sch = Scheduler(cfg, FakeBlockManager(), state_pool=pool)
for _ in range(MAX * 3):                       # 塞 3 倍的请求
    sch.add(mkseq())

peak = 0
for step in range(12):
    out = sch.schedule()
    if out is None: break
    seqs, is_prefill = out
    if is_prefill:
        # 复刻 prepare_prefill 里的 acquire —— 行池耗尽会在这里 assert
        try:
            for s in seqs:
                pool.acquire(s.seq_id)
        except AssertionError as e:
            print(f"FAIL 测试1 step{step}: {e}"); fails += 1; break
    peak = max(peak, len(sch.running))
    if len(sch.running) > MAX:
        print(f"FAIL 测试1 step{step}: running={len(sch.running)} > max_num_seqs={MAX}")
        fails += 1; break
    # 让每条序列各生成一个 token，不结束（max_tokens 给大）
    sch.postprocess(seqs, [99] * len(seqs))

if fails == 0:
    print(f"OK   测试1：running 峰值 {peak} <= max_num_seqs {MAX}，行池未耗尽")

# ── 测试 2：waiting 非空但一条都 admit 不动时，decode 仍要正常出批 ──
class NoAllocBlockManager(FakeBlockManager):
    def can_allocate(self, seq): return False      # 永远 admit 不了

cfg2 = Config(max_num_seqs=MAX)
sch2 = Scheduler(cfg2, NoAllocBlockManager())
# 先手工塞一条 running（绕过 admit）
run_seq = mkseq()
run_seq.status = SequenceStatus.RUNNING
run_seq.block_table = [0]
sch2.running.append(run_seq)
# waiting 里放一条永远 admit 不了的
sch2.add(mkseq((4, 5, 6)))

out = sch2.schedule()
if out is None:
    print("FAIL 测试2：返回 None，decode 批丢了"); fails += 1
else:
    seqs, is_prefill = out
    if is_prefill or len(seqs) != 1:
        print(f"FAIL 测试2：期望 1 条 decode，实际 is_prefill={is_prefill} n={len(seqs)}")
        fails += 1
    else:
        print("OK   测试2：prefill 全部 admit 失败时，decode 分支仍正常出批")

print(f"\n{'全部通过' if fails == 0 else f'{fails} 项失败'}")
sys.exit(1 if fails else 0)
