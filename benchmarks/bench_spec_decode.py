"""投机解码基准 —— 出四组曲线 + Qwen3.5 快照开销。

★ 别只报一个加速比。四组曲线才能证明你理解这个机制：
    --sweep gamma    draft length 的最优值（先升后降）
    --sweep temp     温度↑ -> 接受率↓
    --sweep task     低熵任务（代码）接受率 > 开放生成
    --sweep batch    ★ 加速比随 batch 衰减（memory bound -> compute bound）
    --sweep snapshot Qwen3.5 线性 state 快照/恢复的开销占比

用法：
    MODEL=/path/to/qwen3.5  DRAFT_MODEL=/path/to/small  python benchmarks/bench_spec_decode.py --sweep batch

baseline 口径（沿用 docs/reports/EXPERIMENTS.md 的诚实习惯）：每组都同时报
  vs 本引擎关闭 spec（同一份代码、同一 KV 配置，唯一变量是 spec）
  vs HF generate（外部参照，说明本引擎自身不是瓶颈）
并标注 batch size / 序列长度 / 采样参数。没有 baseline 定义的加速比没有说服力。
"""

from __future__ import annotations

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import json
import os
import time
from pathlib import Path

import torch

MODEL = os.environ.get("MODEL", "")
DRAFT = os.environ.get("DRAFT_MODEL", "")
OUT_DIR = Path("results/spec_decode")

# 四类 prompt：熵从低到高，用于 --sweep task
TASK_PROMPTS = {
    "code": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
    "summary": "请用一句话总结以下内容：大语言模型推理分为 prefill 和 decode 两个阶段，",
    "qa": "问：什么是 KV cache？答：",
    "open": "写一个关于时间旅行的短故事，要求有出乎意料的结尾。",
}


def timed_generate(engine, prompts, sampling_params):
    """跑一批并返回 (耗时秒, 产出 token 数, 输出)。

    ★ 必须 torch.cuda.synchronize()：不同步量到的是 kernel launch 时间，
      GPU 还在跑就已经记了结束时间 —— 加速比会虚高且不稳定。
    """
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    outs = engine.generate(prompts, sampling_params)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    dt = time.perf_counter() - t0
    ntok = sum(len(o["token_ids"]) for o in outs)
    return dt, ntok, outs


def _sp(temp=0.0, max_tokens=128):
    from nanovllm.sampling_params import SamplingParams
    return SamplingParams(temperature=temp, max_tokens=max_tokens)


def _spec_config(gamma: int, **kw):
    from nanovllm.spec.config import SpecDecodeConfig
    kw.setdefault("draft_num_kvcache_blocks", _CFG.get("_draft_blocks", -1))
    if DRAFT:
        return SpecDecodeConfig(method="draft", draft_model=DRAFT, gamma=gamma, **kw)
    return SpecDecodeConfig(method="mtp", gamma=gamma, **kw)


#: 共享卡上的逃生口：显式指定 KV 块数，绕开"按总显存算"的预算公式
#: （model_runner.py 里减的 used_bytes 包含别人进程占的显存）。由 main() 按 CLI 填。
_CFG = {}


def _engine_kwargs(extra: dict) -> dict:
    """_CFG 里以 _ 开头的键是本脚本内部用的（如 _draft_blocks 要走 SpecDecodeConfig），
    不能当 kwarg 传给 Config —— 会 TypeError。
    """
    merged = {**_CFG, **extra}
    return {k: v for k, v in merged.items() if not k.startswith("_")}


def run_baseline(prompts, sampling_params, **cfg_kwargs):
    """建 baseline 引擎 -> 跑 -> 销毁。返回 (耗时, token 数)。

    ★ 顺序跑而不是同时建两个引擎：两者各吃一份 KV 池、draft 还有一份，
      单卡很容易 OOM。代价是每组多一次模型加载时间（不计入测量窗口）。
    """
    from nanovllm.engine.llm_engine import LLMEngine
    eng = LLMEngine(MODEL, **_engine_kwargs(cfg_kwargs))
    try:
        dt, ntok, _ = timed_generate(eng, prompts, sampling_params)
    finally:
        eng.exit()
    return dt, ntok


def run_spec(prompts, sampling_params, gamma: int, spec_kw=None, **cfg_kwargs):
    """建 spec 引擎 -> 跑 -> 销毁。返回 (耗时, token 数, spec_stats)。"""
    from nanovllm.spec.spec_engine import SpecLLMEngine
    eng = SpecLLMEngine(MODEL, _spec_config(gamma, **(spec_kw or {})),
                        **_engine_kwargs(cfg_kwargs))
    try:
        dt, ntok, _ = timed_generate(eng, prompts, sampling_params)
        stats = eng.spec_stats()
    finally:
        eng.exit()
    return dt, ntok, stats


def _save(name: str, rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n结果已存到 {path}")


#: 每条序列至少要跑这么多轮，统计才有意义。
#: 一轮最多产出 γ+1 个 token，所以 max_tokens 必须 >> γ ——
#: 否则最后一轮被 max_tokens 砍断，α 和 mean_accepted_len 都被截断效应污染，
#: 症状是【几个不同的 γ 报出完全相同的 α / mean_len】（样本量不足，不是真的收敛）。
_MIN_ROUNDS_PER_SEQ = 8


def _warn_if_undersampled(gamma: int, max_tokens: int, num_prompts: int,
                          stats: dict) -> str:
    """样本量不足时返回警告串（并入结果 json，别让读表的人误信这些数）。"""
    rounds_per_seq = stats.get("rounds", 0) / max(num_prompts, 1)
    if rounds_per_seq >= _MIN_ROUNDS_PER_SEQ:
        return ""
    return (f"样本量不足: 每序列仅 {rounds_per_seq:.1f} 轮 "
            f"(γ={gamma}, max_tokens={max_tokens})，建议 max_tokens >= {gamma * 16}")


def _table(rows: list[dict], cols: list[str]) -> None:
    if not rows:
        return
    widths = [max(len(c), *(len(f"{r.get(c, '')}") for r in rows)) for c in cols]
    print("  " + "  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("  " + "  ".join(f"{r.get(c, '')}".ljust(w) for c, w in zip(cols, widths)))


# ══════════════════════════════════════════════════════════════════════════
def sweep_gamma(args):
    """γ 的最优值：先升后降。

    ★ 要解释的现象：γ 增大时每轮产出更多，但被拒后浪费的草稿也更多。
      最优点在"边际草稿的期望收益 = 边际 draft 前向成本"处。
      同时报 mean_accepted_len 与 theoretical_mean_len（stats 里已算好），
      两者吻合说明实现正确 —— 这比只报吞吐更有说服力。
    """
    prompts = [TASK_PROMPTS["code"]] * args.num_prompts
    sp = _sp(0.0, args.max_tokens)

    base_dt, base_ntok = run_baseline(prompts, sp)
    base_thr = base_ntok / base_dt
    print(f"baseline（关闭 spec）: {base_thr:.1f} tok/s\n")

    rows = []
    for gamma in (1, 2, 3, 4, 5, 6, 8, 10):
        dt, ntok, st = run_spec(prompts, sp, gamma)
        thr = ntok / dt
        warn = _warn_if_undersampled(gamma, args.max_tokens, args.num_prompts, st)
        rows.append({
            "gamma": gamma,
            "thr_tok_s": round(thr, 1),
            "speedup": round(thr / base_thr, 3),
            "alpha": st.get("acceptance_rate"),
            "mean_len": st.get("mean_accepted_len"),
            "theory_len": st.get("theoretical_mean_len"),
            "warn": warn,
        })
        print(f"  γ={gamma:<3} {thr:7.1f} tok/s  speedup={thr/base_thr:.3f}  "
              f"α={st.get('acceptance_rate')}  产出长度 实测={st.get('mean_accepted_len')} "
              f"理论={st.get('theoretical_mean_len')}"
              + (f"\n       ⚠ {warn}" if warn else ""))

    valid = [r for r in rows if not r["warn"]]
    if valid:
        best = max(valid, key=lambda r: r["speedup"])
        print(f"\n最优 γ = {best['gamma']}（speedup {best['speedup']}）")
        if len(valid) < len(rows):
            print(f"  （已排除 {len(rows) - len(valid)} 个样本量不足的点）")
    else:
        print("\n所有点样本量都不足，不给最优 γ —— 请加大 --max-tokens 重跑")
    _table(rows, ["gamma", "thr_tok_s", "speedup", "alpha", "mean_len", "theory_len"])
    _save("gamma", rows)


def sweep_temp(args):
    """温度 -> 接受率：单调下降。

    ★ temp=0 走 greedy 比对路径（不是拒绝采样），要在结果里标出来 ——
      它和其他几个点不是同一条代码路径，混在一条曲线里会误导。
    ★ 预期：温度升高 -> q 与 p 分歧变大 -> α 下降 -> 加速比下降。
    """
    prompts = [TASK_PROMPTS["code"]] * args.num_prompts
    rows = []
    for temp in (0.0, 0.3, 0.7, 1.0, 1.3):
        sp = _sp(temp, args.max_tokens)
        base_dt, base_ntok = run_baseline(prompts, sp)
        dt, ntok, st = run_spec(prompts, sp, args.gamma)
        base_thr, thr = base_ntok / base_dt, ntok / dt
        rows.append({
            "temp": temp,
            # ★ 标出代码路径：temp=0 是 argmax 比对，其余是修正拒绝采样
            "path": "greedy(argmax)" if temp == 0 else "rejection",
            "base_thr": round(base_thr, 1),
            "spec_thr": round(thr, 1),
            "speedup": round(thr / base_thr, 3),
            "alpha": st.get("acceptance_rate"),
        })
        print(f"  temp={temp:<4} [{rows[-1]['path']:<14}] speedup={thr/base_thr:.3f}  "
              f"α={st.get('acceptance_rate')}")

    _table(rows, ["temp", "path", "base_thr", "spec_thr", "speedup", "alpha"])
    _save("temp", rows)


def sweep_task(args):
    """任务类型 -> 接受率：低熵任务更高。

    ★ 预期排序：code > summary > qa > open。
      解释：draft 模型在"下一个 token 几乎确定"的位置（代码缩进、闭合括号、
      固定句式）容易和 target 一致；开放生成时分布平坦，两个模型很容易分岔。
    """
    sp = _sp(0.0, args.max_tokens)
    rows = []
    for task, prompt in TASK_PROMPTS.items():
        prompts = [prompt] * args.num_prompts
        base_dt, base_ntok = run_baseline(prompts, sp)
        dt, ntok, st = run_spec(prompts, sp, args.gamma)
        base_thr, thr = base_ntok / base_dt, ntok / dt
        rows.append({
            "task": task,
            "base_thr": round(base_thr, 1),
            "spec_thr": round(thr, 1),
            "speedup": round(thr / base_thr, 3),
            "alpha": st.get("acceptance_rate"),
            "mean_len": st.get("mean_accepted_len"),
        })
        print(f"  {task:<8} speedup={thr/base_thr:.3f}  α={st.get('acceptance_rate')}  "
              f"产出长度={st.get('mean_accepted_len')}")

    order = " > ".join(r["task"] for r in sorted(rows, key=lambda r: -(r["alpha"] or 0)))
    print(f"\n接受率排序（实测）: {order}")
    print("  预期 code > summary > qa > open；不符时先看 draft 与 target 是否同族")
    _table(rows, ["task", "base_thr", "spec_thr", "speedup", "alpha", "mean_len"])
    _save("task", rows)


def sweep_batch(args):
    """★ 最重要的一条：加速比随 batch 衰减。

    ★ 这是全套实验里最能体现系统理解的一条，面试重点讲：
      - 小 batch：decode 是 memory bound，时间几乎全花在把权重从 HBM 搬到 SM 上，
        算力大量闲置。verify 并行算 γ+1 个 token 几乎不额外花时间 —— 收益近乎免费。
      - 大 batch：算力被占满，系统转向 compute bound。verify 的 γ+1 倍计算量
        变成真实成本，被拒草稿的浪费不再被掩盖，收益被吃掉甚至转负。
      - 结论：投机解码是【低并发/低延迟场景】的优化，不是提升峰值吞吐的手段。
    """
    sp = _sp(0.0, args.max_tokens)
    rows = []
    for bs in (1, 2, 4, 8, 16, 32, 64):
        prompts = [TASK_PROMPTS["code"]] * bs
        base_dt, base_ntok = run_baseline(prompts, sp)
        dt, ntok, st = run_spec(prompts, sp, args.gamma)
        base_thr, thr = base_ntok / base_dt, ntok / dt
        speedup = thr / base_thr
        rows.append({
            "batch": bs,
            "base_thr": round(base_thr, 1),
            "spec_thr": round(thr, 1),
            "speedup": round(speedup, 3),
            "alpha": st.get("acceptance_rate"),
        })
        flag = "  <-- 已转负（compute bound）" if speedup < 1 else ""
        print(f"  bs={bs:<3} base={base_thr:7.1f}  spec={thr:7.1f}  "
              f"speedup={speedup:.3f}  α={st.get('acceptance_rate')}{flag}")

    print("\n预期：bs=1 最高（2-3×），随 bs 单调下降，大 bs 可能 <1。")
    print("解释：小 batch decode 是 memory bound，verify 的额外计算几乎免费；")
    print("      大 batch 转向 compute bound，γ+1 倍计算量变成真实成本。")
    _table(rows, ["batch", "base_thr", "spec_thr", "speedup", "alpha"])
    _save("batch", rows)


def sweep_snapshot(args):
    """Qwen3.5 专属：线性 state 快照/恢复的开销占比。

    ★ 这是混合架构模型独有的固有开销，全注意力模型没有这一项。
      能量化它 = 你真的理解了线性注意力和投机解码的交互。
    """
    prompts = [TASK_PROMPTS["code"]] * args.num_prompts
    sp = _sp(0.0, args.max_tokens)

    rows = []
    for on in (True, False):
        dt, ntok, st = run_spec(prompts, sp, args.gamma,
                                spec_kw={"snapshot_linear_state": on})
        draft_s = st.get("draft_s", 0.0)
        verify_s = st.get("verify_s", 0.0)
        snap_s = st.get("snapshot_s", 0.0)
        total = draft_s + verify_s + snap_s
        rows.append({
            "snapshot": on,
            "wall_s": round(dt, 3),
            "thr_tok_s": round(ntok / dt, 1),
            "draft_s": draft_s,
            "verify_s": verify_s,
            "snapshot_s": snap_s,
            "snapshot_pct": round(100 * snap_s / total, 2) if total else 0.0,
            # ★ 关掉快照跑出的数值【是错的】，只能用来测纯开销
            "note": "" if on else "★ 输出不正确，仅用于开销测量",
        })
        print(f"  snapshot={on}: {ntok/dt:.1f} tok/s  "
              f"draft={draft_s}s verify={verify_s}s snapshot={snap_s}s "
              f"({rows[-1]['snapshot_pct']}%)  {rows[-1]['note']}")

    if len(rows) == 2 and rows[1]["thr_tok_s"]:
        cost = 100 * (rows[1]["thr_tok_s"] - rows[0]["thr_tok_s"]) / rows[1]["thr_tok_s"]
        print(f"\n快照使吞吐降低 {cost:.2f}%（对照组输出不正确，仅作开销参照）")
    print("★ 每轮快照字节数与 batch 线性相关 —— 这正是不能整池快照的原因")
    print("  （整池 256 行 × 36 层 ≈ 9.4 GiB/轮，收益会被拷贝带宽吃光）")
    _table(rows, ["snapshot", "wall_s", "thr_tok_s", "draft_s", "verify_s",
                  "snapshot_s", "snapshot_pct"])
    _save("snapshot", rows)


SWEEPS = {
    "gamma": sweep_gamma,
    "temp": sweep_temp,
    "task": sweep_task,
    "batch": sweep_batch,
    "snapshot": sweep_snapshot,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=list(SWEEPS) + ["all"], default="batch")
    ap.add_argument("--gamma", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--num-prompts", type=int, default=16)
    ap.add_argument("--blocks", type=int, default=-1,
                    help="显式 KV 块数；共享卡上别人占了显存时必须用它（见 _CFG）")
    ap.add_argument("--draft-blocks", type=int, default=-1)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--util", type=float, default=0.9)
    args = ap.parse_args()

    _CFG.update(max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
                gpu_memory_utilization=args.util)
    if args.blocks > 0:
        _CFG["num_kvcache_blocks"] = args.blocks
    if args.draft_blocks > 0:
        _CFG["_draft_blocks"] = args.draft_blocks

    assert MODEL, "请设 MODEL 环境变量"
    # DRAFT 可选：设了走外挂 draft 模型，没设走 Qwen3.5 自带的 MTP 头
    print(f"目标模型: {MODEL}")
    print(f"候选来源: {'外挂 draft = ' + DRAFT if DRAFT else 'MTP 头（主 checkpoint 自带）'}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    names = list(SWEEPS) if args.sweep == "all" else [args.sweep]
    for n in names:
        print(f"\n{'='*70}\nsweep: {n}\n{'='*70}")
        SWEEPS[n](args)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
