"""Benchmark harness —— Week 1 地基：喂 request trace，量 TTFT/TPOT/Throughput/Goodput。

这套指标和你的调度研究一致，是后面所有"优化前后对比"数字的可信度来源。
方法论沿用 A2：CUDA event 计时 + warmup + torch.cuda.synchronize，避免异步计时假象。

它做什么：
  1) 读/造一份 trace：每条 = (arrival_time, prompt_len 或 prompt_text, output_len)。
  2) 按 arrival_time 把请求"按时"投喂进 LLMEngine（模拟真实到达，不是一次性灌满）。
  3) 每步记录：每条序列的首 token 时间(TTFT)、逐 token 间隔(TPOT)、完成时间。
  4) 汇总 TTFT/TPOT 分布、throughput、Goodput（满足 SLO 的请求占比）+ 峰值显存。
  5) 出图 / 存 json，供 A/B（FCFS vs OracleSJF vs PredictedSJF、SDPA vs Flash）对比。

留给你的核心：真实的"按到达时间驱动引擎"的主循环 + 指标计算。接线/数据结构给全。

用法（示例）：
    python benchmarks/bench_harness.py --model /path/Qwen3-0.6B --policy fcfs \
        --trace poisson --num-reqs 200 --rate 5 --slo-ttft 1.0 --slo-tpot 0.05
"""

from __future__ import annotations

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import json
import time
from dataclasses import dataclass, field, asdict

import numpy as np


# ─────────────────────────────────────────────────────────────────────────
# Trace：一份可复现的负载
# ─────────────────────────────────────────────────────────────────────────
@dataclass
class Request:
    req_id: int
    arrival_time: float             # 相对起点的到达时刻（秒）
    prompt_len: int                 # prompt token 数
    output_len: int                 # 期望/真实输出 token 数（喂给 OracleSJF 当 ground truth）
    prompt_token_ids: list[int] | None = None   # 若为 None，harness 用随机 token 造 prompt


@dataclass
class ReqRecord:
    """单请求的运行时观测。"""
    req_id: int
    arrival_time: float
    first_token_time: float | None = None   # 绝对时刻
    finish_time: float | None = None
    output_len: int = 0
    token_timestamps: list[float] = field(default_factory=list)

    @property
    def ttft(self) -> float | None:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def tpot(self) -> float | None:
        # 平均每个输出 token 的时间（首 token 之后）
        if len(self.token_timestamps) < 2:
            return None
        deltas = np.diff(self.token_timestamps)
        return float(deltas.mean())


def make_trace(kind: str, num_reqs: int, rate: float,
               prompt_len_range=(32, 512), output_len_range=(16, 256),
               seed: int = 0, output_dist: str = "uniform") -> list[Request]:
    """造一份合成 trace。kind: 'poisson'（泊松到达）| 'burst'（全 0 时刻到达）。

    output_dist: 'uniform'（均匀）| 'heavy'（重尾）。
    ★ 重尾是 length-aware 调度收益的前提：真实 LLM 负载的输出长度是重尾的
      （大多数请求短、少数极长）。均匀分布下 SJF 几乎没收益（没有"长作业阻塞短作业"），
      重尾下 SJF 的收益才显现。
    """
    rng = np.random.default_rng(seed)
    # 到达间隔：泊松过程 = 指数分布间隔
    if kind == "poisson":
        gaps = rng.exponential(1.0 / rate, size=num_reqs)
        arrivals = np.cumsum(gaps)
    elif kind == "burst":
        arrivals = np.zeros(num_reqs)
    else:
        raise ValueError(f"未知 trace 类型: {kind}")

    prompt_lens = rng.integers(*prompt_len_range, size=num_reqs)

    lo, hi = output_len_range
    if output_dist == "uniform":
        output_lens = rng.integers(lo, hi, size=num_reqs)
    elif output_dist == "heavy":
        # 对数正态：大量短请求 + 少数极长请求（重尾），符合真实 LLM 负载
        mu, sigma = np.log((lo + hi) / 2), 1.2
        raw = rng.lognormal(mu, sigma, size=num_reqs)
        output_lens = np.clip(raw.astype(int), lo, hi)
    else:
        raise ValueError(f"未知 output_dist: {output_dist}")

    return [
        Request(req_id=i, arrival_time=float(arrivals[i]),
                prompt_len=int(prompt_lens[i]), output_len=int(output_lens[i]))
        for i in range(num_reqs)
    ]


# ─────────────────────────────────────────────────────────────────────────
# 运行 trace
# ─────────────────────────────────────────────────────────────────────────
def run_trace(engine, trace: list[Request], policy_name: str) -> list[ReqRecord]:
    """按到达时间把 trace 投喂进 engine，逐 token 记录时间。

    这里是 harness 的心脏。关键：不能一次性 add 全部请求再 while 到底，那样测不出
    排队/调度效应。要按"墙钟时间 >= arrival_time"才 add，模拟真实到达。

    TODO(核心)：
      - 记 t0 = time.perf_counter()；给每条 req 建 ReqRecord
      - 主循环，直到所有请求 finish：
          now = perf_counter() - t0
          把 arrival_time <= now 且未投喂的请求 engine.add_request(...)
            （prompt 可用 [随机 token]*prompt_len 造；把 output_len 通过 SamplingParams.max_tokens
              传进去，并注入 seq.true_output_len 供 OracleSJF 用——见下方 add_with_oracle）
          finished = engine.step()
          对本步每个"刚产出 token"的序列，记录时间戳：
            - 若 record.first_token_time is None -> 记 TTFT
            - append 到 token_timestamps
          对 finished 的序列记 finish_time
      - 返回所有 ReqRecord

    提示：engine.step() 目前返回"本步 FINISHED 的序列"。要拿到"每步谁产出了 token"，
    可在 step 后遍历 engine.scheduler.running + 本步 seqs，或给 Sequence 记 last_step_ts。
    最小可用版本：先只测 TTFT 和端到端 latency（不逐 token），跑通再加 TPOT。
    """
    from nanovllm.engine.sequence import Sequence

    # seq_id -> req_id，以及 seq_id -> 上次已记录的 completion token 数
    seq_to_req: dict[int, int] = {}
    last_completion: dict[int, int] = {}

    records: dict[int, ReqRecord] = {
        req.req_id: ReqRecord(req_id=req.req_id, arrival_time=req.arrival_time)
        for req in trace
    }

    pending = sorted(trace, key=lambda r: r.arrival_time)
    next_idx = 0
    t0 = time.perf_counter()

    while True:
        now = time.perf_counter() - t0

        # 1) 按时投喂已到达的请求
        while next_idx < len(pending) and pending[next_idx].arrival_time <= now:
            req = pending[next_idx]
            seq = add_with_oracle(engine, req)
            seq_to_req[seq.seq_id] = req.req_id
            last_completion[seq.seq_id] = 0
            next_idx += 1

        # 2) 推进一步
        finished = engine.step()
        # ★ token 是 step() 里产出的，时间戳必须取在 step 之后，不是循环开头
        #   （循环开头的 now 是"投喂时刻"，用它记 TTFT 会得到 ~0，实测踩过）。
        now_token = time.perf_counter() - t0

        # 3) 记录本步产出 token 的序列。
        #    ★ 遍历 running + waiting + finished 的并集：被抢占的序列（在 waiting 里）
        #      本步也可能已经 append 过 token，不能漏。用 set 去重。
        alive = list(engine.scheduler.running) + list(engine.scheduler.waiting)
        seen: set[int] = set()
        for seq in alive + list(finished):
            if seq.seq_id in seen:
                continue
            seen.add(seq.seq_id)
            req_id = seq_to_req.get(seq.seq_id)
            if req_id is None:
                continue
            rec = records[req_id]
            nc = seq.num_completion_tokens
            prev = last_completion.get(seq.seq_id, 0)
            if nc > prev:
                # 本步产出了 nc - prev 个 token（普通 decode 是 1 个，投机解码可能多个）
                for _ in range(nc - prev):
                    rec.token_timestamps.append(now_token)
                    if rec.first_token_time is None:
                        rec.first_token_time = now_token
                last_completion[seq.seq_id] = nc

        # 4) 记 finish_time
        for seq in finished:
            req_id = seq_to_req.get(seq.seq_id)
            if req_id is not None:
                records[req_id].finish_time = now_token
                records[req_id].output_len = seq.num_completion_tokens

        # 5) 结束条件：全部投喂 + 全部完成
        if next_idx >= len(pending) and engine.scheduler.is_finished():
            break

        # 安全阀：防御引擎死循环
        if now > 7200:
            print(f"[bench_harness] 2 小时还没跑完，强制退出（next_idx={next_idx}/{len(pending)}）")
            break

    return [records[r.req_id] for r in trace]


def add_with_oracle(engine, req: Request):
    """把一条 Request 加进引擎，并把真实 output_len 注入 seq.true_output_len（OracleSJF 用）。"""
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams

    # prompt 用固定 token 保证可复现（token id 1 是合法的起始 token）
    if req.prompt_token_ids is not None:
        token_ids = list(req.prompt_token_ids)
    else:
        token_ids = [1] * req.prompt_len

    # ★ 本引擎的 max_tokens 语义是【总长度】（含 prompt），不是"生成多少"。
    #   scheduler.postprocess 比的是 len(seq.token_ids) >= max_tokens。
    #   所以要生成 output_len 个 token，得设 prompt_len + output_len。
    sp = SamplingParams(temperature=0.0,
                        max_tokens=len(token_ids) + req.output_len,
                        ignore_eos=True)
    seq = Sequence(token_ids, sp)
    seq.true_output_len = req.output_len   # OracleSJF 的 ground truth
    # 直接操作 scheduler（等价于 engine.add_request 的两行逻辑），
    # 这样能拿到 seq 注入 true_output_len。
    engine.scheduler.add(seq)
    return seq


# ─────────────────────────────────────────────────────────────────────────
# 指标
# ─────────────────────────────────────────────────────────────────────────
def _dist(vals) -> dict:
    """一个延迟序列的分布：mean / p50 / p90 / p99。空则返回空 dict。"""
    if not vals:
        return {}
    a = np.asarray(vals, dtype=float)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
    }


def compute_metrics(records: list[ReqRecord], slo_ttft: float, slo_tpot: float,
                    wall_time: float) -> dict:
    """把 ReqRecord 汇总成一张指标表。

    ★ Goodput 是本项目的核心指标：不是"单纯快"，而是"达标的有效吞吐"。
      一个请求必须【同时】满足 TTFT SLO 和 TPOT SLO 才计入 Goodput。
    """
    ttfts = [r.ttft for r in records if r.ttft is not None]
    tpots = [r.tpot for r in records if r.tpot is not None]

    total_output = sum(r.output_len for r in records)
    throughput = total_output / wall_time if wall_time > 0 else 0.0

    # 满足 SLO 的请求数（ttft/tpot 都必须有值，即请求真正 finish 了）
    good = sum(1 for r in records
               if r.ttft is not None and r.tpot is not None
               and r.ttft <= slo_ttft and r.tpot <= slo_tpot)
    goodput = good / len(records) if records else 0.0

    return {
        "num_reqs": len(records),
        "finished": sum(1 for r in records if r.finish_time is not None),
        "ttft": _dist(ttfts),
        "tpot": _dist(tpots),
        "throughput_tok_s": round(throughput, 2),
        "goodput": round(goodput, 4),
        "slo_ttft": slo_ttft,
        "slo_tpot": slo_tpot,
        "wall_time_s": round(wall_time, 2),
    }


def summarize(metrics: dict) -> None:
    """打印一张人类可读的指标表。"""
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


# ─────────────────────────────────────────────────────────────────────────
# 显存
# ─────────────────────────────────────────────────────────────────────────
def peak_memory_mb() -> float:
    import torch
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


# ─────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="nano-vllm benchmark harness")
    p.add_argument("--model", required=True, help="模型目录")
    p.add_argument("--policy", default="fcfs", choices=["fcfs", "oracle_sjf", "predicted_sjf"])
    p.add_argument("--trace", default="poisson", choices=["poisson", "burst"])
    p.add_argument("--num-reqs", type=int, default=200)
    p.add_argument("--rate", type=float, default=5.0, help="泊松到达率 (req/s)")
    p.add_argument("--slo-ttft", type=float, default=1.0, help="TTFT SLO (s)")
    p.add_argument("--slo-tpot", type=float, default=0.05, help="TPOT SLO (s/token)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="指标 json 输出路径")
    # 引擎参数：并发上限是调度实验的关键变量（排队就发生在这里）
    p.add_argument("--max-num-seqs", type=int, default=32, help="并发上限（batch 最大序列数）")
    p.add_argument("--gpu-mem-util", type=float, default=0.85, help="KV cache 显存比例")
    p.add_argument("--output-dist", default="uniform", choices=["uniform", "heavy"],
                   help="输出长度分布：heavy=重尾（length-aware 调度收益的前提）")
    return p


def main():
    args = build_parser().parse_args()

    import torch
    from nanovllm.engine.llm_engine import LLMEngine
    from nanovllm.engine.policy import build_policy

    trace = make_trace(args.trace, args.num_reqs, args.rate, seed=args.seed,
                       output_dist=args.output_dist)

    # 把 policy 传进引擎（接线见 Scheduler 改造）
    policy = build_policy(args.policy)
    engine = LLMEngine(args.model, scheduling_policy=policy,
                       max_num_seqs=args.max_num_seqs,
                       gpu_memory_utilization=args.gpu_mem_util)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    records = run_trace(engine, trace, args.policy)
    wall_time = time.perf_counter() - t0

    metrics = compute_metrics(records, args.slo_ttft, args.slo_tpot, wall_time)
    metrics["policy"] = args.policy
    metrics["peak_mem_mb"] = peak_memory_mb()
    metrics["wall_time_s"] = wall_time
    summarize(metrics)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
