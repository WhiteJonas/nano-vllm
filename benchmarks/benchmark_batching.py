"""Tier 1+：吞吐对比基线 —— 逐条处理 vs 连续批，量化连续批调度的增益。

两者都用本引擎，唯一区别是"一次喂几个请求"：
  - 逐条（串行）：每次只 generate 1 个 prompt，循环 N 次。模拟没有连续批的朴素做法。
  - 连续批       ：N 个 prompt 一次性 generate，调度器同时组批跑。

这样隔离出"连续批调度"本身带来的吞吐提升。

用法（服务器 vllm_exp 环境，单进程即可，只建一次模型）：
    ~/miniconda3/envs/vllm_exp/bin/python benchmarks/benchmark_batching.py
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import time
import torch

from nanovllm import LLM, SamplingParams

MODEL = "/path/to/workspace/models/Qwen3-0.6B"
N = 64                  # 请求数
MAX_TOKENS = 128

BASE_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "The three primary colors are",
    "Water is made of hydrogen and",
    "Once upon a time,",
    "The meaning of life is",
    "In the year 2050,",
    "Machine learning is",
]
PROMPTS = [BASE_PROMPTS[i % len(BASE_PROMPTS)] for i in range(N)]


def count_gen(outs, prompts, llm):
    return sum(len(o["token_ids"]) - len(llm.tokenizer.encode(p))
               for o, p in zip(outs, prompts))


def main():
    llm = LLM(MODEL)
    sp = SamplingParams(temperature=0.6, max_tokens=MAX_TOKENS)

    # 预热（避免首次 CUDA 启动开销算进计时）
    llm.generate(["hello"], SamplingParams(temperature=0.6, max_tokens=8))

    # ---- 逐条（串行）----
    torch.cuda.synchronize()
    t0 = time.time()
    serial_outs = []
    for p in PROMPTS:
        serial_outs.append(llm.generate([p], sp)[0])
    torch.cuda.synchronize()
    serial_dt = time.time() - t0
    serial_gen = count_gen(serial_outs, PROMPTS, llm)

    # ---- 连续批 ----
    torch.cuda.synchronize()
    t0 = time.time()
    batch_outs = llm.generate(PROMPTS, sp)
    torch.cuda.synchronize()
    batch_dt = time.time() - t0
    batch_gen = count_gen(batch_outs, PROMPTS, llm)

    print("=" * 60)
    print(f"吞吐对比：逐条 vs 连续批（{N} 个请求，max_tokens={MAX_TOKENS}）")
    print("=" * 60)
    print(f"\n逐条（串行）:")
    print(f"  生成 token : {serial_gen}")
    print(f"  耗时       : {serial_dt:.2f} s")
    print(f"  吞吐       : {serial_gen / serial_dt:.1f} tokens/s")
    print(f"\n连续批:")
    print(f"  生成 token : {batch_gen}")
    print(f"  耗时       : {batch_dt:.2f} s")
    print(f"  吞吐       : {batch_gen / batch_dt:.1f} tokens/s")
    print(f"\n连续批吞吐提升: {(serial_dt / batch_dt):.2f}x")


if __name__ == "__main__":
    main()
