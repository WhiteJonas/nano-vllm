"""Tier 2 benchmark：前缀缓存（Prefix Caching）效果实验。

构造一批"共享长前缀"的请求（同一段长 system prompt + 不同的尾部问题），
对比开 / 关前缀缓存下的：
  - prefill 阶段命中并跳过的 token 数（num_cached_tokens_total）
  - 端到端总耗时 / 首批之后请求的 prefill 量

原理：相同前缀的 KV 块内容 hash 一致，第 2 个请求起前缀块直接复用、
跳过这部分 prefill 计算。前缀越长、共享请求越多，省得越多。

用法（服务器 vllm_exp 环境）：
    ~/miniconda3/envs/vllm_exp/bin/python benchmarks/benchmark_prefix.py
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

# 一段足够长的共享前缀（要 > block_size=256 token 才有完整块可缓存）。
# 模拟真实场景：同一份长 system prompt / 长文档，后面接不同的问题。
SHARED_PREFIX = (
    "You are a helpful, harmless, and honest AI assistant. "
    "Below is a long document about the history of computing. "
) + ("The history of computing spans many centuries and involves countless "
     "inventors, mathematicians, and engineers who contributed to the machines "
     "we use today. From the abacus to mechanical calculators, from vacuum tubes "
     "to transistors, from mainframes to personal computers and smartphones, each "
     "era built upon the discoveries of the previous one. ") * 12   # 重复拉长前缀

QUESTIONS = [
    "Question: What is a transistor?",
    "Question: Who invented the abacus?",
    "Question: What came after vacuum tubes?",
    "Question: Summarize the document in one sentence.",
    "Question: List three computing eras.",
    "Question: What is a mainframe?",
    "Question: Explain Moore's law.",
    "Question: What is the smallest computer mentioned?",
]
PROMPTS = [SHARED_PREFIX + q for q in QUESTIONS]


def run(enable_prefix_cache: bool):
    llm = LLM(MODEL, enable_prefix_cache=enable_prefix_cache)
    # 用引擎自己的 tokenizer 量化前缀长度
    prefix_tok = len(llm.tokenizer.encode(SHARED_PREFIX))
    bs = llm.config.block_size
    sp = SamplingParams(temperature=0.0, max_tokens=16)

    torch.cuda.synchronize()
    t0 = time.time()
    outs = llm.generate(PROMPTS, sp)
    torch.cuda.synchronize()
    dt = time.time() - t0

    cached = llm.block_manager.num_cached_tokens_total
    return {
        "enable": enable_prefix_cache,
        "prefix_tokens": prefix_tok,
        "block_size": bs,
        "num_requests": len(PROMPTS),
        "total_time": dt,
        "cached_tokens_total": cached,
    }


def main():
    import sys
    print("=" * 64)
    print("Tier 2：前缀缓存效果实验")
    print(f"请求数 = {len(PROMPTS)}，block_size=256")
    print("=" * 64)

    mode = sys.argv[1] if len(sys.argv) > 1 else "off"
    enable = (mode == "on")
    r = run(enable)
    tag = "开启前缀缓存" if enable else "关闭前缀缓存"
    print(f"\n[{tag}]")
    print(f"  共享前缀 token : {r['prefix_tokens']}")
    print(f"  缓存命中 token : {r['cached_tokens_total']}")
    print(f"  总耗时         : {r['total_time']:.3f} s")


if __name__ == "__main__":
    main()
