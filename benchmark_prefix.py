"""Tier 2 benchmark：前缀缓存（Prefix Caching）效果实验。
用法（服务器 vllm_exp 环境）：
    ~/miniconda3/envs/vllm_exp/bin/python benchmark_prefix.py
"""
import time
import torch

from nanovllm import LLM, SamplingParams

import os
MODEL = os.environ.get("NANO_VLLM_MODEL", "Qwen/Qwen3-0.6B")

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
