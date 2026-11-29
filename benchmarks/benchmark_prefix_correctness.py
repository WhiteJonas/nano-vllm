"""Tier 2 正确性验证：开 / 关前缀缓存，输出必须逐 token 一致。

前缀缓存只是复用已算好的 KV，不应改变数值结果。若开/关输出不一致，
说明缓存命中时 attention/cu_seqlens 对齐有 bug。

用法（分两次单进程跑，避免同进程建两次模型显存不足）：
    python benchmarks/benchmark_prefix_correctness.py off   # 生成关缓存输出，存文件
    python benchmarks/benchmark_prefix_correctness.py on    # 生成开缓存输出，存文件
    python benchmarks/benchmark_prefix_correctness.py cmp    # 比对两个文件
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys
import json
import os

MODEL = "/path/to/workspace/models/Qwen3-0.6B"
OUT_OFF = "/tmp/prefix_off.json"
OUT_ON = "/tmp/prefix_on.json"

SHARED_PREFIX = (
    "You are a helpful assistant. Here is a long document. "
) + ("The history of computing spans many centuries and involves countless "
     "inventors and engineers who contributed to modern machines. ") * 24

QUESTIONS = [
    "Q: What is a transistor?",
    "Q: Who built early calculators?",
    "Q: Name one computing era.",
    "Q: Summarize in one word.",
]
PROMPTS = [SHARED_PREFIX + q for q in QUESTIONS]


def gen(enable, out_path):
    from nanovllm import LLM, SamplingParams
    llm = LLM(MODEL, enable_prefix_cache=enable)
    sp = SamplingParams(temperature=0.0, max_tokens=16)   # greedy 才可比
    outs = llm.generate(PROMPTS, sp)
    plens = [len(llm.tokenizer.encode(p)) for p in PROMPTS]
    gen_ids = [o["token_ids"][pl:] for o, pl in zip(outs, plens)]
    json.dump({"cached": llm.block_manager.num_cached_tokens_total,
               "gen_ids": gen_ids}, open(out_path, "w"))
    print(f"{'ON ' if enable else 'OFF'} 缓存命中 token={llm.block_manager.num_cached_tokens_total}")
    print(f"已存 {out_path}")


def cmp():
    off = json.load(open(OUT_OFF))
    on = json.load(open(OUT_ON))
    print(f"关缓存命中 token: {off['cached']}（应为 0）")
    print(f"开缓存命中 token: {on['cached']}（应 > 0）")
    all_match = True
    for i, (a, b) in enumerate(zip(off["gen_ids"], on["gen_ids"])):
        m = a == b
        all_match &= m
        print(f"  [{i}] {'✓ 一致' if m else '✗ 不一致'}  off={a}  on={b}")
    print("\n" + ("✅ 全部一致：前缀缓存复用 KV 不改变输出，正确！"
                  if all_match else "❌ 有不一致：缓存命中时对齐有 bug"))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "cmp"
    if mode == "off":
        gen(False, OUT_OFF)
    elif mode == "on":
        gen(True, OUT_ON)
    else:
        cmp()
