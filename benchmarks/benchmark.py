"""Tier 1 benchmark：正确性对比（vs HuggingFace transformers）+ 吞吐测试。

正确性：相同 prompt + greedy(temperature=0)，对比本引擎与 HF 原生 generate 的输出 token 是否一致。
吞吐：批量请求，测 tokens/s。

用法（服务器 vllm_exp 环境）：
    ~/miniconda3/envs/vllm_exp/bin/python benchmarks/benchmark.py
"""

# Allow direct execution from the reorganized directory.
from pathlib import Path as _ProjectPath
import sys as _project_sys
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]
_project_sys.path.insert(0, str(_PROJECT_ROOT))

import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanovllm import LLM, SamplingParams

MODEL = "/path/to/workspace/models/Qwen3-0.6B"
MAX_NEW = 32

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "The three primary colors are",
    "Water is made of hydrogen and",
]


def correctness():
    """greedy 下逐 token 对比本引擎 vs HF transformers。"""
    print("=" * 60)
    print("正确性测试：本引擎 vs HuggingFace transformers（greedy）")
    print("=" * 60)

    tok = AutoTokenizer.from_pretrained(MODEL)
    hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()

    # HF 参考输出
    hf_outs = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.cuda()
        with torch.inference_mode():
            out = hf.model_generate if False else hf.generate(
                ids, max_new_tokens=MAX_NEW, do_sample=False,
                temperature=None, top_p=None, top_k=None,
            )
        hf_outs.append(out[0, ids.shape[1]:].tolist())   # 只取新生成部分
    del hf
    torch.cuda.empty_cache()

    # 本引擎输出（temperature=0 = greedy）
    llm = LLM(MODEL)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW)
    mine = llm.generate(PROMPTS, sp)

    n_match = 0
    for i, p in enumerate(PROMPTS):
        plen = len(llm.tokenizer.encode(p))
        my_gen = mine[i]["token_ids"][plen:]            # 去掉 prompt
        ref = hf_outs[i]
        # 比到较短长度（eos 可能提前停）
        m = min(len(my_gen), len(ref))
        match = my_gen[:m] == ref[:m]
        n_match += match
        print(f"\n[{i}] {p!r}")
        print(f"    本引擎: {my_gen[:m]}")
        print(f"    HF    : {ref[:m]}")
        print(f"    {'✓ 完全一致' if match else '✗ 有差异'}（前 {m} token）")
    print(f"\n正确性：{n_match}/{len(PROMPTS)} 完全一致")


def throughput():
    """批量请求测吞吐。"""
    print("\n" + "=" * 60)
    print("吞吐测试")
    print("=" * 60)
    llm = LLM(MODEL)
    sp = SamplingParams(temperature=0.6, max_tokens=128)
    prompts = PROMPTS * 32   # 128 个请求

    torch.cuda.synchronize()
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    torch.cuda.synchronize()
    dt = time.time() - t0

    total_gen = sum(len(o["token_ids"]) - len(llm.tokenizer.encode(p))
                    for o, p in zip(outs, prompts))
    print(f"请求数        : {len(prompts)}")
    print(f"总生成 token  : {total_gen}")
    print(f"总耗时        : {dt:.2f} s")
    print(f"吞吐          : {total_gen / dt:.1f} tokens/s")


if __name__ == "__main__":
    # 分开跑：正确性会同时占用 HF + 本引擎显存，跑完单独起进程测吞吐避免显存不释放
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "correctness"):
        correctness()
    if mode in ("all", "throughput"):
        throughput()
